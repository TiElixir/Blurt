"""Reference logits for the Rust engine, computed in float32 with the transformers Qwen2 layers.

Weights come from the .rrq file (at 16 bits from the original safetensors files) and are used as
float32, not rounded to bf16. One decoder layer at a time is on the GPU, so any model size fits.
Every sequence runs alone, without padding or a KV cache.

Each data/reference/<model>-<bits>.safetensors holds, for sequence i = 0..3 (short, medium, long,
joined), with n tokens:

    seq<i>.input_ids      i32 [n]
    seq<i>.argmax         i32 [n]             most likely next token after every position
    seq<i>.logits         f32 [32, vocab]     the last 32 positions
    seq<i>.hidden_embed   f32 [hidden]        final position: after the embedding,
    seq<i>.hidden_layer0  f32 [hidden]        after decoder layer 0,
    seq<i>.hidden_last    f32 [hidden]        and after the last decoder layer, before the final norm

With PYTHONPATH=python:

    python python/phase2/reference.py                 write all files
    python python/phase2/reference.py --check         compare them with whole-model transformers runs
"""
import argparse
import json
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import psutil
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding

from progq import gsm8k, rrqfile
from progq.quant import QTensor, dequantize
from progq.sim import EMBED, HEAD

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "data/reference"
MODELS = {"Qwen2.5-0.5B-Instruct": (2, 4, 8, 16), "Qwen2.5-1.5B-Instruct": (2, 4, 8, 16),
          "Qwen2.5-3B-Instruct": (2, 4, 8, 16), "Qwen2.5-7B-Instruct": (2, 4, 8)}
ANSWERS = ROOT / "results/phase0/runs/Qwen2.5-3B-Instruct-plain/fixed-16.json"
ANSWER_TOKENS, JOINED_TOKENS, KEEP = 32, 1024, 32
ROWS = 4096                 # rows dequantised or projected at once
VRAM_LIMIT = 4.5e9          # bytes PyTorch may reserve; the GPU is shared


def sequences(model_dir):
    """The four token sequences and where they come from."""
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompts = [gsm8k.prompt_ids(tok, d["question"]) for d in gsm8k.load(ROOT / "data/gsm8k_test.jsonl")]
    answers = json.loads(ANSWERS.read_text(encoding="utf-8"))["tokens"]
    assert len(answers) == len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
    chosen = [order[0], order[len(order) // 2], order[-1]]
    assert all(len(answers[i]) >= ANSWER_TOKENS for i in chosen)
    seqs = [prompts[i] + answers[i][:ANSWER_TOKENS] for i in chosen]
    joined, used = [], 0
    while len(joined) < JOINED_TOKENS:
        joined += prompts[used]
        used += 1
    seqs.append(joined[:JOINED_TOKENS])
    note = (f"seq0..2: GSM8K test questions {chosen} and the first {ANSWER_TOKENS} tokens of their stored "
            f"16-bit 3B answers; seq3: prompts 0..{used - 1} joined, cut to {JOINED_TOKENS} tokens")
    return seqs, note


def dense(q, bits):
    """dequantize() on the GPU, a few thousand rows at a time."""
    out = torch.empty(q.codes.shape, dtype=torch.float32, device="cuda")
    for r in range(0, len(out), ROWS):
        part = QTensor(q.codes[r:r + ROWS].cuda(), q.scales[:, r:r + ROWS].contiguous().cuda(), q.group, q.embed)
        out[r:r + ROWS] = dequantize(part, bits)
    return out


class Weights:
    """float32 weights of one model from its .rrq file. The codes of a tensor are read once."""
    def __init__(self, model, models_path):
        self.rrq = rrqfile.RRQ(ROOT / f"data/rrq/{model}.rrq", models_path / model)
        self.cache = {}

    def q(self, name):
        if name not in self.cache:
            self.cache[name] = self.rrq.qtensor(name, 8)        # all stages; lower bits use a prefix
        return self.cache[name]

    def get(self, name, bits, rows=None):
        """A whole tensor, or the given rows of an embedding, as float32 on the GPU."""
        kind = self.rrq.tensors[name]["kind"]
        if kind == "plain":
            return self.rrq.plain(name).cuda().float()
        if bits == 16:
            w = self.rrq.full(name)
            return (w if rows is None else w[rows]).cuda().float()
        q = self.q(name)
        if rows is not None:
            q = QTensor(q.codes[rows], q.scales[:, rows], q.group, q.embed)
        return dense(q, bits)


def module(cls, state, *args, **kwargs):
    """A transformers module whose parameters are exactly the given tensors."""
    with torch.device("meta"):
        m = cls(*args, **kwargs)
    m.load_state_dict(state, strict=True, assign=True)
    return m.eval()


@torch.no_grad()
def run(model, bit_list, seqs, models_path, attn="eager"):
    """{bits: {name: tensor}} for one model."""
    config = AutoConfig.from_pretrained(models_path / model)
    config._attn_implementation = attn
    weights = Weights(model, models_path)
    layers, vocab = config.num_hidden_layers, config.vocab_size
    n_seq = range(len(seqs))
    out = {b: {f"seq{i}.input_ids": torch.tensor(s, dtype=torch.int32) for i, s in enumerate(seqs)}
           for b in bit_list}

    ids = [torch.tensor(s) for s in seqs]
    used, index = torch.unique(torch.cat(ids), return_inverse=True)     # only these embedding rows
    index = index.split([len(s) for s in seqs])
    hidden = {}
    for bits in bit_list:
        rows = weights.get(EMBED, bits, used)
        for i in n_seq:
            hidden[bits, i] = rows[index[i].cuda()][None]
            out[bits][f"seq{i}.hidden_embed"] = hidden[bits, i][0, -1].cpu()

    if not config.tie_word_embeddings:
        weights.cache.pop(EMBED, None)          # its codes are large and the head has its own

    rotary = Qwen2RotaryEmbedding(config).cuda()
    longest = max(map(len, seqs))
    mask = torch.full((longest, longest), torch.finfo(torch.float32).min, device="cuda").triu(1)
    position = {}
    for i in n_seq:
        n = len(seqs[i])
        positions = torch.arange(n, device="cuda")[None]
        position[i] = dict(position_ids=positions, attention_mask=mask[None, None, :n, :n],
                           position_embeddings=rotary(hidden[bit_list[0], i], positions))

    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        names = [n for n in weights.rrq.tensors if n.startswith(prefix)]
        for bits in bit_list:
            state = {n[len(prefix):]: weights.get(n, bits) for n in names}
            block = module(Qwen2DecoderLayer, state, config, layer)
            for i in n_seq:
                hidden[bits, i] = block(hidden[bits, i], **position[i])
                assert hidden[bits, i].dtype == torch.float32
                last = hidden[bits, i][0, -1].cpu()
                if layer == 0:
                    out[bits][f"seq{i}.hidden_layer0"] = last
                if layer == layers - 1:
                    out[bits][f"seq{i}.hidden_last"] = last
            del block, state
        for n in names:
            weights.cache.pop(n, None)
        torch.cuda.empty_cache()                # GPU reservations count as committed host memory

    for bits in bit_list:
        norm = module(Qwen2RMSNorm, {"weight": weights.get("model.norm.weight", bits)},
                      config.hidden_size, config.rms_norm_eps)
        for i in n_seq:
            hidden[bits, i] = norm(hidden[bits, i])[0]

    head = EMBED if config.tie_word_embeddings else HEAD
    best, arg = {}, {}
    for bits in bit_list:
        for i in n_seq:
            out[bits][f"seq{i}.logits"] = torch.empty(KEEP, vocab)
            best[bits, i] = torch.full((len(seqs[i]),), -torch.inf, device="cuda")
            arg[bits, i] = torch.zeros(len(seqs[i]), dtype=torch.long, device="cuda")
    for r in range(0, vocab, ROWS):
        rows = torch.arange(r, min(r + ROWS, vocab))
        for bits in bit_list:
            w = weights.get(head, bits, rows)
            for i in n_seq:
                part = hidden[bits, i] @ w.T
                out[bits][f"seq{i}.logits"][:, rows] = part[-KEEP:].cpu()
                value, at = part.max(-1)
                better = value > best[bits, i]
                best[bits, i] = torch.where(better, value, best[bits, i])
                arg[bits, i] = torch.where(better, at + r, arg[bits, i])
    for bits in bit_list:
        for i in n_seq:
            a = out[bits][f"seq{i}.argmax"] = arg[bits, i].to(torch.int32).cpu()
            assert torch.equal(a[-KEEP:], out[bits][f"seq{i}.logits"].argmax(-1).to(torch.int32))
            assert out[bits][f"seq{i}.logits"].isfinite().all()
    return out


def compare(got, ref, count):
    """got and ref: {name: tensor} as written by run()."""
    diffs = [(got[f"seq{i}.logits"] - ref[f"seq{i}.logits"]).abs() for i in range(count)]
    same = torch.cat([got[f"seq{i}.argmax"] == ref[f"seq{i}.argmax"] for i in range(count)])
    last = torch.cat([got[f"seq{i}.argmax"][-KEEP:] == ref[f"seq{i}.argmax"][-KEEP:] for i in range(count)])
    top = torch.cat([ref[f"seq{i}.logits"].topk(2).values for i in range(count)])
    # The difference at the ten most likely tokens of each position, the ones that decide the output.
    near = torch.cat([d.gather(1, ref[f"seq{i}.logits"].topk(10).indices) for i, d in enumerate(diffs)])
    return {"max_abs_logit_diff": max(d.max().item() for d in diffs),
            "mean_abs_logit_diff": sum(d.mean().item() for d in diffs) / count,
            "max_abs_logit_diff_reference_top10": near.max().item(),
            "argmax_agree_all_positions": f"{same.sum().item()}/{len(same)}",
            "argmax_agree_last_32": f"{last.sum().item()}/{len(last)}",
            "smallest_top1_top2_gap_in_reference": (top[:, 0] - top[:, 1]).min().item()}


@torch.no_grad()
def whole_model(model, bits, seqs, models_path, dtype, attn):
    """The same results from AutoModelForCausalLM holding the whole model, as an independent path."""
    lm = AutoModelForCausalLM.from_pretrained(models_path / model, dtype=dtype, attn_implementation=attn).cuda().eval()
    if bits != 16:
        weights = Weights(model, models_path)
        for name, p in lm.named_parameters():
            p.data.copy_(weights.get(name, bits))
    out = {}
    for i, s in enumerate(seqs):
        logits = lm(torch.tensor([s], device="cuda"), use_cache=False).logits[0]
        out[f"seq{i}.logits"] = logits[-KEEP:].float().cpu()
        out[f"seq{i}.argmax"] = logits.argmax(-1).to(torch.int32).cpu()
        del logits
    del lm
    torch.cuda.empty_cache()
    return out


def check(models_path, seqs):
    results = {}

    def report(label, got, model, bits):
        ref = load_file(OUT / f"{model}-{bits}.safetensors")
        results[label] = compare(got, ref, len(seqs))
        print(label, json.dumps(results[label]), flush=True)

    small, mid = "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct"
    for bits in (2, 16):        # tests the layer-by-layer code above
        report(f"0.5B {bits}-bit, whole model float32 eager",
               whole_model(small, bits, seqs, models_path, torch.float32, "eager"), small, bits)
    for attn in ("sdpa", "eager"):
        report(f"1.5B 16-bit, whole model bf16 {attn}",
               whole_model(mid, 16, seqs, models_path, torch.bfloat16, attn), mid, 16)
    report("1.5B 16-bit, layer by layer float32 sdpa", run(mid, (16,), seqs, models_path, "sdpa")[16], mid, 16)
    (OUT / "checks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-path", type=pathlib.Path, default=pathlib.Path("D:/Research Paper/models"))
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(VRAM_LIMIT / torch.cuda.mem_get_info()[1])
    seqs, note = sequences(a.models_path / a.models[0])
    for model in a.models[1:]:
        assert sequences(a.models_path / model)[0] == seqs, f"the tokenizer of {model} differs"
    print(note, "lengths", [len(s) for s in seqs], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    if a.check:
        check(a.models_path, seqs)
    else:
        for model in a.models:
            t = time.time()
            for bits, tensors in run(model, MODELS[model], seqs, a.models_path).items():
                path = OUT / f"{model}-{bits}.safetensors"
                tmp = path.with_suffix(".tmp")
                save_file(tensors, tmp, metadata={"model": model, "bits": str(bits), "sequences": note,
                                                  "dtype": "float32", "attention": "eager"})
                tmp.replace(path)
                last = [tensors[f"seq{i}.argmax"][-1].item() for i in range(len(seqs))]
                print(f"wrote {path.name}, argmax at the last position of each sequence {last}", flush=True)
            torch.cuda.empty_cache()
            print(f"{model} done in {time.time() - t:.0f}s, peak committed host memory so far "
                  f"{psutil.Process().memory_info().peak_pagefile / 2**30:.2f} GiB", flush=True)

    mem = psutil.Process().memory_info()
    print(f"peak committed host memory {mem.peak_pagefile / 2**30:.2f} GiB, peak working set "
          f"{mem.peak_wset / 2**30:.2f} GiB, peak VRAM reserved by PyTorch "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
