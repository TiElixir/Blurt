"""Runs the Phase 0 GSM8K comparisons for one model. Resumable: finished configs are skipped.

A config is one of
  fixed-B           every token at B bits
  B-nN-rebuild      first N tokens at B bits, KV cache recomputed, rest at the final stage
  B-nN-keep         the same, but the B-bit KV cache is reused
Greedy decoding is deterministic, so the first N tokens come from the saved fixed-B run.
Batches hold the same questions in every config.
"""
import argparse
import json
import pathlib
import time
import torch
from transformers import AutoTokenizer
from progq import gsm8k
from progq.generate import greedy
from progq.sim import StagedModel
from progq.vram import process_gpu_bytes

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--models-path", default="D:/Research Paper/models")
    ap.add_argument("--tag", default="plain", help="which cached quantisation to use")
    ap.add_argument("--out-tag", help="results folder tag, if not the same as --tag")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--questions", type=int, default=1319)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--final", type=int, default=16)
    ap.add_argument("--fixed", type=int, nargs="*", default=[16, 8, 4, 2])
    ap.add_argument("--starts", type=int, nargs="*", default=[2, 4])
    ap.add_argument("--n", type=int, nargs="*", default=[10, 50, 100])
    ap.add_argument("--kv", nargs="*", default=["rebuild", "keep"])
    ap.add_argument("--on-the-fly", action="store_true")
    ap.add_argument("--reserve-gib", type=float, default=0.5, help="VRAM left free, so nothing spills")
    a = ap.parse_args()

    free, total = torch.cuda.mem_get_info()
    limit = free - int(a.reserve_gib * 2**30)
    torch.cuda.set_per_process_memory_fraction(limit / total)   # fail rather than spill
    print(f"VRAM free {free / 2**30:.2f} of {total / 2**30:.2f} GiB, limit {limit / 2**30:.2f}", flush=True)

    path = pathlib.Path(a.models_path) / a.model
    out_dir = ROOT / "results/phase0/runs" / f"{a.model}-{a.out_tag or a.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(path)
    data = gsm8k.load(ROOT / "data/gsm8k_test.jsonl", a.questions)
    prompts = [gsm8k.prompt_ids(tok, d["question"]) for d in data]
    order = sorted(range(len(data)), key=lambda i: len(prompts[i]))
    batches = [order[i:i + a.batch] for i in range(0, len(order), a.batch)]

    t = time.time()
    sm = StagedModel(path, ROOT / f"data/quant/{a.model}-{a.tag}.safetensors", a.group, a.on_the_fly)
    print(f"model ready in {time.time() - t:.0f}s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    pinned = process_gpu_bytes()["shared"]     # pinned host buffers count as shared memory; growth is spill

    configs = [(f"fixed-{b}", None, 0, None) for b in a.fixed]
    configs += [(f"{s}-n{n}-{kv}", s, n, kv) for s in a.starts for n in a.n for kv in a.kv]
    for name, start, n, kv in configs:
        dst = out_dir / f"{name}.json"
        if dst.exists():
            old = json.loads(dst.read_text(encoding="utf-8"))
            assert old["settings"]["questions"] == len(data) and old["settings"]["batch"] == a.batch, \
                f"{dst} was made with other settings"
            continue
        final = int(name.split("-")[1]) if start is None else a.final
        prior = None
        if start is not None:
            prior = json.loads((out_dir / f"fixed-{start}.json").read_text(encoding="utf-8"))["tokens"]
        torch.cuda.reset_peak_memory_stats()
        tokens, t, shared = [None] * len(data), time.time(), 0
        for batch in batches:
            sm.set_stage(final)
            live = batch
            if prior is not None:
                # Rows that hit EOS within N tokens are already final.
                live = [i for i in batch if len(prior[i]) > n]
                for i in batch:
                    tokens[i] = prior[i][:n]
            if live:
                got = greedy(sm, [prompts[i] for i in live], [prior[i][:n] if prior else [] for i in live],
                             a.max_new, tok.pad_token_id, kv or "rebuild", start)
                for i, g in zip(live, got):
                    tokens[i] = g
            shared = max(shared, process_gpu_bytes()["shared"] - pinned)
        texts = [tok.decode(x, skip_special_tokens=True) for x in tokens]
        ok = [gsm8k.correct(x, d["gold"]) for x, d in zip(texts, data)]
        unfinished = sum(x[-1] not in sm.eos for x in tokens)
        res = {"config": name, "settings": {**vars(a), "questions": len(data)}, "accuracy": sum(ok) / len(ok),
               "unfinished": unfinished, "seconds": time.time() - t,
               "peak_vram_allocated": torch.cuda.max_memory_allocated(), "spilled_bytes": shared,
               "correct": ok, "tokens": tokens, "texts": texts}
        dst.write_text(json.dumps(res), encoding="utf-8")
        print(f"{name:18s} acc {100 * res['accuracy']:.2f}%  unfinished {unfinished}  {res['seconds']:.0f}s  "
              f"peak {res['peak_vram_allocated'] / 2**30:.2f} GiB  spill {shared / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
