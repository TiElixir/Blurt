"""Picks group size and look-ahead weight. Loss is on GSM8K *training* answers, so the test
questions play no part in choosing the format."""
import json
import pathlib
import sys
import torch
from transformers import AutoTokenizer
from progq import gsm8k
from progq.quant import QTensor, dequantize, quantize
from progq.sim import StagedModel, is_embed

ROOT = pathlib.Path(__file__).resolve().parents[2]


def train_samples(tok, count=64):
    with open(ROOT / "data/gsm8k_train.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][:count]
    return [(gsm8k.prompt_ids(tok, r["question"]), tok(r["answer"])["input_ids"]) for r in rows]


@torch.inference_mode()
def loss(model, samples):
    total = count = 0
    for p, a in samples:
        logits = model(torch.tensor([p + a], device="cuda")).logits[0, len(p) - 1:-1].float()
        total += float(torch.nn.functional.cross_entropy(logits, torch.tensor(a, device="cuda"), reduction="sum"))
        count += len(a)
    return total / count


if __name__ == "__main__":
    path = pathlib.Path(sys.argv[1])
    samples = train_samples(AutoTokenizer.from_pretrained(path))
    sm = StagedModel(path, ROOT / f"data/quant/{path.name}-plain.safetensors")
    sm.set_stage(16)
    print(f"16-bit loss {loss(sm.model, samples):.3f}", flush=True)
    for arg in sys.argv[2:]:
        group, ahead = int(arg.split(":")[0]), float(arg.split(":")[1])
        qs = {}
        for n, (orig, _, _) in sm.host.items():
            q = quantize(orig, group, embed=is_embed(n), look_ahead=ahead)
            qs[n] = q
        line = f"group {group:3d} look-ahead {ahead:5.1f} |"
        for b in (2, 4, 8):
            num = den = 0.0
            for n, q in qs.items():
                w = dequantize(QTensor(q.codes.cuda(), q.scales.cuda(), group, q.embed), b)
                if not is_embed(n):
                    orig = sm.host[n][0].cuda().float()
                    num, den = num + float(((orig - w) ** 2).sum()), den + float((orig ** 2).sum())
                sm.params[n].data.copy_(w)
                del w
            line += f" {b}-bit loss {loss(sm.model, samples):6.3f} (weight error {num / den:.1e})"
        print(line, flush=True)
