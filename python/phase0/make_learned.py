"""Builds data/quant/<model>-<tag>.safetensors with learned 2-bit base and 2-bit residual."""
import argparse
import os
import pathlib
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding
from progq import signround
from progq.calib import self_generated
from progq.quant import dequantize, quantize
from progq.sim import EMBED, StagedModel, is_embed, is_quantized

ROOT = pathlib.Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--models-path", default="D:/Research Paper/models")
ap.add_argument("--calib-from", help="16-bit model that writes the calibration text (default: the model itself)")
ap.add_argument("--tag", default="learned")
ap.add_argument("--group", type=int, default=64)
ap.add_argument("--rows", type=int, default=128)
ap.add_argument("--iters", type=int, nargs=2, default=[400, 200])
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--look-ahead", type=float, default=16.0)
ap.add_argument("--layers", type=int, help="stop early, for trials")
a = ap.parse_args()
free, total = torch.cuda.mem_get_info()
torch.cuda.set_per_process_memory_fraction((free - 2**29) / total)
path = pathlib.Path(a.models_path) / a.model

writer = a.calib_from or a.model
calib = ROOT / f"data/calib/{writer}-{a.rows}.safetensors"
if not calib.exists():
    wp = pathlib.Path(a.models_path) / writer
    sm = StagedModel(wp, ROOT / f"data/quant/{writer}-plain.safetensors", a.group)
    sm.set_stage(16)
    calib.parent.mkdir(parents=True, exist_ok=True)
    save_file({"ids": self_generated(sm, AutoTokenizer.from_pretrained(wp), a.rows)}, calib)
    del sm
    torch.cuda.empty_cache()
ids = load_file(calib)["ids"]

cfg = AutoConfig.from_pretrained(path)
cfg._attn_implementation = "sdpa"


class Weights:
    """Reads one tensor at a time. Holding every file open costs memory for the whole model."""
    def __init__(self):
        self.file = {}
        for f in sorted(path.glob("*.safetensors")):
            with safe_open(f, "pt") as st:
                self.file.update(dict.fromkeys(st.keys(), f))

    def __iter__(self):
        return iter(self.file)

    def __getitem__(self, name):
        with safe_open(self.file[name], "pt") as st:
            return st.get_tensor(name).clone()


weights = Weights()


def blocks():
    for i in range(a.layers or cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(cfg, i)
        layer.load_state_dict({k[len(prefix):]: weights[k].cuda() for k in weights if k.startswith(prefix)},
                              assign=True)
        yield prefix, layer.eval()


# Finished blocks are kept here until the final file is written, so a killed run can be rerun.
partial = None if a.layers else ROOT / f"data/quant/partial/{a.model}-{a.tag}"
out = {}
for name in weights:
    if is_embed(name):
        q = quantize(weights[name], a.group, embed=True)
        out[name + ".codes"], out[name + ".scales"] = q.codes, q.scales
        if name == EMBED:
            embed_q = dequantize(q, 4, torch.bfloat16)
signround.learn(blocks(), Qwen2RotaryEmbedding(cfg).cuda(), weights[EMBED], embed_q, ids, a.group, tuple(a.iters),
                a.batch, a.look_ahead, log=lambda s: print(s, flush=True), checkpoint=partial, keep=False)
if a.layers:
    raise SystemExit("trial run, nothing saved")
for i in range(cfg.num_hidden_layers):
    prefix = f"model.layers.{i}."
    with safe_open(partial / f"block-{i}.safetensors", "pt") as st:
        for name in weights:
            if name.startswith(prefix) and is_quantized(name):
                key = name[len(prefix):].removesuffix(".weight")
                q = quantize(weights[name], a.group, preset=[(st.get_tensor(f"{key}.{s}.codes"),
                                                              st.get_tensor(f"{key}.{s}.scales")) for s in range(2)])
                out[name + ".codes"], out[name + ".scales"] = q.codes, q.scales
dst = ROOT / f"data/quant/{a.model}-{a.tag}.safetensors"
tmp = dst.with_name(dst.name + ".tmp")
save_file(out, tmp, metadata={"group": str(a.group)})
os.replace(tmp, dst)
print("saved", dst)
for i in range(cfg.num_hidden_layers):                 # only the block files this run made or used
    (partial / f"block-{i}.safetensors").unlink(missing_ok=True)
if not any(partial.iterdir()):
    partial.rmdir()
