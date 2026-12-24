"""A Hugging Face Qwen2.5 model whose weights can be switched between precision stages.

materialise: one bf16 weight buffer on the GPU, overwritten at each switch. Codes and the
             original weights wait in pinned host memory. Used when 16-bit fits in VRAM.
on the fly:  only codes and scales live on the GPU; each layer is rebuilt into a temporary
             bf16 tensor when it runs. Used for 7B. Has no 16-bit stage.
Both give bit-identical weights at 2, 4 and 8 bits. Norms and biases are always 16-bit.
"""
import json
import pathlib
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM
from . import native
from .quant import QTensor, quantize

EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"


def is_embed(name):
    return name in (EMBED, HEAD)


def is_quantized(name):
    return is_embed(name) or name.endswith("proj.weight")


def tensors(path):
    """Yields (name, tensor) for every tensor in a model folder, read-only."""
    path = pathlib.Path(path)
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, "pt") as st:
            for name in st.keys():
                yield name, st.get_tensor(name)


def load_or_quantize(path, cache, group):
    """Quantised tensors for a model, cached because the scale search takes a while."""
    cache = pathlib.Path(cache)
    if not cache.exists():
        out = {}
        for name, w in tensors(path):
            if is_quantized(name):
                q = quantize(w, group, embed=is_embed(name))
                out[name + ".codes"], out[name + ".scales"] = q.codes, q.scales
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        save_file(out, tmp, metadata={"group": str(group)})
        tmp.replace(cache)
    with safe_open(cache, "pt") as st:
        assert st.metadata()["group"] == str(group), f"{cache} was made with another group size"
    data = load_file(cache)
    return {k[:-6]: QTensor(v, data[k[:-6] + ".scales"], group, is_embed(k[:-6]))
            for k, v in data.items() if k.endswith(".codes")}


class _QLinear(torch.nn.Module):
    def __init__(self, owner, q, bias, chunks=1):
        super().__init__()
        assert bias is None or chunks == 1
        self.owner, self.group, self.embed, self.chunks = owner, q.group, q.embed, chunks
        step = -(-q.codes.shape[0] // chunks)
        self.parts = [(q.codes[r:r + step].contiguous().cuda(), q.scales[:, r:r + step].contiguous().cuda())
                      for r in range(0, q.codes.shape[0], step)]
        self.bias = None if bias is None else torch.nn.Parameter(bias.cuda(), requires_grad=False)

    def forward(self, x):
        outs = []
        for codes, scales in self.parts:
            w = torch.empty(codes.shape, dtype=torch.bfloat16, device="cuda")
            native.dequant_into(codes, scales, w, self.group, self.owner[0], self.embed)
            outs.append(F.linear(x, w, self.bias))
        return outs[0] if len(outs) == 1 else torch.cat(outs, -1)


class _QEmbedding(torch.nn.Module):
    """Codes stay in host memory; only the rows in use are uploaded."""
    def __init__(self, owner, q):
        super().__init__()
        self.owner, self.q = owner, q

    def forward(self, ids):
        flat = ids.reshape(-1).cpu()
        codes, scales = self.q.codes[flat].cuda(), self.q.scales[:, flat].contiguous().cuda()
        w = torch.empty(codes.shape, dtype=torch.bfloat16, device="cuda")
        native.dequant_into(codes, scales, w, self.q.group, self.owner[0], True)
        return w.reshape(*ids.shape, -1)


class StagedModel:
    def __init__(self, path, cache, group=64, on_the_fly=False):
        self.path, self.on_the_fly = pathlib.Path(path), on_the_fly
        self.config = AutoConfig.from_pretrained(path)
        self.config._attn_implementation = "sdpa"
        self.q = load_or_quantize(path, cache, group)
        self.stage = [None]          # shared by reference with the on-the-fly layers
        self.eos = set(json.loads((self.path / "generation_config.json").read_text())["eos_token_id"])
        if on_the_fly:
            self._build_on_the_fly()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, config=self.config).cuda()
            self.params = dict(self.model.named_parameters())
            self.host = {n: (self.params[n].data.cpu().pin_memory(), q.codes.pin_memory(), q.scales.pin_memory())
                         for n, q in self.q.items()}
        self.model.eval()

    def _build_on_the_fly(self):
        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(self.config, dtype=torch.bfloat16)
        small = {n: t for n, t in tensors(self.path) if not is_quantized(n)}
        for name, q in self.q.items():
            mod = name.removesuffix(".weight")
            parent = self.model.get_submodule(mod.rpartition(".")[0])
            leaf = mod.rpartition(".")[2]
            if name == EMBED:
                setattr(parent, leaf, _QEmbedding(self.stage, q))
            else:
                setattr(parent, leaf, _QLinear(self.stage, q, small.pop(mod + ".bias", None),
                                               chunks=8 if name == HEAD else 1))
        if self.config.tie_word_embeddings:
            self.model.lm_head = _QLinear(self.stage, self.q[EMBED], None, chunks=8)
        for name, t in small.items():
            parent = self.model.get_submodule(name.rpartition(".")[0])
            setattr(parent, name.rpartition(".")[2], torch.nn.Parameter(t.cuda(), requires_grad=False))
        rot = self.model.model.rotary_emb
        self.model.model.rotary_emb = type(rot)(config=self.config).cuda()
        left = [n for n, p in self.model.named_parameters() if p.is_meta]
        assert not left, f"tensors never loaded: {left}"

    @torch.no_grad()
    def set_stage(self, bits):
        if bits == self.stage[0]:
            return
        if bits == 16 and self.on_the_fly:
            raise ValueError("this model has no 16-bit stage")
        if not self.on_the_fly:
            for name, (orig, codes, scales) in self.host.items():
                p = self.params[name].data
                if bits == 16:
                    p.copy_(orig, non_blocking=True)
                else:
                    q = self.q[name]
                    native.dequant_into(codes.cuda(non_blocking=True), scales.cuda(non_blocking=True),
                                        p, q.group, bits, q.embed)
            torch.cuda.synchronize()
        self.stage[0] = bits
