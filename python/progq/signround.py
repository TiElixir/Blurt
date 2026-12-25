"""Better 2-bit quantiser: block-wise learned rounding (SignRound, as in AutoRound).

For each decoder block, a rounding offset per weight and a scale factor per group are trained
with sign gradient descent so that the quantised block reproduces the 16-bit block's output.
The 2-bit base is trained first; the 2-bit residual is then trained on top of the frozen base,
so the 4-bit prefix is tuned as well. Biases and norms are untouched because every stage
shares the originals. The result is stored in the same format as the plain quantiser.
"""
import hashlib
import os
import pathlib
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from .quant import _scale_search


_CHUNK = 1 << 22        # weights handled at once, which bounds the float32 temporaries


class _Rounded(torch.autograd.Function):
    """The bf16 weight fixed + (clamp(floor(target / s + v), -2, 1) + 0.5) * s with s = s0 * f,
    a straight-through floor, and the gradients autograd gives that formula. Its clamp passes
    nothing on its bounds, so v learns only where floor(target / s + v) is -1 or 0. Letting the
    end codes learn too was tried on the first three 3B blocks and made no clear difference.
    Only v and f are saved; the codes are computed again in backward."""
    @staticmethod
    def forward(ctx, v, f, m):
        ctx.m = m
        ctx.save_for_backward(v, f)
        out = torch.empty(m.w.shape, dtype=torch.bfloat16, device=v.device)
        flat = out.view(-1, m.group)
        for part in m.parts():
            s = m.s0[part] * f[part]
            q = torch.floor(m.target(part) / s + v[part]).clamp_(-2, 1).add_(0.5)
            flat[part] = q.mul_(s).add_(m.fixed_part(part))
        return out

    @staticmethod
    def backward(ctx, grad):
        m, (v, f) = ctx.m, ctx.saved_tensors
        grad = grad.reshape(-1, m.group)
        gv, gf = torch.empty_like(v), torch.empty_like(f)
        for part in m.parts():
            s0, target, g = m.s0[part], m.target(part), grad[part].float()
            s = s0 * f[part]
            step = torch.floor(target / s + v[part])
            gz = (g * s).masked_fill_((step <= -2) | (step >= 1), 0)       # as clamp: nothing on a bound
            gv[part] = gz
            gs = (-gz * (target / s / s)).sum(1, keepdim=True)             # through target / s
            gs += (g * step.clamp_(-2, 1).add_(0.5)).sum(1, keepdim=True)  # through codes * s
            gf[part] = gs * s0
        return gv, gf, None


class _Learned(torch.nn.Module):
    """Stands in for one nn.Linear while its block is being trained.

    The 7B MLP weights are large, so nothing that can be derived is kept: the frozen stages are
    held as codes and scales, the target is the original minus those, and the best snapshot
    is the codes it would be stored as."""
    def __init__(self, weight, bias, group):
        super().__init__()
        self.w, self.bias, self.group = weight, bias, group     # not copied, kept in its own dtype
        self.stages, self.done, self.mode = [], [], "original"

    def parts(self):
        """Slices of groups, each about _CHUNK weights."""
        step = max(1, _CHUNK // self.group)
        return [slice(a, a + step) for a in range(0, self.w.numel() // self.group, step)]

    def fixed_part(self, part):
        """float32 sum of the finished stages, for some groups."""
        out = 0.0
        for codes, s in self.stages:
            out = out + (codes[part].float() - 1.5) * s[part].float()
        return out

    def target(self, part):
        return self.w.reshape(-1, self.group)[part].float() - self.fixed_part(part)

    @property
    def fixed(self):
        out = torch.zeros(self.w.shape, dtype=torch.float32, device=self.w.device)
        flat = out.view(-1, self.group)
        for part in self.parts():
            flat[part] += self.fixed_part(part)
        return out

    @torch.no_grad()
    def start(self, look_ahead):
        groups, dev = self.w.numel() // self.group, self.w.device
        self.s0 = torch.empty(groups, 1, device=dev)
        for part in self.parts():
            self.s0[part] = _scale_search(self.target(part), 4, 32, look_ahead)
        self.v = torch.zeros(groups, self.group, device=dev, requires_grad=True)
        self.f = torch.ones_like(self.s0, requires_grad=True)
        self.best, self.mode = None, "train"

    @torch.no_grad()
    def snapshot(self):
        """Keeps the current state as the codes and bf16 scales it would be stored as."""
        s = (self.s0 * self.f).to(torch.bfloat16)
        codes = torch.empty_like(self.v, dtype=torch.uint8) if self.best is None else self.best[0]
        for part in self.parts():
            step = torch.floor(self.target(part) / s[part].float() + self.v[part])
            codes[part] = step.clamp_(-2, 1).add_(2).to(torch.uint8)
        self.best = codes, s

    def finish(self):
        codes, s = self.best
        self.stages.append(self.best)
        self.done.append((codes.reshape(self.w.shape).cpu(), s.reshape(self.w.shape[0], -1).cpu()))
        self.best = self.v = self.f = self.s0 = None
        self.mode = "fixed"

    def load(self, codes, scales):
        """Takes a finished stage back from its stored form, in place of training it."""
        self.best = codes.to(self.w.device).reshape(-1, self.group), scales.to(self.w.device).reshape(-1, 1)
        self.finish()

    def forward(self, x):
        if self.mode == "original":
            w = self.w.to(torch.bfloat16)
        elif self.mode == "fixed":
            w = torch.empty(self.w.shape, dtype=torch.bfloat16, device=self.w.device)
            flat = w.view(-1, self.group)
            for part in self.parts():
                flat[part] = self.fixed_part(part)
        else:
            w = _Rounded.apply(self.v, self.f, self)
        return F.linear(x, w, self.bias)


def _rel_loss(y, ref):
    """Squared error relative to each token's own size, so the few tokens with enormous
    activations do not drown out the rest."""
    y, ref = y.float(), ref.float()
    return (((y - ref) ** 2).sum(-1) / (ref ** 2).sum(-1).clamp_min(1e-6)).mean()


def _save_block(path, learned, settings):
    """Written under another name first, so a kill cannot leave a half-written block that looks finished."""
    stored = {f"{name}.{stage}.{kind}": t for name, m in learned.items() for stage, pair in enumerate(m.done)
              for kind, t in zip(("codes", "scales"), pair)}
    tmp = path.with_name(path.name + ".tmp")
    save_file(stored, tmp, metadata=settings)
    os.replace(tmp, path)


def _load_block(path, settings):
    with safe_open(path, framework="pt") as f:
        old = f.metadata() or {}
        if old != settings:
            differ = ", ".join(k for k in settings if old.get(k) != settings[k])
            raise ValueError(f"{path} was made with different settings ({differ}); "
                             "rerun with the old ones or move the checkpoint directory away")
        return {k: f.get_tensor(k) for k in f.keys()}


def learn(blocks, rotary, embed_fp, embed_q, ids, group=64, iters=(400, 200), batch=8, look_ahead=16.0, log=print,
          checkpoint=None, keep=True):
    """blocks yields (prefix, decoder layer on the GPU in bf16). Returns
    {weight name: [(codes, scales) for the base, (codes, scales) for the first residual]}.

    With checkpoint, a directory, each block is saved there as it finishes, and a block already
    saved is read back instead of trained, so a killed run carries on to the same result.
    keep=False returns nothing and leaves the blocks on disk only: the 7B's codes are 13 GB."""
    n, length = ids.shape
    if checkpoint is not None:
        checkpoint = pathlib.Path(checkpoint)
        checkpoint.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
        settings = {"group": str(group), "iters": str(list(iters)), "batch": str(batch),
                    "look_ahead": str(float(look_ahead)), "ids": f"{list(ids.shape)} {digest}"}
    pos = torch.arange(length, device="cuda")[None]
    pe = tuple(t.to(torch.bfloat16) for t in rotary(torch.zeros(1, 1, dtype=torch.bfloat16, device="cuda"), pos))

    def run(layer, x):
        y = layer(x, attention_mask=None, position_ids=pos, position_embeddings=pe)
        return y[0] if isinstance(y, tuple) else y

    def run_all(layer, xs):
        with torch.no_grad():
            return torch.cat([run(layer, xs[i:i + batch].cuda()).cpu() for i in range(0, n, batch)])

    fp = F.embedding(ids, embed_fp).to(torch.bfloat16)
    start = F.embedding(ids, embed_q).to(torch.bfloat16)
    streams = [start, start.clone()]                       # inputs as seen at 2-bit and at 4-bit
    out, gen = {}, torch.Generator().manual_seed(0)
    for index, (prefix, layer) in enumerate(blocks):
        t0 = time.time()
        learned = {}
        for name, m in list(layer.named_modules()):
            if isinstance(m, torch.nn.Linear):
                parent = layer.get_submodule(name.rpartition(".")[0])
                learned[name] = _Learned(m.weight.data, None if m.bias is None else m.bias.data, group)
                setattr(parent, name.rpartition(".")[2], learned[name])
        layer.requires_grad_(False)
        fp_next = run_all(layer, fp)
        path = None if checkpoint is None else checkpoint / f"block-{index}.safetensors"
        stored = _load_block(path, settings) if path is not None and path.exists() else None
        note = []
        for stage, steps in enumerate(iters):
            if stored is not None:
                for name, m in learned.items():
                    m.load(stored[f"{name}.{stage}.codes"], stored[f"{name}.{stage}.scales"])
                for _ in range(steps + 1):
                    torch.randperm(n, generator=gen)           # the draws training would have made
                streams[stage] = run_all(layer, streams[stage])
                continue
            for m in learned.values():
                m.start(look_ahead if stage == 0 else 0.0)
            vs, fs = [m.v for m in learned.values()], [m.f for m in learned.values()]
            best_loss, first = float("inf"), None
            recent = None
            for it in range(steps + 1):
                pick = torch.randperm(n, generator=gen)[:batch]
                loss = _rel_loss(run(layer, streams[stage][pick].cuda()), fp_next[pick].cuda())
                value = float(loss.detach())
                recent = value if recent is None else 0.9 * recent + 0.1 * value
                first = value if first is None else first
                if it >= steps // 2 and recent < best_loss:
                    for m in learned.values():
                        m.snapshot()
                    best_loss = recent
                if it == steps:
                    break
                grads = torch.autograd.grad(loss, vs + fs)
                lr = (1.0 / steps) * (1 - it / steps) * 2      # each offset can travel its full range
                with torch.no_grad():
                    for p, g in zip(vs, grads[:len(vs)]):
                        p.sub_(g.sign_(), alpha=lr).clamp_(-0.5, 0.5)
                    for p, g in zip(fs, grads[len(vs):]):
                        p.sub_(g.sign_(), alpha=lr * 0.5).clamp_(0.5, 1.5)
                del grads, g                                   # or they stay through the next backward
            del vs, fs, p, loss
            for m in learned.values():
                m.finish()
            streams[stage] = run_all(layer, streams[stage])
            note.append(f"{2 * (stage + 1)}-bit loss {first:.4f} -> {best_loss:.4f}")
        fp = fp_next
        if keep:
            for k, m in learned.items():
                out[f"{prefix}{k}.weight"] = m.done
        if stored is not None:
            log(f"{prefix} resumed from {path}")
        else:
            if path is not None:
                _save_block(path, learned, settings)
            log(f"{prefix} {'; '.join(note)}; {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        del layer, learned
        torch.cuda.empty_cache()
    return out
