"""Better 2-bit quantiser: block-wise learned rounding (SignRound, as in AutoRound).

For each decoder block, a rounding offset per weight and a scale factor per group are trained
with sign gradient descent so that the quantised block reproduces the 16-bit block's output.
The 2-bit base is trained first; the 2-bit residual is then trained on top of the frozen base,
so the 4-bit prefix is tuned as well. Biases and norms are untouched because every stage
shares the originals. The result is stored in the same format as the plain quantiser.
"""
import time
import torch
import torch.nn.functional as F
from .quant import _scale_search


class _Learned(torch.nn.Module):
    """Stands in for one nn.Linear while its block is being trained."""
    def __init__(self, weight, bias, group):
        super().__init__()
        self.w, self.bias, self.group = weight.float(), bias, group
        self.fixed, self.done, self.mode = torch.zeros_like(self.w), [], "original"

    def start(self, look_ahead):
        target = (self.w - self.fixed).reshape(-1, self.group)
        self.target = target
        self.s0 = _scale_search(target, 4, 32, look_ahead)
        self.v = torch.zeros_like(target, requires_grad=True)
        self.f = torch.ones_like(self.s0, requires_grad=True)
        self.mode = "train"

    def _codes(self, s):
        z = self.target / s + self.v
        z = z + (torch.floor(z) - z).detach()       # straight-through floor
        return z.clamp(-2, 1) + 0.5

    def snapshot(self):
        return self.v.detach().clone(), self.f.detach().clone()

    @torch.no_grad()
    def finish(self, best):
        self.v, self.f = best
        s = (self.s0 * self.f).to(torch.bfloat16)
        q = self._codes(s.float())
        self.fixed = self.fixed + (q * s.float()).reshape(self.w.shape)
        self.done.append(((q + 1.5).to(torch.uint8).reshape(self.w.shape).cpu(),
                          s.reshape(self.w.shape[0], -1).cpu()))
        self.target = self.v = self.f = self.s0 = None
        self.mode = "fixed"

    def forward(self, x):
        if self.mode == "original":
            w = self.w
        elif self.mode == "fixed":
            w = self.fixed
        else:
            s = self.s0 * self.f
            w = self.fixed + (self._codes(s) * s).reshape(self.w.shape)
        return F.linear(x, w.to(torch.bfloat16), self.bias)


def _rel_loss(y, ref):
    """Squared error relative to each token's own size, so the few tokens with enormous
    activations do not drown out the rest."""
    y, ref = y.float(), ref.float()
    return (((y - ref) ** 2).sum(-1) / (ref ** 2).sum(-1).clamp_min(1e-6)).mean()


def learn(blocks, rotary, embed_fp, embed_q, ids, group=64, iters=(400, 200), batch=8, look_ahead=16.0, log=print):
    """blocks yields (prefix, decoder layer on the GPU in bf16). Returns
    {weight name: [(codes, scales) for the base, (codes, scales) for the first residual]}."""
    n, length = ids.shape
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
    for prefix, layer in blocks:
        t0 = time.time()
        learned = {}
        for name, m in list(layer.named_modules()):
            if isinstance(m, torch.nn.Linear):
                parent = layer.get_submodule(name.rpartition(".")[0])
                learned[name] = _Learned(m.weight.data, None if m.bias is None else m.bias.data, group)
                setattr(parent, name.rpartition(".")[2], learned[name])
        layer.requires_grad_(False)
        fp_next = run_all(layer, fp)
        note = []
        for stage, steps in enumerate(iters):
            for m in learned.values():
                m.start(look_ahead if stage == 0 else 0.0)
            vs, fs = [m.v for m in learned.values()], [m.f for m in learned.values()]
            best, best_loss, first = None, float("inf"), None
            recent = None
            for it in range(steps + 1):
                pick = torch.randperm(n, generator=gen)[:batch]
                loss = _rel_loss(run(layer, streams[stage][pick].cuda()), fp_next[pick].cuda())
                value = float(loss)
                recent = value if recent is None else 0.9 * recent + 0.1 * value
                first = value if first is None else first
                if it >= steps // 2 and recent < best_loss:
                    best, best_loss = {k: m.snapshot() for k, m in learned.items()}, recent
                if it == steps:
                    break
                grads = torch.autograd.grad(loss, vs + fs)
                lr = (1.0 / steps) * (1 - it / steps) * 2      # each offset can travel its full range
                with torch.no_grad():
                    for p, g in zip(vs, grads[:len(vs)]):
                        p.sub_(g.sign_(), alpha=lr).clamp_(-0.5, 0.5)
                    for p, g in zip(fs, grads[len(vs):]):
                        p.sub_(g.sign_(), alpha=lr * 0.5).clamp_(0.5, 1.5)
            for k, m in learned.items():
                m.finish(best[k])
            streams[stage] = run_all(layer, streams[stage])
            note.append(f"{2 * (stage + 1)}-bit loss {first:.4f} -> {best_loss:.4f}")
            del best, vs, fs, grads, loss
        fp = fp_next
        for k, m in learned.items():
            out[f"{prefix}{k}.weight"] = m.done
        log(f"{prefix} {'; '.join(note)}; {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        del layer, learned
        torch.cuda.empty_cache()
    return out
