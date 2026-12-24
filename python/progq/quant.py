"""Recurrent residual quantiser: the single definition of the weight format.

Linear weights:  2-bit base + 2-bit residual (= 4-bit) + 4-bit residual (= 8-bit)
Embedding/head:  4-bit base + 4-bit residual (= 8-bit); no 2-bit version exists.

Every stage maps code c in [0, L) to the mid-rise level (c - (L-1)/2) and multiplies it
by a bf16 scale shared by a group of `group` consecutive weights in a row. Each residual
is taken against the reconstruction with the *stored* (bf16-rounded) scale, so scale
rounding in one stage is corrected by the next.

The base scale is not chosen for 2-bit error alone. That clips the largest weights, and a
2-bit residual cannot repair a clipped weight. Instead it minimises
    (2-bit error) + look_ahead * (error of base + residual with residual scale = base / 4),
where the second term is the error of an ordinary uniform 16-level quantiser.
"""
from dataclasses import dataclass
import torch

LINEAR_LEVELS = (4, 4, 16)
EMBED_LEVELS = (16, 16)


def _fit(x, s, levels):
    """Least-squares scale for the codes that scale s produces, and the error it removes."""
    half = levels // 2
    q = torch.floor(x / s).clamp_(-half, half - 1).add_(0.5)
    xq = (x * q).sum(1, keepdim=True)
    qq = (q * q).sum(1, keepdim=True)
    return xq / qq, xq * xq / qq           # error = |x|^2 - gain


def _scale_search(x, levels, candidates, look_ahead=0.0):
    """x: [n, group] float32. Returns the per-group scale with the least error."""
    half = levels // 2
    peak = x.abs().amax(1, keepdim=True).clamp_min(1e-30)

    def score(s):
        fitted, gain = _fit(x, s, levels)
        if look_ahead:
            # Keep s itself: the 4-bit grid is s / 4, so s cannot be refitted freely.
            q = torch.floor(x / s).clamp_(-half, half - 1).add_(0.5)
            r = torch.floor(x / (s / 4)).clamp_(-8, 7).add_(0.5)
            gain = -((x - q * s) ** 2).sum(1, keepdim=True) \
                   - look_ahead * ((x - r * (s / 4)) ** 2).sum(1, keepdim=True)
            fitted = s
        return fitted, gain

    def keep_better(best, s):
        s, gain = score(s)
        if best is None:
            return s, gain
        better = gain > best[1]
        return torch.where(better, s, best[0]), torch.where(better, gain, best[1])

    best = None
    for r in torch.linspace(0.15, 1.0, candidates).tolist():
        best = keep_better(best, peak * (r / half))
    for step in ((0.985, 1.015) if look_ahead else (1.0, 1.0, 1.0)):
        best = keep_better(best, best[0].clamp_min(1e-30) * step)
    return best[0].clamp_min(1e-30)


def quantize_stage(x, levels, candidates=32, look_ahead=0.0):
    """Returns codes (uint8 [n, group]), scales (bf16 [n]) and the reconstruction."""
    half = levels // 2
    s = _scale_search(x, levels, candidates, look_ahead).to(torch.bfloat16)
    sf = s.float()
    code = torch.floor(x / sf).clamp_(-half, half - 1)
    recon = (code + 0.5) * sf
    return (code + half).to(torch.uint8), s.squeeze(1), recon


@dataclass
class QTensor:
    """codes packs every stage of one weight into one byte (first stage in the low bits)."""
    codes: torch.Tensor    # uint8 [rows, cols]
    scales: torch.Tensor   # bf16  [stages, rows, cols / group]
    group: int
    embed: bool

    @property
    def levels(self):
        return EMBED_LEVELS if self.embed else LINEAR_LEVELS


def stages_used(bits, embed):
    """How many stages are summed at an operating point."""
    if embed:
        return {2: 1, 4: 1, 8: 2}[bits]
    return {2: 1, 4: 2, 8: 3}[bits]


@torch.no_grad()
def quantize(w, group=64, embed=False, preset=(), look_ahead=16.0, chunk=1 << 25):
    """preset: optional (codes uint8 [rows, cols], scales bf16 [rows, cols/group]) for the
    first stages, from a better quantiser. The remaining stages are computed here."""
    rows, cols = w.shape
    if cols % group:
        raise ValueError(f"row length {cols} is not a multiple of group {group}")
    levels = EMBED_LEVELS if embed else LINEAR_LEVELS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    codes = torch.empty(rows, cols, dtype=torch.uint8)
    scales = torch.empty(len(levels), rows, cols // group, dtype=torch.bfloat16)
    step = max(1, chunk // cols)
    for r in range(0, rows, step):
        e = min(rows, r + step)
        x = w[r:e].to(dev, torch.float32).reshape(-1, group)
        packed = torch.zeros_like(x, dtype=torch.uint8)
        shift = 0
        for i, lv in enumerate(levels):
            if i < len(preset):
                c = preset[i][0][r:e].to(dev).reshape(-1, group)
                s = preset[i][1][r:e].to(dev).reshape(-1)
                recon = (c.float() - (lv - 1) / 2) * s.float()[:, None]
            else:
                c, s, recon = quantize_stage(x, lv, look_ahead=look_ahead if i == 0 and not embed else 0.0)
            packed |= c << shift
            shift += {4: 2, 16: 4}[lv]
            scales[i, r:e] = s.reshape(e - r, -1).cpu()
            x = x - recon
        codes[r:e] = packed.reshape(e - r, cols).cpu()
    return QTensor(codes, scales, group, embed)


def dequantize(q, bits, dtype=torch.float32):
    """Reference reconstruction, summed in float32. Works on any device."""
    out = torch.zeros(q.codes.shape, dtype=torch.float32, device=q.codes.device)
    shift = 0
    for i, lv in enumerate(q.levels[:stages_used(bits, q.embed)]):
        c = (q.codes >> shift) & (lv - 1)
        s = q.scales[i].float().repeat_interleave(q.group, dim=1)
        out += (c.float() - (lv - 1) / 2) * s
        shift += {4: 2, 16: 4}[lv]
    return out.to(dtype)
