import pytest
import torch
from progq import gsm8k, native
from progq.quant import dequantize, quantize, quantize_stage

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def weights(rows=512, cols=896, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, cols, generator=g) * 0.02
    w[::7, ::97] *= 12
    return w.to(torch.bfloat16)


def rel_mse(w, r):
    return float(((w.float() - r) ** 2).sum() / (w.float() ** 2).sum())


@pytest.mark.parametrize("w", [weights(), torch.randn(512, 896) * 0.02], ids=["outliers", "gaussian"])
def test_scales_match_brute_force_and_stages_reduce_error(w):
    q = quantize(w, look_ahead=0)
    e = [rel_mse(w, dequantize(q, b)) for b in (2, 4, 8)]
    assert e[0] > e[1] > e[2]
    x = w.float().reshape(-1, 64)[:500]
    got = ((x - dequantize(q, 2).reshape(-1, 64)[:500]) ** 2).sum(1)
    best = got.clone()
    for r in torch.linspace(0.02, 1.2, 600):
        s = x.abs().amax(1, keepdim=True) * r / 2
        best = torch.minimum(best, ((x - (torch.floor(x / s).clamp(-2, 1) + 0.5) * s) ** 2).sum(1))
    assert got.sum() < best.sum() * 1.001


def test_two_bit_scale_is_near_the_gaussian_optimum():
    # The best uniform 4-level quantiser of a Gaussian has error 0.1188 of the variance.
    w = torch.randn(1024, 1024)
    assert rel_mse(w, dequantize(quantize(w, group=1024, look_ahead=0), 2)) == pytest.approx(0.1188, abs=0.003)


def test_look_ahead_keeps_four_bit_close_to_direct_four_bit():
    x = weights().float()
    direct = quantize_stage(x.reshape(-1, 64), 16)[2].reshape(x.shape)
    ahead, plain = (rel_mse(x, dequantize(quantize(x, look_ahead=a), 4)) for a in (16.0, 0.0))
    assert ahead < 1.1 * rel_mse(x, direct) < plain


def test_embeddings_have_no_two_bit_stage():
    q = quantize(weights(), embed=True)
    assert torch.equal(dequantize(q, 2), dequantize(q, 4))
    assert not torch.equal(dequantize(q, 4), dequantize(q, 8))


def test_zero_group_stays_zero():
    w = weights()
    w[0] = 0
    assert dequantize(quantize(w), 8)[0].abs().max() < 1e-20


@cuda
@pytest.mark.parametrize("embed", [False, True])
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_kernel_matches_reference_exactly(embed, bits):
    q = quantize(weights(), embed=embed)
    out = torch.empty(q.codes.shape, dtype=torch.bfloat16, device="cuda")
    native.dequant_into(q.codes.cuda(), q.scales.cuda(), out, q.group, bits, embed)
    assert torch.equal(out.cpu(), dequantize(q, bits, torch.bfloat16))


@pytest.mark.parametrize("text,want", [
    ("so \\boxed{18}", 18), ("\\boxed{\\$1,234.50}", 1234.5), ("answer is 7 apples.", 7),
    ("\\boxed{\\frac{1}{2}}", 0.5), ("\\boxed{x} but 3", 3), ("no digits", None), ("= -4", -4),
    ("\\boxed{12\\text{ cm}}", 12)])
def test_extract(text, want):
    assert gsm8k.extract(text) == want
