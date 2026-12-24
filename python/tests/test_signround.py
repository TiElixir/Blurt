import copy
import re

import pytest
import torch
import torch.nn.functional as F
from progq import signround
from progq.quant import quantize_stage

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
GROUP = 64


def reference(w, fixed, s0, v, f):
    """The trained weight written for plain autograd."""
    s = s0 * f
    z = (w.float() - fixed).reshape(-1, GROUP) / s + v
    z = z + (torch.floor(z) - z).detach()
    return (fixed + ((z.clamp(-2, 1) + 0.5) * s).reshape(w.shape)).to(torch.bfloat16)


def rebuild(stages):
    """What (codes, scales) pairs of the stored format add up to."""
    return sum((c.float() - 1.5) * s.float().repeat_interleave(GROUP, dim=1) for c, s in stages)


def perturb(m, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.v.copy_(torch.rand(m.v.shape, generator=g) - 0.5)
        m.f.copy_(torch.rand(m.f.shape, generator=g) + 0.5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_weight_function_matches_plain_autograd(device, monkeypatch):
    monkeypatch.setattr(signround, "_CHUNK", 5 * GROUP)         # many chunks and a short last one
    g = torch.Generator().manual_seed(0)
    w = torch.randn(96, 256, generator=g) * 0.02
    w[::5, ::37] *= 12
    w = w.to(torch.bfloat16).to(device)
    x = torch.randn(8, 256, generator=g).to(device, torch.bfloat16)
    y = torch.randn(8, 96, generator=g).to(device)
    m = signround._Learned(w, None, GROUP)
    for stage, look_ahead in enumerate((16.0, 0.0)):
        fixed = rebuild(m.done).to(device) if m.done else torch.zeros_like(w, dtype=torch.float32)
        assert torch.equal(m.fixed, fixed)
        assert bool(fixed.any()) == bool(stage)
        m.start(look_ahead)
        assert torch.equal(m.s0, signround._scale_search((w.float() - fixed).reshape(-1, GROUP), 4, 32, look_ahead))
        perturb(m, stage + 1)
        v, f = (t.detach().clone().requires_grad_() for t in (m.v, m.f))

        z = (w.float() - fixed).reshape(-1, GROUP) / (m.s0 * m.f) + m.v
        outside = (z < -2) | (z >= 2)
        assert outside.any() and not outside.all()
        no_grad = (z < -1) | (z >= 1)        # clamp passes nothing on its bounds either

        got_w = signround._Rounded.apply(m.v, m.f, m)
        want_w = reference(w, fixed, m.s0, v, f)
        assert torch.equal(got_w, want_w)

        got = torch.autograd.grad(((m(x).float() - y) ** 2).mean(), (m.v, m.f))
        want = torch.autograd.grad(((F.linear(x, reference(w, fixed, m.s0, v, f)).float() - y) ** 2).mean(), (v, f))
        assert torch.equal(got[0], want[0])
        assert (got[0][no_grad] == 0).all() and got[0][~no_grad].any()
        assert torch.equal(got[1], want[1])

        m.snapshot()
        s = (m.s0 * m.f).detach().to(torch.bfloat16)
        step = torch.floor((w.float() - fixed).reshape(-1, GROUP) / s.float() + m.v.detach())
        m.finish()
        codes, scales = m.done[-1]
        assert codes.dtype == torch.uint8 and scales.dtype == torch.bfloat16
        assert torch.equal(codes, (step.clamp(-2, 1) + 2).to(torch.uint8).reshape(w.shape).cpu())
        assert torch.equal(scales, s.reshape(w.shape[0], -1).cpu())
        assert torch.equal(m.fixed.cpu(), rebuild(m.done))
        assert torch.equal(m(x), F.linear(x, rebuild(m.done).to(device, torch.bfloat16)))


def tiny_block(seed=0):
    from transformers import Qwen2Config
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding
    cfg = Qwen2Config(vocab_size=200, hidden_size=256, intermediate_size=1024, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2)
    cfg._attn_implementation = "sdpa"
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        layer = Qwen2DecoderLayer(cfg, 0).to(torch.bfloat16).cuda().eval()
        embed = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.5
        noisy = embed + torch.randn_like(embed) * 0.02
        ids = torch.randint(cfg.vocab_size, (16, 32))
    return layer, Qwen2RotaryEmbedding(cfg).cuda(), embed, noisy, ids


def block_loss(layer, rotary, embed_in, embed_ref, ids, ref_layer):
    pos = torch.arange(ids.shape[1], device="cuda")[None]
    pe = tuple(t.to(torch.bfloat16) for t in rotary(torch.zeros(1, 1, dtype=torch.bfloat16, device="cuda"), pos))
    outs = []
    for net, table in ((layer, embed_in), (ref_layer, embed_ref)):
        x = F.embedding(ids, table).to(torch.bfloat16).cuda()
        with torch.no_grad():
            y = net(x, attention_mask=None, position_ids=pos, position_embeddings=pe)
        outs.append(y[0] if isinstance(y, tuple) else y)
    return float(signround._rel_loss(*outs))


@cuda
def test_learn_lowers_loss_and_is_deterministic():
    layer, rotary, embed, noisy, ids = tiny_block()
    original = copy.deepcopy(layer)
    names = [n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
    log = []
    runs = [signround.learn([("p.", net)], rotary, embed, noisy, ids, GROUP, iters=(60, 30), batch=4, log=log.append)
            for net in (layer, copy.deepcopy(original))]

    assert list(runs[0]) == [f"p.{n}.weight" for n in names]
    for name, stages in runs[0].items():
        rows, cols = original.get_submodule(name[2:-7]).weight.shape
        assert len(stages) == 2
        for (codes, scales), (codes2, scales2) in zip(stages, runs[1][name]):
            assert codes.dtype == torch.uint8 and codes.shape == (rows, cols) and codes.max() <= 3
            assert scales.dtype == torch.bfloat16 and scales.shape == (rows, cols // GROUP)
            assert torch.equal(codes, codes2) and torch.equal(scales, scales2)

    losses = re.findall(r"loss ([\d.]+) -> ([\d.]+)", log[0])
    assert len(losses) == 2 and all(float(best) < float(first) for first, best in losses)

    # And independently of the log: the stored 2-bit weights beat the untrained ones.
    plain, trained = copy.deepcopy(original), copy.deepcopy(original)
    for n in names:
        w = original.get_submodule(n).weight.data
        x = w.float().reshape(-1, GROUP)
        plain.get_submodule(n).weight.data = quantize_stage(x, 4, look_ahead=16.0)[2].reshape(w.shape).to(w.dtype)
        base = rebuild(runs[0][f"p.{n}.weight"][:1]).to(w.device, w.dtype)
        trained.get_submodule(n).weight.data = base
    loss = [block_loss(net, rotary, noisy, embed, ids, original) for net in (plain, trained)]
    assert loss[1] < loss[0]


def assert_same(got, want):
    assert list(got) == list(want)
    for name, stages in want.items():
        for (codes, scales), (codes2, scales2) in zip(stages, got[name], strict=True):
            assert torch.equal(codes, codes2) and torch.equal(scales, scales2), name


@cuda
def test_learn_resumes_from_checkpoint_bit_identically(tmp_path):
    originals, rotaries, embeds, noisies, all_ids = zip(*(tiny_block(seed) for seed in range(3)))
    rotary, embed, noisy, ids = rotaries[0], embeds[0], noisies[0], all_ids[0]

    def run(checkpoint, stop=3, ids=ids, iters=(12, 8), log=lambda s: None):
        def blocks():
            for i, layer in enumerate(originals):
                if i == stop:
                    raise KeyboardInterrupt
                yield f"p{i}.", copy.deepcopy(layer)
        return signround.learn(blocks(), rotary, embed, noisy, ids, GROUP, iters=iters, batch=4, log=log,
                               checkpoint=checkpoint)

    want = run(None)
    for stop in (1, 2):
        folder = tmp_path / f"stop{stop}"
        with pytest.raises(KeyboardInterrupt):
            run(folder, stop)
        assert sorted(p.name for p in folder.iterdir()) == [f"block-{i}.safetensors" for i in range(stop)]
        (folder / f"block-{stop}.safetensors.tmp").write_bytes(b"killed while writing")
        log = []
        assert_same(run(folder, log=log.append), want)
        assert ["resumed" in line for line in log] == [i < stop for i in range(3)]
        assert sorted(p.name for p in folder.iterdir()) == [f"block-{i}.safetensors" for i in range(3)]
    assert_same(run(folder), want)              # every block read back

    with pytest.raises(ValueError, match=r"different settings \(iters\)"):
        run(folder, iters=(12, 9))
    with pytest.raises(ValueError, match=r"different settings \(ids\)"):
        run(folder, ids=ids.flip(0))
