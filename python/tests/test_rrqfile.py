import json
import math
import pathlib
import struct

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import convert
from progq import rrqfile
from progq.quant import QTensor, dequantize, quantize
from progq.sim import is_embed, is_quantized

HIDDEN, INTER, HEADS, KV, LAYERS, VOCAB = 128, 192, 4, 2, 2, 320


def shapes(tied):
    out = {"model.embed_tokens.weight": [VOCAB, HIDDEN], "model.norm.weight": [HIDDEN]}
    if not tied:
        out["lm_head.weight"] = [VOCAB, HIDDEN]
    kv = KV * HIDDEN // HEADS
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        out |= {p + "input_layernorm.weight": [HIDDEN], p + "post_attention_layernorm.weight": [HIDDEN],
                p + "self_attn.o_proj.weight": [HIDDEN, HIDDEN], p + "mlp.gate_proj.weight": [INTER, HIDDEN],
                p + "mlp.up_proj.weight": [INTER, HIDDEN], p + "mlp.down_proj.weight": [HIDDEN, INTER]}
        for x, n in zip("qkv", (HIDDEN, kv, kv)):
            out |= {f"{p}self_attn.{x}_proj.weight": [n, HIDDEN], f"{p}self_attn.{x}_proj.bias": [n]}
    return out


class Model:
    def __init__(self, root, tied):
        self.dir, self.path, self.tied = root / "model", root / "model.rrq", tied
        self.dir.mkdir()
        g = torch.Generator().manual_seed(0)
        self.w = {n: (torch.randn(s, generator=g) * 0.02).to(torch.bfloat16) for n, s in shapes(tied).items()}
        names = sorted(self.w)                                   # two shards, not in execution order
        for i in (0, 1):
            save_file({n: self.w[n] for n in names[i::2]}, self.dir / f"model-{i}.safetensors")
        (self.dir / "config.json").write_text(json.dumps(dict(
            hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV,
            intermediate_size=INTER, vocab_size=VOCAB, rope_theta=1e6, rms_norm_eps=1e-6,
            tie_word_embeddings=tied, max_position_embeddings=512, hidden_act="silu")))
        (self.dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [7, 3]}))
        self.q = {n: quantize(w, embed=is_embed(n)) for n, w in self.w.items() if is_quantized(n)}
        rrqfile.write(self.path, self.dir, self.q.__getitem__, "plain")

    def open(self):
        return rrqfile.RRQ(self.path, self.dir)


@pytest.fixture(scope="module", params=[True, False], ids=["tied", "untied"])
def model(request, tmp_path_factory):
    return Model(tmp_path_factory.mktemp("rrq"), request.param)


@pytest.fixture
def fresh(tmp_path):
    """A model of its own, for tests that damage files."""
    return Model(tmp_path, False)


def flip(path, at):
    data = bytearray(path.read_bytes())
    data[at] ^= 1
    path.write_bytes(data)


def prefix_mask(q, bits):
    n = rrqfile.stages_used(bits, q.embed)
    return n, sum((lv - 1) << s for lv, s in zip(q.levels[:n], rrqfile.SHIFT["embed" if q.embed else "linear"]))


@pytest.mark.parametrize("preload", [False, True])
def test_round_trip(model, preload):
    r = model.open()
    if preload:
        for s in (2, 0, 1):
            r.load_stage(s)
    assert set(r.tensors) == set(model.w)
    for name, w in model.w.items():
        assert convert.same_bits(r.full(name), w)
        if not is_quantized(name):
            assert convert.same_bits(r.plain(name), w)
            continue
        q = model.q[name]
        for bits in (2, 4, 8):
            got = r.qtensor(name, bits)
            n, mask = prefix_mask(q, bits)
            assert torch.equal(got.codes, q.codes & mask)
            assert convert.same_bits(got.scales, q.scales[:n])
            assert convert.same_bits(dequantize(got, bits), dequantize(q, bits))


def test_a_stage_is_enough_for_its_precision(model):
    """Stage 0 alone serves 2-bit, and 4-bit embeddings."""
    r = model.open()
    r.load_stage(0)
    r.path = pathlib.Path("nowhere")           # any further read of the file would fail
    name = "model.layers.1.mlp.up_proj.weight"
    assert torch.equal(dequantize(r.qtensor(name, 2), 2), dequantize(model.q[name], 2))
    name = "model.embed_tokens.weight"
    assert torch.equal(dequantize(r.qtensor(name, 4), 4), dequantize(model.q[name], 4))


def test_layout_and_ordering(model):
    r = model.open()
    raw = model.path.read_bytes()
    assert r.header_len % 4096 == 0 and r.stages[0]["offset"] == r.header_len
    assert [s["offset"] + s["length"] for s in r.stages] == [r.stages[1]["offset"], r.stages[2]["offset"], len(raw)]
    assert all(s["offset"] % 4096 == 0 and s["length"] % 4096 == 0 for s in r.stages)

    names = [t["name"] for t in r.header["tensors"]]
    assert names[0] == "model.embed_tokens.weight"
    assert names[-1] == ("model.norm.weight" if model.tied else "lm_head.weight")
    layer = [n.removeprefix("model.layers.0.") for n in names if n.startswith("model.layers.0.")]
    assert layer == list(rrqfile.LAYER) and names.index("model.layers.1.input_layernorm.weight") == len(layer) + 1

    for s, stage in enumerate(r.stages):
        used, end = np.zeros(stage["length"], bool), 0
        for t in r.header["tensors"]:
            for at, n in (t["stages"][s] or {}).values():            # codes, then scales
                assert at % 256 == 0 and end <= at < end + 256
                used[at:at + n], end = True, at + n
        assert stage["length"] - end < 4096
        assert not np.frombuffer(raw, np.uint8, stage["length"], stage["offset"])[~used].any()
    for t in r.header["tensors"]:
        have = [s for s, parts in enumerate(t["stages"]) if parts]
        assert have == {"linear": [0, 1, 2], "embed": [0, 2], "plain": [0]}[t["kind"]]
        if t["kind"] == "linear":
            assert [t["stages"][s]["codes"][1] * 8 // math.prod(t["shape"]) for s in have] == [2, 2, 4]

    assert r.header["config"]["eos_token_ids"] == [7, 3]
    assert r.header["config"]["tie_word_embeddings"] == model.tied
    assert [f["name"] for f in r.header["sources"]] == ["model-0.safetensors", "model-1.safetensors"]
    assert str(model.dir.parent.name) not in json.dumps(r.header)


def test_size_report_adds_up(model):
    report = rrqfile.size_report(model.open())
    assert report["file_bytes"] == model.path.stat().st_size
    assert report["parameters"] == sum(w.numel() for w in model.w.values())
    assert report["original_16bit_tensor_bytes"] == 2 * report["parameters"]
    s0, s1, s2 = report["stages"]
    linear = sum(w.numel() for n, w in model.w.items() if is_quantized(n) and not is_embed(n))
    assert [s0["linear_codes"], s1["linear_codes"], s2["linear_codes"]] == [linear // 4, linear // 4, linear // 2]
    assert s1["embed_head_codes"] == s1["embed_head_scales"] == s1["norms_biases"] == s2["norms_biases"] == 0
    assert report["cumulative_bytes"][8] == report["file_bytes"]


def spec_read(path, name, bits):
    """A second reader, written from docs/FORMAT.md alone."""
    raw = path.read_bytes()
    magic, version, json_len, header_len = struct.unpack_from("<8sIIQ", raw)
    assert (magic, version) == (b"RRQFILE\0", 1)
    h = json.loads(raw[24:24 + json_len])
    t = next(t for t in h["tensors"] if t["name"] == name)
    rows, cols = t["shape"]
    stages = {"linear": {2: [0], 4: [0, 1], 8: [0, 1, 2]}, "embed": {2: [0], 4: [0], 8: [0, 2]}}[t["kind"]][bits]
    w = np.zeros((rows, cols), np.float32)
    for s in stages:
        levels, parts, base = h["levels"][t["kind"]][s], t["stages"][s], h["stages"][s]["offset"]
        width = {4: 2, 16: 4}[levels]
        data = np.frombuffer(raw, np.uint8, parts["codes"][1], base + parts["codes"][0])
        code = np.stack([data >> i & levels - 1 for i in range(0, 8, width)], 1).reshape(rows, cols)
        u16 = np.frombuffer(raw, "<u2", parts["scales"][1] // 2, base + parts["scales"][0])
        scale = (u16.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols // h["group_size"])
        w += (code.astype(np.float32) - np.float32((levels - 1) / 2)) * np.repeat(scale, h["group_size"], 1)
    return torch.from_numpy(w)


def test_reader_written_from_the_spec_agrees(model):
    for name, q in model.q.items():
        for bits in (2, 4, 8):
            assert convert.same_bits(spec_read(model.path, name, bits), dequantize(q, bits))


def test_worked_example_in_the_spec():
    codes = [np.zeros(64, np.uint8) for _ in range(3)]
    codes[0][:4], codes[1][:4], codes[2][:4] = [3, 0, 2, 1], [1, 2, 2, 0], [9, 3, 15, 0]
    packed = codes[0] | codes[1] << 2 | codes[2] << 4
    assert bytes(rrqfile.pack(packed, 0, 2)[:1]) == b"\x63"
    assert bytes(rrqfile.pack(packed, 2, 2)[:1]) == b"\x29"
    assert bytes(rrqfile.pack(packed, 4, 4)[:2]) == b"\x39\x0f"
    for c, shift, bits in zip(codes, (0, 2, 4), (2, 2, 4)):
        assert np.array_equal(rrqfile.unpack(rrqfile.pack(packed, shift, bits), bits), c)
    scales = torch.tensor([2.0 ** -6, 2.0 ** -8, 2.0 ** -12], dtype=torch.bfloat16).reshape(3, 1, 1)
    assert bytes(rrqfile.as_bytes(scales)) == bytes.fromhex("803C 803B 8039")
    q = QTensor(torch.from_numpy(packed)[None], scales, 64, False)
    assert dequantize(q, 2)[0, :4].tolist() == [0.0234375, -0.0234375, 0.0078125, -0.0078125]
    assert dequantize(q, 4)[0, :4].tolist() == [0.021484375, -0.021484375, 0.009765625, -0.013671875]
    assert dequantize(q, 8)[0, :4].tolist() == [0.0218505859375, -0.0225830078125, 0.0115966796875,
                                               -0.0155029296875]


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_corrupted_stage_is_detected(fresh, stage):
    offset, length = (fresh.open().stages[stage][k] for k in ("offset", "length"))
    flip(fresh.path, offset + length // 2)
    r = fresh.open()
    with pytest.raises(ValueError, match=f"stage {stage} is corrupted"):
        r.load_stage(stage)
    with pytest.raises(ValueError, match="corrupted"):
        r.verify_stage(stage)
    with pytest.raises(ValueError, match="corrupted"):                  # also without loading first
        r.qtensor("model.layers.0.self_attn.q_proj.weight", 8)
    for other in {0, 1, 2} - {stage}:
        r.load_stage(other)


def test_damaged_preamble_or_length_is_rejected(fresh):
    data = fresh.path.read_bytes()
    for bad, what in ((b"x" + data[1:], "not an rrq"), (data[:8] + b"\2" + data[9:], "version"),
                      (data[:-4096], "wrong size")):
        fresh.path.write_bytes(bad)
        with pytest.raises(ValueError, match=what):
            fresh.open()


def test_tampered_or_missing_source_is_detected(fresh):
    r = fresh.open()
    name = "model.norm.weight"
    source = fresh.dir / r.header["sources"][r.tensors[name]["source"]["file"]]["name"]
    good = source.read_bytes()
    flip(source, len(good) - 1)                                          # same size, one bit
    with pytest.raises(ValueError, match="not the file"):
        fresh.open().full(name)
    source.write_bytes(good + b"\0")
    with pytest.raises(ValueError, match="not the file"):
        fresh.open().full(name)
    source.unlink()
    with pytest.raises(FileNotFoundError):
        fresh.open().full(name)
    assert convert.same_bits(fresh.open().plain(name), fresh.w[name])    # the .rrq itself still works
    with pytest.raises(ValueError, match="model directory"):
        rrqfile.RRQ(fresh.path).full(name)


def test_verify(fresh):
    got = convert.verify(fresh.path, fresh.dir, fresh.q.__getitem__)
    assert got == {"tensors": len(fresh.w), "quantised": len(fresh.q), "norms_biases": len(fresh.w) - len(fresh.q)}
    name = "model.layers.1.self_attn.v_proj.weight"
    fresh.q[name].codes[3, 5] ^= 16                                      # one 8-bit code of one weight
    with pytest.raises(ValueError, match=f"{name}: reconstruction differs at 8-bit"):
        convert.verify(fresh.path, fresh.dir, fresh.q.__getitem__)


def test_failed_write_leaves_no_output(fresh, tmp_path):
    def codes(name):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        rrqfile.write(tmp_path / "other.rrq", fresh.dir, codes, "plain")
    assert not (tmp_path / "other.rrq").exists()
