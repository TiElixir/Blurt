"""The .rrq staged weight file: writer and reader. docs/FORMAT.md is the specification.

A header, then three stages, each one aligned contiguous region: 0 holds what is needed to run
at 2-bit, 1 adds the 4-bit residual of the linear weights and 2 the 8-bit residual. The 16-bit
weights are not copied: the header points into the original safetensors files.

All file access is plain reads and writes, one blob at a time. Nothing is memory mapped, so a
7B model never has to be committed in host memory.
"""
import hashlib
import json
import math
import os
import pathlib
import struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from .quant import EMBED_LEVELS, LINEAR_LEVELS, QTensor, stages_used
from .sim import EMBED, HEAD, is_embed, is_quantized

MAGIC = b"RRQFILE\0"
VERSION = 1
PREAMBLE = struct.Struct("<8sIIQ")      # magic, version, JSON length, total header length
ALIGN = 4096                            # header length, stage offsets and stage lengths
BLOB_ALIGN = 256                        # every codes or scales blob, from its stage start
STAGES = 3
FILE_STAGE = {"linear": (0, 1, 2), "embed": (0, 2)}     # where each QTensor stage is stored
LEVELS = {"linear": LINEAR_LEVELS, "embed": EMBED_LEVELS}
BITS = {k: tuple(int(math.log2(n)) for n in v) for k, v in LEVELS.items()}
SHIFT = {k: tuple(sum(v[:i]) for i in range(len(v))) for k, v in BITS.items()}      # in QTensor.codes
CONFIG = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
          "intermediate_size", "vocab_size", "rope_theta", "rms_norm_eps", "tie_word_embeddings",
          "max_position_embeddings", "hidden_act")
LAYER = ("input_layernorm.weight",
         *(f"self_attn.{p}_proj.{t}" for p in "qkv" for t in ("weight", "bias")),
         "self_attn.o_proj.weight", "post_attention_layernorm.weight",
         *(f"mlp.{p}_proj.weight" for p in ("gate", "up", "down")))


def kind_of(name):
    return "embed" if is_embed(name) else "linear" if is_quantized(name) else "plain"


def execution_order(layers, tied):
    return [EMBED, *(f"model.layers.{i}.{t}" for i in range(layers) for t in LAYER), "model.norm.weight",
            *([] if tied else [HEAD])]


def align(n, a):
    return (n + a - 1) // a * a


def read(path, offset, length):
    """A new uint8 array holding one span of a file."""
    out = np.empty(length, np.uint8)
    with open(path, "rb") as f:
        f.seek(offset)
        if f.readinto(out) != length:
            raise ValueError(f"{path} is truncated")
    return out


def as_tensor(data, shape, dtype=torch.bfloat16):
    return torch.from_numpy(data).view(dtype).reshape(shape)


def as_bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8).numpy()


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(codes, shift, bits):
    """Takes the `bits` wide field at `shift` from each byte of codes (uint8 numpy, a multiple of 4
    long) and packs those fields, the first one in the lowest bits."""
    if bits == 2:
        v = (codes.reshape(-1).view("<u4") >> shift) & 0x03030303
        return (v | v >> 6 | v >> 12 | v >> 18).astype(np.uint8)
    v = (codes.reshape(-1).view("<u2") >> shift) & 0x0F0F
    return (v | v >> 4).astype(np.uint8)


def unpack(data, bits):
    """The inverse of pack: one code per byte."""
    if bits == 2:
        v = data.astype("<u4")
        return ((v | v << 6 | v << 12 | v << 18) & 0x03030303).view(np.uint8)
    v = data.astype("<u2")
    return ((v | v << 4) & 0x0F0F).view(np.uint8)


class SafeTensors:
    """Reads safetensors files one tensor at a time, without mapping them."""
    def __init__(self, *files):
        self.files = [pathlib.Path(f) for f in files]
        self.index, self.metadata = {}, {}          # name -> (file number, dtype, shape, offset, length)
        for i, path in enumerate(self.files):
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                head = json.loads(f.read(n))
            self.metadata.update(head.pop("__metadata__", {}))
            for name, t in head.items():
                a, b = t["data_offsets"]
                self.index[name] = (i, t["dtype"], t["shape"], 8 + n + a, b - a)

    def __getitem__(self, name):
        i, dtype, shape, offset, length = self.index[name]
        dtype = {"BF16": torch.bfloat16, "U8": torch.uint8}[dtype]
        return as_tensor(read(self.files[i], offset, length), shape, dtype)


def _blob_lengths(kind, shape, group):
    """Per file stage, {part: bytes} or None."""
    if kind == "plain":
        return [{"data": 2 * math.prod(shape)}, None, None]
    rows, cols = shape
    if cols % group or group % 4:
        raise ValueError(f"row length {cols} and group {group} do not give whole bytes per group")
    out = [None] * STAGES
    for s, bits in zip(FILE_STAGE[kind], BITS[kind]):
        out[s] = {"codes": rows * cols * bits // 8, "scales": rows * cols // group * 2}
    return out


def _header(model_dir, source, quantiser, group):
    """Everything in the header except the stage offsets and checksums. The layout follows from
    the tensor shapes alone, so it is known before any weight is read."""
    cfg = json.loads((model_dir / "config.json").read_text())
    if cfg.get("use_sliding_window") or cfg.get("rope_scaling"):
        raise ValueError("sliding window and rope scaling are not part of the format")
    eos = json.loads((model_dir / "generation_config.json").read_text())["eos_token_id"]
    order = execution_order(cfg["num_hidden_layers"], cfg["tie_word_embeddings"])
    if set(order) != set(source.index):
        raise ValueError(f"unexpected tensors {sorted(set(source.index) - set(order))}, "
                         f"missing {sorted(set(order) - set(source.index))}")
    tensors, ends = [], [0] * STAGES
    for name in order:
        i, dtype, shape, offset, length = source.index[name]
        kind = kind_of(name)
        if dtype != "BF16" or length != 2 * math.prod(shape):
            raise ValueError(f"{name} is not plain bf16")
        stages = []
        for s, parts in enumerate(_blob_lengths(kind, shape, group)):
            for part, n in (parts or {}).items():
                at = align(ends[s], BLOB_ALIGN)
                parts[part], ends[s] = [at, n], at + n
            stages.append(parts)
        tensors.append({"name": name, "kind": kind, "shape": shape,
                        "source": {"file": i, "offset": offset, "length": length}, "stages": stages})
    with ThreadPoolExecutor() as pool:
        shas = list(pool.map(file_sha256, source.files))
    return {"model": model_dir.name, "quantiser": quantiser, "group_size": group,
            "alignment": ALIGN, "blob_alignment": BLOB_ALIGN,
            "levels": {"linear": list(LINEAR_LEVELS), "embed": [EMBED_LEVELS[0], None, EMBED_LEVELS[1]]},
            "config": {**{k: cfg[k] for k in CONFIG},
                       "eos_token_ids": eos if isinstance(eos, list) else [eos]},
            "stages": [{"offset": 0, "length": align(n, ALIGN), "sha256": "0" * 64} for n in ends],
            "sources": [{"name": f.name, "size": f.stat().st_size, "sha256": h}
                        for f, h in zip(source.files, shas)],
            "tensors": tensors}


def _place(header):
    """Sets the stage offsets. Returns the header length, which depends on their digits."""
    length = ALIGN
    while True:
        at = length
        for stage in header["stages"]:
            stage["offset"], at = at, at + stage["length"]
        need = align(PREAMBLE.size + len(_json(header)), ALIGN)
        if need == length:
            return length
        length = need


def _json(header):
    return json.dumps(header, separators=(",", ":")).encode()


def write(out, model_dir, codes, quantiser, group=64):
    """Writes model_dir as a .rrq file. codes(name) returns the QTensor of a quantised tensor.
    The file appears under its own name only once it is complete."""
    out, model_dir = pathlib.Path(out), pathlib.Path(model_dir)
    source = SafeTensors(*sorted(model_dir.glob("*.safetensors")))
    header = _header(model_dir, source, quantiser, group)
    header_len = _place(header)
    stages = header["stages"]
    hashes, done = [hashlib.sha256() for _ in stages], [0] * STAGES
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        def put(s, at, data):
            """Blobs of one stage arrive in offset order, so its checksum can run alongside."""
            f.seek(stages[s]["offset"] + done[s])
            for chunk in (bytes(at - done[s]), data):
                f.write(chunk)
                hashes[s].update(chunk)
            done[s] = at + len(data)

        for t in header["tensors"]:
            name, kind = t["name"], t["kind"]
            if kind == "plain":
                put(0, t["stages"][0]["data"][0], as_bytes(source[name]))
                continue
            q = codes(name)
            rows, cols = t["shape"]
            if (list(q.codes.shape) != t["shape"] or q.group != group or q.embed != (kind == "embed")
                    or list(q.scales.shape) != [len(LEVELS[kind]), rows, cols // group]):
                raise ValueError(f"codes of {name} do not match the model")
            packed = q.codes.contiguous().numpy()
            for i, s in enumerate(FILE_STAGE[kind]):
                parts = t["stages"][s]
                put(s, parts["codes"][0], pack(packed, SHIFT[kind][i], BITS[kind][i]))
                put(s, parts["scales"][0], as_bytes(q.scales[i]))
        for s, stage in enumerate(stages):
            put(s, stage["length"], b"")                    # pad to the stage length
            stage["sha256"] = hashes[s].hexdigest()
        text = _json(header)
        f.seek(0)
        f.write((PREAMBLE.pack(MAGIC, VERSION, len(text), header_len) + text).ljust(header_len, b"\0"))
    os.replace(tmp, out)


class RRQ:
    """Reader. Stages load independently. Nothing is used before its checksum has been checked:
    a stage as a whole, and each source file before the first 16-bit read from it."""
    def __init__(self, path, model_dir=None):
        self.path, self.model_dir = pathlib.Path(path), model_dir and pathlib.Path(model_dir)
        with open(self.path, "rb") as f:
            preamble = f.read(PREAMBLE.size)
            if len(preamble) != PREAMBLE.size or not preamble.startswith(MAGIC):
                raise ValueError(f"{path} is not an rrq file")
            _, version, json_len, self.header_len = PREAMBLE.unpack(preamble)
            if version != VERSION:
                raise ValueError(f"{path} has format version {version}, this reader has {VERSION}")
            self.header = json.loads(f.read(json_len))
        self.stages, self.group = self.header["stages"], self.header["group_size"]
        if self.path.stat().st_size != self.stages[-1]["offset"] + self.stages[-1]["length"]:
            raise ValueError(f"{path} has the wrong size")
        self.tensors = {t["name"]: t for t in self.header["tensors"]}      # in execution order
        self.loaded, self._checked, self._sources = {}, set(), set()

    def _check(self, s, digest):
        if digest != self.stages[s]["sha256"]:
            raise ValueError(f"{self.path}: stage {s} is corrupted (checksum mismatch)")
        self._checked.add(s)

    def verify_stage(self, s, chunk=1 << 24):
        h = hashlib.sha256()
        with open(self.path, "rb") as f:
            f.seek(self.stages[s]["offset"])
            left = self.stages[s]["length"]
            while left:
                data = f.read(min(chunk, left))
                if not data:
                    raise ValueError(f"{self.path} is truncated")
                h.update(data)
                left -= len(data)
        self._check(s, h.hexdigest())

    def load_stage(self, s):
        """The whole region with one read. It serves later requests until `del self.loaded[s]`."""
        data = read(self.path, self.stages[s]["offset"], self.stages[s]["length"])
        self._check(s, hashlib.sha256(data).hexdigest())
        self.loaded[s] = data
        return data

    def _blob(self, s, at, length):
        if s in self.loaded:
            return self.loaded[s][at:at + length]
        if s not in self._checked:
            self.verify_stage(s)
        return read(self.path, self.stages[s]["offset"] + at, length)

    def qtensor(self, name, bits):
        """The prefix of a quantised weight needed at 2, 4 or 8 bits."""
        t = self.tensors[name]
        kind, (rows, cols) = t["kind"], t["shape"]
        codes, scales = np.zeros(rows * cols, np.uint8), []
        for i, s in enumerate(FILE_STAGE[kind][:stages_used(bits, kind == "embed")]):
            parts = t["stages"][s]
            codes |= unpack(self._blob(s, *parts["codes"]), BITS[kind][i]) << SHIFT[kind][i]
            scales.append(as_tensor(self._blob(s, *parts["scales"]), (rows, cols // self.group)))
        return QTensor(torch.from_numpy(codes).reshape(rows, cols), torch.stack(scales), self.group,
                       kind == "embed")

    def plain(self, name):
        """A norm or bias, stored in stage 0 as the original bf16."""
        t = self.tensors[name]
        return as_tensor(self._blob(0, *t["stages"][0]["data"]), t["shape"])

    def full(self, name):
        """The 16-bit weight, read from the source safetensors file."""
        t = self.tensors[name]
        src = self.header["sources"][t["source"]["file"]]
        if self.model_dir is None:
            raise ValueError("the 16-bit weights need the model directory")
        path = self.model_dir / src["name"]
        if src["name"] not in self._sources:
            if path.stat().st_size != src["size"] or file_sha256(path) != src["sha256"]:
                raise ValueError(f"{path} is not the file this .rrq was made from")
            self._sources.add(src["name"])
        return as_tensor(read(path, t["source"]["offset"], t["source"]["length"]), t["shape"])


def size_report(rrq):
    """Where the bytes of a .rrq file go, taken from the file itself."""
    stages = []
    for s, stage in enumerate(rrq.stages):
        row = dict.fromkeys(("linear_codes", "linear_scales", "embed_head_codes", "embed_head_scales",
                             "norms_biases"), 0)
        for t in rrq.header["tensors"]:
            for part, (_, n) in (t["stages"][s] or {}).items():
                row["norms_biases" if part == "data" else
                    f"{'linear' if t['kind'] == 'linear' else 'embed_head'}_{part}"] += n
        row["padding"] = stage["length"] - sum(row.values())
        stages.append({**row, "total": stage["length"]})
    params = sum(math.prod(t["shape"]) for t in rrq.header["tensors"])
    cumulative, at = {}, rrq.header_len
    for bits, stage in zip((2, 4, 8), stages):
        at += stage["total"]
        cumulative[bits] = at
    assert at == rrq.path.stat().st_size
    return {"model": rrq.header["model"], "quantiser": rrq.header["quantiser"], "parameters": params,
            "header_bytes": rrq.header_len, "stages": stages, "file_bytes": at,
            "cumulative_bytes": cumulative,
            "effective_bits_per_parameter": {b: n * 8 / params for b, n in cumulative.items()},
            "original_16bit_tensor_bytes": sum(t["source"]["length"] for t in rrq.header["tensors"]),
            "original_16bit_file_bytes": sum(f["size"] for f in rrq.header["sources"])}
