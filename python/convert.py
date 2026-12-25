"""Converts a model to a staged .rrq file (docs/FORMAT.md), or checks one with --verify."""
import argparse
import ctypes
import json
import pathlib
import time
from ctypes import wintypes
import torch
from safetensors import safe_open
from progq.quant import QTensor, dequantize, quantize
from progq.rrqfile import RRQ, SafeTensors, size_report, write
from progq.sim import is_embed

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHUNK = 1 << 24         # weights compared at once by verify


def code_source(model_dir, quant, group=64):
    """Returns (codes(name) -> QTensor, quantiser name). Phase 0 codes come from data/quant; a
    model without them (the 0.5B, for debugging) is quantised here with the plain quantiser."""
    path = ROOT / f"data/quant/{model_dir.name}-{quant}.safetensors"
    if path.exists():
        st = SafeTensors(path)
        if st.metadata["group"] != str(group):
            raise ValueError(f"{path} was made with another group size")
        return lambda name: QTensor(st[name + ".codes"], st[name + ".scales"], group, is_embed(name)), quant
    if quant != "plain":
        print(f"no {path.name}: using the plain quantiser")
        return code_source(model_dir, "plain", group)
    weights = SafeTensors(*sorted(model_dir.glob("*.safetensors")))
    return lambda name: quantize(weights[name], group, embed=is_embed(name)), quant


def same_bits(a, b):
    kind = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(kind), b.view(kind))


def verify(path, model_dir, codes):
    """Checks a .rrq file against the codes and the model it was made from. Raises on the first
    difference, otherwise returns what was compared."""
    r = RRQ(path, model_dir)
    for s in range(len(r.stages)):
        r.verify_stage(s)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def rows(q, a, b):
        return QTensor(q.codes[a:b].to(dev), q.scales[:, a:b].to(dev), q.group, q.embed)

    quantised = [n for n, t in r.tensors.items() if t["kind"] != "plain"]
    for name in quantised:
        want = codes(name)
        step = max(1, CHUNK // want.codes.shape[1])
        for bits in (2, 4, 8):
            got = r.qtensor(name, bits)
            if got.codes.shape != want.codes.shape:
                raise ValueError(f"{name}: shape differs")
            for a in range(0, want.codes.shape[0], step):
                if not same_bits(dequantize(rows(got, a, a + step), bits), dequantize(rows(want, a, a + step), bits)):
                    raise ValueError(f"{name}: reconstruction differs at {bits}-bit")
    want = got = None          # the lm_head codes are large
    # The originals come from the safetensors library, a second reader independent of ours.
    seen, plain = set(), 0
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(f, "pt", backend="pread") as st:
            for name in st.keys():
                original = st.get_tensor(name)
                if not same_bits(r.full(name), original):
                    raise ValueError(f"{name}: 16-bit bytes differ")
                if r.tensors[name]["kind"] == "plain":
                    if not same_bits(r.plain(name), original):
                        raise ValueError(f"{name}: stored norm or bias differs")
                    plain += 1
                seen.add(name)
    if seen != set(r.tensors):
        raise ValueError("the file and the model do not hold the same tensors")
    return {"tensors": len(seen), "quantised": len(quantised), "norms_biases": plain}


def peak_commit():
    """Peak private memory this process had committed, in bytes."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "peak_ws", "ws", "a", "b", "c", "d", "pagefile", "peak_pagefile", "private")]
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    c = Counters(cb=ctypes.sizeof(Counters))
    k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.peak_pagefile


def show(report):
    parts = list(report["stages"][0])
    print(f"{report['model']}  {report['quantiser']}  {report['parameters']:,} parameters")
    print(f"{'bytes':<20}" + "".join(f"{'stage ' + str(s):>16}" for s in range(3)))
    for part in parts:
        print(f"{part:<20}" + "".join(f"{stage[part]:>16,}" for stage in report["stages"]))
    print(f"header {report['header_bytes']:,}, file {report['file_bytes']:,}")
    for bits, n in report["cumulative_bytes"].items():
        print(f"up to {bits}-bit: {n:>15,} bytes  {n / 2**30:6.3f} GiB  "
              f"{report['effective_bits_per_parameter'][bits]:.3f} bits per parameter")
    n = report["original_16bit_tensor_bytes"]
    print(f"16-bit:      {n:>15,} bytes  {n / 2**30:6.3f} GiB  "
          f"(source files {report['original_16bit_file_bytes']:,})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--models-path", default="D:/Research Paper/models")
    ap.add_argument("--quant", choices=["learned", "plain"], default="learned")
    ap.add_argument("--out", help="default: data/rrq/<model>.rrq")
    ap.add_argument("--verify", action="store_true", help="check the file instead of writing it")
    a = ap.parse_args()
    model_dir = pathlib.Path(a.models_path) / a.model
    out = pathlib.Path(a.out or ROOT / f"data/rrq/{a.model}.rrq")
    start = time.time()
    if a.verify:
        header = RRQ(out).header                # the file says which codes it was made from
        codes, quantiser = code_source(model_dir, header["quantiser"], header["group_size"])
        if quantiser != header["quantiser"]:
            raise SystemExit(f"the {header['quantiser']} codes this file was made from are missing")
        n = verify(out, model_dir, codes)
        print(f"VERIFIED {out}: {n['tensors']} tensors, {n['quantised']} quantised equal at 2/4/8-bit, "
              f"{n['norms_biases']} norms and biases and all 16-bit bytes equal")
    else:
        codes, quantiser = code_source(model_dir, a.quant)
        write(out, model_dir, codes, quantiser)
        report = size_report(RRQ(out))
        show(report)
        dst = ROOT / f"results/phase1/{a.model}-sizes.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(report, indent=2) + "\n")
    print(f"took {time.time() - start:.1f} s, peak commit {peak_commit() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
