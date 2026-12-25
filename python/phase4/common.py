"""What the Phase 4 scripts share."""
import json
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS_PATH = "D:/Research Paper/models"
MODELS = ["Qwen2.5-3B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct"]


def final_bits(model):
    """The final stage: the 16-bit 7B does not fit in 12 GB of VRAM."""
    return 8 if "-7B-" in model else 16


def binary(name):
    """A built program: in $CARGO_TARGET_DIR/release, or else target/release."""
    target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")
    path = target / "release" / f"{name}.exe"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `cargo build --release`, or set CARGO_TARGET_DIR")
    return path


def rrq_path(model):
    return ROOT / "data/rrq" / f"{model}.rrq"


def write_json(path, value):
    """All of the file or none of it, so that a killed run is not taken for a finished one."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)
