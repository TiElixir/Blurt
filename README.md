# dumbInfer

A progressive-precision LLM inference engine for NVIDIA GPUs on native Windows. The aim is a shorter cold-start time to
first token: load a 2-bit version of every layer, start generating, and stream in the rest (2 -> 4 -> 8 -> 16-bit) in the
background. Emitted tokens are never changed.

## Status

| Phase | State |
|---|---|
| 0. Quality test | in progress |
| 1. File format and converter | not started |
| 2. Static engine (Rust + CUDA) | not started |
| 3. Progressive loading | not started |
| 4. Benchmarks | not started |

No speed results exist yet. Phase 0 measures answer quality only, and its run times are not benchmarks.

## Setup

Tested with Windows 11, RTX 5070 (12 GB), driver 596.36, Python 3.13, PyTorch 2.16.0+cu132, CUDA toolkit 13.2.86,
MSVC 14.44 (Build Tools 2022) and Rust 1.101. Install the pinned Python packages into `.venv`:

```powershell
uv venv --python 3.13 .venv; uv pip install --python .venv\Scripts\python.exe -r requirements.lock.txt --index-strategy unsafe-best-match
```

`CUDA_PATH` must point at the CUDA toolkit. The small dequantisation kernel is built with nvcc on first use.
GSM8K goes in `data/gsm8k_test.jsonl` and `data/gsm8k_train.jsonl`, from the openai/grade-school-math repository.

```powershell
.venv\Scripts\python.exe -m pytest
```

## Design decisions

- **Weight format.** 2-bit base + 2-bit residual + 4-bit residual, groups of 64 weights, one bf16 scale per group and
  stage. Codes map to symmetric levels with no zero (for 2 bits: -1.5, -0.5, 0.5, 1.5 times the scale).
- **Base scales look ahead.** A scale chosen only for 2-bit error clips large weights beyond repair by a 2-bit
  residual. The base scale therefore also counts the error of the 4-bit prefix.
- **Embeddings and `lm_head`** start at 4-bit. Norms and biases stay at 16-bit at every stage.
- **Memory checks.** Windows reports pinned host buffers as shared GPU memory, so spill is measured as growth above
  the pinned amount. PyTorch is capped below free VRAM, so a run fails instead of spilling.

Phase 0 details are in `results/phase0/`.
