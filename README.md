# dumbInfer

A progressive-precision LLM inference engine for NVIDIA GPUs on native Windows. The aim is a shorter cold-start time to
first token: load a 2-bit version of every layer, start generating, and stream in the rest (2 -> 4 -> 8 -> 16-bit) in the
background. Emitted tokens are never changed.

## Status

| Phase | State |
|---|---|
| 0. Quality test | done, target met: [report](results/phase0/REPORT.md) |
| 1. File format and converter | done: [format](docs/FORMAT.md) |
| 2. Static engine (Rust + CUDA) | done |
| 3. Progressive loading | done: [log format](docs/LOG.md) |
| 4. Benchmarks | speed done; accuracy done for the 3B only; no llama.cpp comparison: [report](results/phase4/REPORT.md) |

## Results

3B on an RTX 5070 with files not cached, read from an NVMe SSD (5.9 to 7.0 GB/s). Medians of 5 runs, from process start. Accuracy
is on 500 GSM8K questions.

| How it loads | First token | 256 tokens | Peak VRAM | Accuracy |
|---|---|---|---|---|
| 2-bit start, up to 16-bit | 0.36 s | 3.48 s | 6.49 GiB | 85.0% |
| 4-bit start, up to 16-bit | 0.52 s | 3.59 s | 6.49 GiB | 86.2% |
| 4-bit only | 0.52 s | 2.14 s | 2.25 GiB | not measured (82.0% in Phase 0) |
| 8-bit only | 0.74 s | 2.89 s | 3.81 GiB | not measured (86.4% in Phase 0) |
| 16-bit only | 1.23 s | 4.30 s | 6.33 GiB | 88.0% |

- The 2-bit start gives the earliest first token, but **on a fast SSD, 4-bit only and 8-bit only finish the 3B's answer sooner**.
- It costs 3.0 points against 16-bit (95% interval 0.4 to 5.6). Keeping the KV cache instead of rebuilding it costs 24.8.
- At 0.5 GB/s the first token takes 2.1 s against 12.7 s for 16-bit, but all 256 tokens are written at 2-bit. **Accuracy there is
  not measured.**
- Also not measured: accuracy of the 1.5B and 7B on this engine, llama.cpp, and the 14B.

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

- **Learned 2-bit base.** Plain 2-bit rounding prints junk on the 3B. Block-wise learned rounding makes the first
  tokens readable.
- **Rebuild the KV cache when leaving 2-bit.** Reusing it costs 8 to 36 points of GSM8K accuracy in
  Phase 0, and 22 on the engine with the 3B.

## Converted files

```powershell
.venv\Scripts\python.exe python\convert.py --model Qwen2.5-3B-Instruct
```

Bytes to read to reach each stage, everything included (`results/phase1/`):

| Model | 2-bit | 4-bit | 8-bit | 16-bit original |
|---|---|---|---|---|
| 1.5B | 0.49 GB | 0.86 GB | 1.68 GB | 3.09 GB |
| 3B | 0.95 GB | 1.73 GB | 3.37 GB | 6.17 GB |
| 7B | 2.42 GB | 4.25 GB | 8.30 GB | 15.23 GB |

## Engine

```powershell
cargo build --release
```

```powershell
target\release\dumbinfer.exe run --model Qwen2.5-3B-Instruct --bits 4 --prompt "Why is the sky blue?"
```

Logits are checked against a float32 PyTorch reference (`python/phase2/reference.py`) through prefill and token-by-token
decoding. The limit is 1e-3 absolute; the worst case over 1.5B, 3B and 7B at every precision that fits is 3.9e-4. The
0.5B debug model at plain 2-bit amplifies rounding and has a limit of 1e-2. Activations and the KV cache are float32.

Start at 2-bit and upgrade to 16-bit while generating:

```powershell
target\release\dumbinfer.exe run --model Qwen2.5-3B-Instruct --start 2 --final 16 --prompt "Why is the sky blue?"
```

`--kv keep` reuses the KV cache at a switch, and `--throttle 0.5` limits disk reads to 0.5 GB/s. 16-bit weights replace the
staged ones layer by layer, with at most four layers held twice. The peak is worked out before loading starts.

## Benchmarks

Both run on the built engine (`CARGO_TARGET_DIR` is honoured), resume where they stopped, and want an otherwise idle PC.
Set `$env:PYTHONPATH = "python"` first.

```powershell
.venv\Scripts\python.exe python\phase4\bench.py --list       # what would run and what is left out
.venv\Scripts\python.exe python\phase4\bench.py              # speed: 5 interleaved rounds into results\phase4\bench
.venv\Scripts\python.exe python\phase4\bench_report.py
.venv\Scripts\python.exe python\phase4\gsm8k_eval.py run     # accuracy and tokens per stage, results\phase4\eval
```

- A speed run is one new process. "Cold" and "warm" refer to the weight files only. A cold run drops them from the file
  cache first by opening them unbuffered, and the engine reads them unbuffered. It is marked not cold if it read more
  than 15% faster than the fastest unbuffered read measured with `readspeed`.
- llama.cpp is compared when `--llama-dir` and `--gguf-dir` are given. This part has not been run: llama.cpp was not downloaded.
  `python -I python\phase4\purge_standby.py --watch`, started by you in an administrator terminal, together with
  `bench.py --purge-helper`, also empties the standby list before each cold run. Its purge has not been run.
- `dumbinfer eval` takes prompts as token ids and runs each through progressive loading from the start again; see
  `dumbinfer` without arguments.

## Phase 0 result

On the 3B with all 1,319 GSM8K questions, 10 tokens at 2-bit and the rest at 16-bit score 86.43%, against 86.81% for 16-bit
alone: a loss of 0.38 points (95% interval -1.74 to +0.99). By 50 tokens at 2-bit the loss is about 10 points, so the
next stage has to arrive quickly.
