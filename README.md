# Blurt

**An LLM engine that starts talking before it has finished loading.** Like anyone who blurts things out, it is quick and sometimes
wrong.

Blurt loads a 2-bit version of every layer, starts writing, and streams in the rest (2 -> 4 -> 8 -> 16-bit) in the background, so
the model gets better in the middle of its own answer. What it has already said is never changed. Written in Rust and CUDA for
NVIDIA GPUs on native Windows, not built on another inference engine.

![Blurt and plain 16-bit answering the same prompt side by side](docs/demo.gif)

The same prompt, side by side at 1/3 speed. Blurt writes its first word after 0.36 s and reaches 16-bit at 2.35 s; plain 16-bit
writes its first word after 1.23 s. Colours show the precision that wrote each word. Peak GPU memory is about the same: 6.49 GiB
against 6.33 GiB.

**It is an experiment, and it has a price.** On this fast SSD the 2-bit start got 85.0% of 500 maths questions right, against 88.0%
for 16-bit. With disk reads limited to 0.5 GB/s the upgrades come too late: the text still reads well, but it got 33 of 100 right,
against 87.

> **Windows and RTX 50-series only for now.** Blurt does not build on Linux or in WSL: the disk reads, GPU memory checks, timing and
> build script use Windows. The CUDA kernels are compiled only for the RTX 50 series (`compute_120`). It has been tested on one
> RTX 5070.

## Results

Qwen2.5-3B-Instruct on an RTX 5070, files not cached, NVMe SSD. Medians of 5 runs from process start. llama.cpp b13709 with the
fastest loading settings found.

| How it loads | First token | 256 tokens | GSM8K |
|---|---|---|---|
| **2-bit start, up to 16-bit** | **0.36 s** | 3.54 s | 85.0% of 500 |
| 4-bit only | 0.52 s | 2.15 s | 75 of 100 |
| 8-bit only | 0.84 s | 3.00 s | 84 of 100 |
| 16-bit only | 1.24 s | 4.32 s | 88.0% of 500 (87 of the same 100) |
| llama.cpp Q4_K_M | 0.83 s | **1.89 s** | not measured |
| llama.cpp Q8_0 | 1.07 s | 2.66 s | not measured |
| llama.cpp F16 | 1.59 s | 4.32 s | not measured |

- **First token:** earliest here with the 2-bit start. **Whole answer:** llama.cpp at 4-bit and 8-bit is faster, and so is loading
  4-bit or 8-bit directly in this engine.
- On this SSD the 2-bit start costs 3.0 points against 16-bit (95% interval 0.4 to 5.6).
- **The KV cache must be rebuilt at each switch.** Keeping the 2-bit cache drops accuracy to 63.2%.
- On a slow disk the upgrades come too late for a short answer. Start at 4-bit there.

Everything, including what was not measured: [Phase 4 report](results/phase4/REPORT.md).

## Status

| Phase | State |
|---|---|
| 0. Quality test | done, target met: [report](results/phase0/REPORT.md) |
| 1. File format and converter | done: [format](docs/FORMAT.md) |
| 2. Static engine (Rust + CUDA) | done |
| 3. Progressive loading | done: [log format](docs/LOG.md) |
| 4. Benchmarks | speed done; accuracy and llama.cpp on the 3B only: [report](results/phase4/REPORT.md) |

## Setup

Tested with Windows 11, RTX 5070 (12 GB), driver 596.36, Python 3.13, PyTorch 2.16.0+cu132, CUDA toolkit 13.2.86,
MSVC 14.44 (Build Tools 2022) and Rust 1.101. Install the pinned Python packages into `.venv`:

```powershell
uv venv --python 3.13 .venv; uv pip install --python .venv\Scripts\python.exe -r requirements.lock.txt --index-strategy unsafe-best-match
```

`CUDA_PATH` must point at the CUDA toolkit. The small dequantisation kernel is built with nvcc on first use.
The models are not included. Commands look in `D:/Research Paper/models` unless given `--models-path`.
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
target\release\blurt.exe run --model Qwen2.5-3B-Instruct --bits 4 --prompt "Why is the sky blue?"
```

Logits are checked against a float32 PyTorch reference (`python/phase2/reference.py`) through prefill and token-by-token
decoding. The limit is 1e-3 absolute; the worst case over 1.5B, 3B and 7B at every precision that fits is 3.9e-4. The
0.5B debug model at plain 2-bit amplifies rounding and has a limit of 1e-2. Activations and the KV cache are float32.

Start at 2-bit and upgrade to 16-bit while generating:

```powershell
target\release\blurt.exe run --model Qwen2.5-3B-Instruct --start 2 --final 16 --prompt "Why is the sky blue?"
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
- llama.cpp is compared when `--llama-dir` and `--gguf-dir` are given (tested with b13709). `--llama-args` passes it more options.
  `python -I python\phase4\purge_standby.py --watch`, started by you in an administrator terminal, together with
  `bench.py --purge-helper`, also empties the standby list before each cold run. Its purge has not been run.
- Raw results recorded before the rename call the engine `dumbinfer`.
- `blurt eval` takes prompts as token ids and runs each through progressive loading from the start again; see
  `blurt` without arguments.

## Phase 0 result

On the 3B with all 1,319 GSM8K questions, 10 tokens at 2-bit and the rest at 16-bit score 86.43%, against 86.81% for 16-bit
alone: a loss of 0.38 points (95% interval -1.74 to +0.99). By 50 tokens at 2-bit the loss is about 10 points, so the
next stage has to arrive quickly.

## Credits

The staged format follows the idea of Recurrent Residual Quantization ([arXiv 2608.04048](https://arxiv.org/abs/2608.04048)), and the
learned 2-bit rounding that of SignRound. The models are Qwen2.5 by Alibaba Cloud, under their own licences.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the models.
