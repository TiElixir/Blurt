# Phase 4: is a 2-bit start worth it?

Measured 25 December 2026 on an RTX 5070 (12 GB), driver 596.36, Windows 11, weights on a Samsung SSD 990 EVO Plus 2TB
(NVMe). Accuracy was tested on the 3B only, and some of it on 100 questions instead of 500. llama.cpp was compared on the 3B
with cold files only. See [Not measured](#not-measured).

## Answer

**A 2-bit start gives the earliest first token in nearly every test, but on a fast SSD the gain is small and loading 4-bit
or 8-bit directly finishes the answer sooner.** On a slow disk the gain is seconds, but most or all of a 256-token answer is
then written at 2-bit, and the 3B got only 33 of 100 maths questions right that way, against 87 at 16-bit.

3B, files not cached, medians of 5 runs. Accuracy is on 500 GSM8K questions.

| How it loads | First token | 256 tokens | Peak VRAM | Accuracy |
|---|---|---|---|---|
| 2-bit start, up to 16-bit | **0.36 s** | 3.48 s | 6.49 GiB | 85.0% |
| 4-bit start, up to 16-bit | 0.52 s | 3.59 s | 6.49 GiB | 86.2% |
| 4-bit only | 0.52 s | **2.14 s** | **2.25 GiB** | 75 of 100 (16-bit: 87 of the same 100) |
| 8-bit only | 0.74 s | 2.89 s | 3.81 GiB | 84 of 100 (16-bit: 87 of the same 100) |
| 16-bit only | 1.23 s | 4.30 s | 6.33 GiB | 88.0% (86.8% in Phase 0) |

Phase 0 ran in PyTorch with 16-bit activations, this engine uses 32-bit ones. Compare its scores with its own 16-bit score.

## Against llama.cpp

3B, cold, 5 runs, seconds from process start, median [min-max]. Release b13709 (CUDA), files converted from the same local
weights. "Fastest" is `--load-mode dio --fit off`, the best of six loading settings tried on Q8_0; those runs were interleaved
with this engine's. The default runs followed them.

| Engine | First token | 256 tokens |
|---|---|---|
| **this engine, 2-bit start** | **0.36 [0.36-0.44]** | 3.54 [3.53-3.58] |
| this engine, 4-bit only | 0.52 [0.51-0.52] | 2.15 [2.15-2.16] |
| this engine, 8-bit only | 0.84 [0.81-0.86] | 3.00 [2.96-3.03] |
| this engine, 16-bit only | 1.24 [1.21-1.25] | 4.32 [4.30-4.33] |
| llama.cpp Q4_K_M, fastest | 0.83 [0.82-0.84] | **1.89 [1.87-1.90]** |
| llama.cpp Q8_0, fastest | 1.07 [1.06-1.07] | 2.66 [2.64-2.66] |
| llama.cpp F16, fastest | 1.59 [1.58-1.63] | 4.32 [4.31-4.36] |
| llama.cpp Q4_K_M, defaults | 1.22 [1.20-1.22] | 2.27 [2.25-2.27] |
| llama.cpp Q8_0, defaults | 1.83 [1.81-1.87] | 3.42 [3.40-3.46] |
| llama.cpp F16, defaults | 3.10 [3.04-3.53] | 5.82 [5.77-6.28] |

- **This engine answers first; llama.cpp finishes first.** Its token speed is higher: 4.0 ms against 6.4 ms at 4-bit, and 6.1 ms
  against 8.5 ms at 8-bit.
- First token means the first output byte seen by the launching script. 256 tokens is llama.cpp's last output byte and this
  engine's own log.
- "Fastest" reads bypass the file cache. For the default runs the files were dropped from the cache first; they loaded at about
  2 GB/s, which does not by itself prove they were cold.
- The answers of the llama.cpp files were not scored, and its 4-bit and 8-bit formats differ from this engine's.
- Full tables: [fastest](llama/fastest-tables.md), [defaults](llama/default-tables.md). Their "llama.cpp load" column is llama.cpp's
  own timer, which leaves out loading the model.

## Where the 2-bit start wins

- **Against 16-bit only (3B, cold):** first token 0.86 s sooner and 256 tokens 0.81 s sooner.
- **7B, cold:** first token at 0.70 s, against 1.07 s for 4-bit only and 1.64 s for 8-bit only. It also finishes 256 tokens
  before 8-bit only (5.22 s against 5.90 s).
- **Slow disks:** at 0.125 GB/s the 3B starts after 7.8 s, against 14.1 s (4-bit), 27.2 s (8-bit) and 49.6 s (16-bit).

## Where it loses

- **4-bit only finishes 256 tokens first** in every cold and warm test, on all three models. On the 3B it takes 2.14 s
  against 3.48 s, with a third of the VRAM.
- **8-bit only also finishes sooner on the 3B and 1.5B**, cold and warm. On the 3B its first token comes 0.38 s later
  but the answer is done 0.60 s earlier, and in Phase 0 it was within 0.4 points of 16-bit.
- **Final precision comes later than when it is loaded directly.** The progressive path reads every stage and then the original
  weights. The 3B is at 16-bit after 2.48 s against 1.15 s cold, and after 76.4 s against 49.5 s at 0.125 GB/s. For the
  7B, whose stages add up to its final 8-bit, the two are nearly equal on slow disks.
- **Slow disks: the upgrade comes too late for a 256-token answer.** At both throttled speeds the 3B and 7B wrote all 256
  tokens at the start precision. The 1.5B left 2-bit after 194 tokens at 0.5 GB/s and not at all at 0.125 GB/s. The text
  still reads well, but the reasoning is broken: 33 of 100 maths questions right on the 3B at 0.5 GB/s, against 87 at 16-bit.
- **A 4-bit start gains nothing measurable in first-token time over 4-bit only.** What it adds is the upgrade.
- **The 1.5B hardly benefits.** Cold, it starts at 0.28 s against 0.32 s for 4-bit only and writes about one token at 2-bit.
  With cached files 4-bit only is first (0.29 s against 0.33 s).

## Accuracy on the engine

3B, first 500 GSM8K test questions, greedy, up to 768 new tokens, unbuffered reads at full disk speed. Intervals are paired
bootstraps.

| Config | Accuracy | Difference from 16-bit (points, 95% interval) | Fixed / broken | Unfinished |
|---|---|---|---|---|
| 16-bit only | 88.00% | reference | - | 2 |
| 10 tokens at 2-bit, then 16-bit | 88.60% | +0.60 [-1.00, +2.20] | 11 / 8 | 4 |
| 2-bit, 4-bit after 10 tokens, 8-bit after 20, 16-bit after 30 | 86.60% | -1.40 [-3.40, +0.60] | 9 / 16 | 2 |
| 4-bit start, upgrades as they arrive | 86.20% | -1.80 [-4.40, +0.80] | 18 / 27 | 1 |
| **2-bit start, upgrades as they arrive** | **85.00%** | **-3.00 [-5.60, -0.40]** | 14 / 29 | 2 |
| the same, keeping the KV cache | 63.20% | -24.80 [-29.00, -20.60] | 9 / 133 | 13 |

The cache is rebuilt at each switch unless stated.

A shorter test on the first 100 of the same questions, compared with 16-bit on those 100 (87 right):

| Config | Right | Difference from 16-bit (points, 95% interval) | Fixed / broken |
|---|---|---|---|
| 8-bit only | 84 | -3.0 [-8.0, +2.0] | 2 / 5 |
| 4-bit only | 75 | -12.0 [-19.0, -5.0] | 2 / 14 |
| 2-bit start, full disk speed (from the table above) | 84 | -3.0 [-9.0, +3.0] | - |
| **2-bit start, reads limited to 0.5 GB/s** | **33** | **-54.0 [-64.0, -44.0]** | 1 / 55 |

At 0.5 GB/s an answer had on average 241 tokens at 2-bit and 51 at 4-bit. These 100 questions are a small sample: 4-bit only
lost 4.8 points on 500 questions in Phase 0.

- **The Phase 0 result holds:** 10 tokens at 2-bit show no measurable loss.
- **The natural 2-bit start costs about 3 points.** It wrote 21 to 47 tokens at 2-bit (median 26), longer than the 10
  tokens in the Phase 0 target, which was a loss of at most 2 points.
- **Keeping the cache is not usable from a 2-bit start:** 21.8 points worse than rebuilding [-26.0, -17.6].
- **2-bit or 4-bit start:** the 4-bit start scored 1.2 points higher, but the interval [-1.6, +4.2] does not separate them.

Mean tokens per answer by the stage that computed them ("mixed" is part 8-bit, part 16-bit):

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| 2-bit start, rebuild | 26.1 | 29.1 | 1.0 | 124.9 | 126.2 |
| 2-bit start, keep | 25.1 | 43.2 | 12.2 | 120.9 | 83.7 |
| 4-bit start, rebuild | 0.0 | 45.3 | 1.0 | 126.7 | 139.7 |

When upgrades arrive depends on disk speed and on what else the PC is doing, so these scores belong to this machine.

## Pause at a switch

Median [range], cold runs with the cache rebuilt. With the cache kept, medians were about 2 ms or less in cold runs.

| Model | 2 to 4-bit | 4 to 8-bit | 8 to 16-bit |
|---|---|---|---|
| 3B | 108 ms [84-118] | 126 ms [125-127] | 150 ms [150-155] |
| 1.5B | 45 ms [41-49], 4 of 5 runs | 72 ms [71-72] | 58 ms [57-80] |
| 7B | 289 ms [287-311] | 325 ms [324-338] | final stage is 8-bit |

In the fifth 1.5B run 4-bit was ready before the first token. Moving a single layer to 16-bit paused generation by at most
6.2 ms. The rebuild grows with the length of the text: a development run at about 4,600 tokens paused for 3.0 s.

## Recommendation

- **Fast SSD:** use 8-bit only on the 1.5B and 3B, unless the first few tenths of a second matter more than the finish. The
  2-bit start is useful when the first token matters most, and more so on the 7B.
- **Slow disk:** prefer a 4-bit start with upgrades. The 2-bit start gives fluent but often wrong answers there.
- **Always rebuild the cache** after a 2-bit start.

## Not measured

| Item | Why |
|---|---|
| llama.cpp on the 1.5B and 7B, with warm files, and its accuracy | left out to save time |
| llama.cpp on a throttled disk | it has no read throttle, so a fair test was not possible |
| Accuracy on the 1.5B and 7B on this engine | stopped to free the GPU. 246 of 500 questions of the 1.5B 16-bit reference are saved |
| Accuracy of the 4-bit start at 0.5 GB/s, and of any config at 0.125 GB/s | left out to save time |
| 7B at 16-bit | 15.2 GB does not fit in 12 GB of VRAM |
| 14B | optional, not started |

The accuracy runs continue where they stopped:

```powershell
$env:PYTHONPATH = "python"; .venv\Scripts\python.exe python\phase4\gsm8k_eval.py run
```

## Method and limits

- **Runs** (this engine; the llama.cpp comparison adds 50): 68 combinations of model, config and disk condition, 5 interleaved rounds, 340 runs. Every run is a new process with
  one 107-token prompt, 256 tokens and a 4,096-token context. All 340 were valid.
- **Spill:** shared GPU memory grew by at most 1.5 MB beyond the pinned buffers in any run.
- **Cold** means the weight files were dropped from the Windows file cache, then read with `FILE_FLAG_NO_BUFFERING`. The program,
  its DLLs and the tokenizer stayed cached, and the PC was not restarted. The standby list was not cleared.
- **Check that runs were cold:** sequential unbuffered reads measured 5.9 to 7.0 GB/s, cached reads 12.8 GB/s. No cold run read
  faster than the 8.33 GB/s limit.
- **Throttled** runs are unbuffered reads limited by the engine itself, not a real slow disk.
- **Times** start at process creation. Leaving out process startup removes 6 to 25 ms (median 7).
- One PC, one prompt length and one task. Five runs give a range, not a confidence interval.

## All speed results

Seconds from process start, median [min-max] of 5 runs. `prog-2` and `prog-4` start at 2-bit and 4-bit. "Final precision" is
each config's own. IQR, times without process startup, read speeds and all stalls are in [bench-tables.md](bench-tables.md).

### 3B

| Disk | Config | First token | 256 tokens | Final precision | Peak VRAM (GiB) | Tokens at 2 / 4 / 8 / mixed / 16-bit |
|---|---|---|---|---|---|---|
| cold | prog-2-rebuild | 0.36 [0.33-0.37] | 3.48 [3.41-3.54] | 2.48 [2.44-2.79] | 6.49 | 25 / 25 / 1 / 124 / 85 |
| cold | prog-2-keep | 0.37 [0.36-0.43] | 3.04 [2.95-3.05] | 2.35 [2.33-2.51] | 6.49 | 22 / 38 / 12 / 127 / 56 |
| cold | prog-4-rebuild | 0.52 [0.48-0.93] | 3.59 [3.59-4.03] | 2.52 [2.47-2.90] | 6.49 | 0 / 41 / 1 / 125 / 91 |
| cold | direct-4 | 0.52 [0.49-0.58] | 2.14 [2.12-2.21] | 0.42 [0.40-0.49] | 2.25 | 0 / 256 / 0 / 0 / 0 |
| cold | direct-8 | 0.74 [0.74-0.85] | 2.89 [2.88-2.99] | 0.63 [0.63-0.74] | 3.81 | 0 / 0 / 256 / 0 / 0 |
| cold | direct-16 | 1.23 [1.22-1.38] | 4.30 [4.28-4.45] | 1.15 [1.13-1.30] | 6.33 | 0 / 0 / 0 / 0 / 256 |
| warm | prog-2-rebuild | 0.38 [0.37-0.38] | 3.62 [3.60-3.63] | 2.68 [2.63-2.79] | 6.49 | 9 / 24 / 1 / 146 / 76 |
| warm | prog-2-keep | 0.39 [0.38-0.39] | 3.08 [3.05-3.12] | 2.73 [2.71-2.81] | 6.49 | 6 / 49 / 17 / 155 / 26 |
| warm | prog-4-rebuild | 0.44 [0.43-0.45] | 3.55 [3.48-3.57] | 2.71 [2.63-2.79] | 6.49 | 0 / 46 / 1 / 142 / 70 |
| warm | direct-4 | 0.39 [0.39-0.40] | 2.01 [2.01-2.03] | 0.30 [0.29-0.31] | 2.25 | 0 / 256 / 0 / 0 / 0 |
| warm | direct-8 | 0.57 [0.56-0.58] | 2.72 [2.71-2.73] | 0.46 [0.45-0.47] | 3.81 | 0 / 0 / 256 / 0 / 0 |
| warm | direct-16 | 0.98 [0.96-0.99] | 4.05 [4.03-4.05] | 0.89 [0.88-0.90] | 6.33 | 0 / 0 / 0 / 0 / 256 |
| 0.5 GB/s | prog-2-rebuild | 2.11 [2.08-2.11] | 3.53 [3.52-3.54] | 19.21 [19.18-19.23] | 6.43 | 256 / 0 / 0 / 0 / 0 |
| 0.5 GB/s | prog-2-keep | 2.10 [2.09-2.11] | 3.52 [3.51-3.54] | 19.19 [19.19-19.31] | 6.41 | 256 / 0 / 0 / 0 / 0 |
| 0.5 GB/s | prog-4-rebuild | 3.69 [3.66-3.71] | 5.33 [5.30-5.34] | 19.21 [19.20-19.24] | 6.41 | 0 / 256 / 0 / 0 / 0 |
| 0.5 GB/s | direct-4 | 3.64 [3.64-3.67] | 5.27 [5.27-5.30] | 3.55 [3.55-3.58] | 2.25 | 0 / 256 / 0 / 0 / 0 |
| 0.5 GB/s | direct-8 | 6.95 [6.93-6.97] | 9.09 [9.08-9.12] | 6.84 [6.83-6.86] | 3.81 | 0 / 0 / 256 / 0 / 0 |
| 0.5 GB/s | direct-16 | 12.72 [12.60-12.78] | 15.79 [15.67-15.84] | 12.49 [12.46-12.51] | 6.33 | 0 / 0 / 0 / 0 / 256 |
| 0.125 GB/s | prog-2-rebuild | 7.79 [7.77-7.80] | 9.20 [9.19-9.22] | 76.44 [76.43-76.45] | 6.41 | 256 / 0 / 0 / 0 / 0 |
| 0.125 GB/s | prog-2-keep | 7.80 [7.78-7.82] | 9.22 [9.20-9.24] | 76.45 [76.43-76.46] | 6.41 | 256 / 0 / 0 / 0 / 0 |
| 0.125 GB/s | prog-4-rebuild | 14.31 [14.21-14.34] | 15.94 [15.84-15.96] | 76.46 [76.42-76.53] | 6.41 | 0 / 256 / 0 / 0 / 0 |
| 0.125 GB/s | direct-4 | 14.09 [14.03-14.12] | 15.72 [15.66-15.75] | 13.91 [13.90-13.91] | 2.25 | 0 / 256 / 0 / 0 / 0 |
| 0.125 GB/s | direct-8 | 27.22 [27.18-27.30] | 29.36 [29.33-29.45] | 27.02 [27.01-27.04] | 3.81 | 0 / 0 / 256 / 0 / 0 |
| 0.125 GB/s | direct-16 | 49.64 [49.63-49.65] | 52.71 [52.69-52.72] | 49.49 [49.49-49.52] | 6.33 | 0 / 0 / 0 / 0 / 256 |

### 1.5B

| Disk | Config | First token | 256 tokens | Final precision | Peak VRAM (GiB) | Tokens at 2 / 4 / 8 / mixed / 16-bit |
|---|---|---|---|---|---|---|
| cold | prog-2-rebuild | 0.28 [0.27-0.30] | 2.09 [2.08-2.11] | 1.29 [1.28-1.39] | 3.46 | 1 / 27 / 5 / 101 / 121 |
| cold | prog-2-keep | 0.32 [0.29-0.39] | 1.95 [1.88-1.98] | 1.25 [1.23-1.41] | 3.46 | 1 / 35 / 18 / 102 / 102 |
| cold | prog-4-rebuild | 0.32 [0.31-0.34] | 2.10 [2.08-2.10] | 1.31 [1.28-1.33] | 3.46 | 0 / 33 / 5 / 100 / 117 |
| cold | direct-4 | 0.32 [0.30-0.36] | 1.37 [1.35-1.42] | 0.27 [0.25-0.31] | 1.34 | 0 / 256 / 0 / 0 / 0 |
| cold | direct-8 | 0.43 [0.42-0.48] | 1.74 [1.72-1.79] | 0.38 [0.36-0.43] | 2.12 | 0 / 0 / 256 / 0 / 0 |
| cold | direct-16 | 0.72 [0.71-0.79] | 2.39 [2.38-2.46] | 0.68 [0.67-0.74] | 3.36 | 0 / 0 / 0 / 0 / 256 |
| warm | prog-2-rebuild | 0.33 [0.32-0.33] | 2.15 [2.12-2.15] | 1.11 [1.06-1.19] | 3.42 | 0 / 6 / 1 / 93 / 156 |
| warm | prog-2-keep | 0.32 [0.30-0.32] | 2.02 [1.96-2.05] | 1.10 [1.01-1.19] | 3.42 | 0 / 11 / 15 / 91 / 137 |
| warm | prog-4-rebuild | 0.34 [0.34-0.35] | 2.17 [2.15-2.18] | 1.08 [1.04-1.13] | 3.42 | 0 / 5 / 1 / 87 / 164 |
| warm | direct-4 | 0.29 [0.29-0.30] | 1.35 [1.34-1.36] | 0.25 [0.25-0.26] | 1.34 | 0 / 256 / 0 / 0 / 0 |
| warm | direct-8 | 0.34 [0.33-0.35] | 1.65 [1.64-1.66] | 0.29 [0.28-0.30] | 2.12 | 0 / 0 / 256 / 0 / 0 |
| warm | direct-16 | 0.51 [0.49-0.52] | 2.18 [2.16-2.19] | 0.47 [0.45-0.47] | 3.36 | 0 / 0 / 0 / 0 / 256 |
| 0.5 GB/s | prog-2-rebuild | 1.14 [1.13-1.16] | 2.21 [2.20-2.23] | 9.65 [9.64-9.67] | 3.42 | 194 / 62 / 0 / 0 / 0 |
| 0.5 GB/s | prog-2-keep | 1.13 [1.12-1.17] | 2.10 [2.09-2.14] | 9.64 [9.63-9.67] | 3.41 | 194 / 62 / 0 / 0 / 0 |
| 0.5 GB/s | prog-4-rebuild | 1.88 [1.87-1.88] | 2.94 [2.94-2.95] | 9.64 [9.64-9.65] | 3.41 | 0 / 256 / 0 / 0 / 0 |
| 0.5 GB/s | direct-4 | 1.87 [1.86-1.87] | 2.92 [2.92-2.93] | 1.82 [1.81-1.82] | 1.34 | 0 / 256 / 0 / 0 / 0 |
| 0.5 GB/s | direct-8 | 3.51 [3.51-3.52] | 4.82 [4.81-4.83] | 3.46 [3.45-3.47] | 2.12 | 0 / 0 / 256 / 0 / 0 |
| 0.5 GB/s | direct-16 | 6.33 [6.32-6.35] | 8.00 [7.99-8.02] | 6.29 [6.27-6.31] | 3.36 | 0 / 0 / 0 / 0 / 256 |
| 0.125 GB/s | prog-2-rebuild | 4.11 [4.10-4.16] | 5.06 [5.03-5.11] | 38.28 [38.26-38.33] | 3.41 | 256 / 0 / 0 / 0 / 0 |
| 0.125 GB/s | prog-2-keep | 4.11 [4.10-4.13] | 5.04 [5.03-5.06] | 38.27 [38.26-38.29] | 3.41 | 256 / 0 / 0 / 0 / 0 |
| 0.125 GB/s | prog-4-rebuild | 7.06 [7.05-7.07] | 8.12 [8.10-8.13] | 38.28 [38.27-38.33] | 3.41 | 0 / 256 / 0 / 0 / 0 |
| 0.125 GB/s | direct-4 | 7.04 [7.04-7.12] | 8.10 [8.09-8.17] | 7.00 [6.99-7.07] | 1.34 | 0 / 256 / 0 / 0 / 0 |
| 0.125 GB/s | direct-8 | 13.68 [13.66-13.75] | 14.98 [14.96-15.05] | 13.56 [13.55-13.65] | 2.12 | 0 / 0 / 256 / 0 / 0 |
| 0.125 GB/s | direct-16 | 24.93 [24.91-24.98] | 26.60 [26.58-26.65] | 24.81 [24.80-24.81] | 3.36 | 0 / 0 / 0 / 0 / 256 |

### 7B

| Disk | Config | First token | 256 tokens | Final precision | Peak VRAM (GiB) | Tokens at 2 / 4 / 8 / mixed / 16-bit |
|---|---|---|---|---|---|---|
| cold | prog-2-rebuild | 0.70 [0.65-0.73] | 5.22 [4.93-5.23] | 2.18 [2.07-2.91] | 8.66 | 33 / 40 / 182 / 0 / 0 |
| cold | prog-2-keep | 0.75 [0.68-1.24] | 4.52 [4.45-5.02] | 1.96 [1.86-2.43] | 8.66 | 33 / 69 / 152 / 0 / 0 |
| cold | prog-4-rebuild | 1.03 [1.00-1.35] | 5.33 [5.15-5.63] | 2.32 [2.21-2.55] | 8.66 | 0 / 70 / 186 / 0 / 0 |
| cold | direct-4 | 1.07 [0.95-1.11] | 4.06 [3.94-4.10] | 0.88 [0.76-0.92] | 4.83 | 0 / 256 / 0 / 0 / 0 |
| cold | direct-8 | 1.64 [1.64-1.85] | 5.90 [5.89-6.10] | 1.42 [1.41-1.63] | 8.66 | 0 / 0 / 256 / 0 / 0 |
| warm | prog-2-rebuild | 0.59 [0.58-0.59] | 5.00 [4.98-5.00] | 2.30 [2.27-2.33] | 8.66 | 53 / 43 / 161 / 0 / 0 |
| warm | prog-2-keep | 0.59 [0.57-0.60] | 4.04 [4.02-4.08] | 2.63 [2.57-2.64] | 8.66 | 54 / 119 / 83 / 0 / 0 |
| warm | prog-4-rebuild | 0.86 [0.85-0.86] | 4.96 [4.95-4.97] | 2.67 [2.65-2.68] | 8.66 | 0 / 119 / 137 / 0 / 0 |
| warm | direct-4 | 0.84 [0.82-0.85] | 3.83 [3.81-4.05] | 0.64 [0.63-0.65] | 4.83 | 0 / 256 / 0 / 0 / 0 |
| warm | direct-8 | 1.38 [1.35-1.40] | 5.63 [5.61-5.66] | 1.15 [1.13-1.18] | 8.66 | 0 / 0 / 256 / 0 / 0 |
| 0.5 GB/s | prog-2-rebuild | 5.15 [5.12-5.16] | 7.59 [7.58-7.61] | 16.80 [16.78-16.82] | 8.66 | 256 / 0 / 0 / 0 / 0 |
| 0.5 GB/s | prog-2-keep | 5.14 [5.10-5.15] | 7.59 [7.55-7.60] | 16.80 [16.76-16.81] | 8.66 | 256 / 0 / 0 / 0 / 0 |
| 0.5 GB/s | prog-4-rebuild | 8.88 [8.85-8.90] | 11.89 [11.86-11.91] | 16.84 [16.81-16.85] | 8.66 | 0 / 256 / 0 / 0 / 0 |
| 0.5 GB/s | direct-4 | 8.83 [8.82-8.84] | 11.82 [11.81-11.83] | 8.63 [8.62-8.64] | 4.83 | 0 / 256 / 0 / 0 / 0 |
| 0.5 GB/s | direct-8 | 17.05 [16.99-17.15] | 21.30 [21.25-21.40] | 16.73 [16.72-16.74] | 8.66 | 0 / 0 / 256 / 0 / 0 |
| 0.125 GB/s | prog-2-rebuild | 19.83 [19.82-19.90] | 22.25 [22.25-22.34] | 66.51 [66.48-66.59] | 8.66 | 256 / 0 / 0 / 0 / 0 |
| 0.125 GB/s | prog-2-keep | 19.83 [19.79-19.90] | 22.26 [22.23-22.35] | 66.58 [66.49-66.65] | 8.66 | 256 / 0 / 0 / 0 / 0 |
| 0.125 GB/s | prog-4-rebuild | 34.59 [34.53-34.70] | 37.57 [37.52-37.68] | 66.51 [66.48-66.62] | 8.66 | 0 / 256 / 0 / 0 / 0 |
| 0.125 GB/s | direct-4 | 34.38 [34.35-34.44] | 37.36 [37.33-37.42] | 34.11 [34.10-34.15] | 4.83 | 0 / 256 / 0 / 0 / 0 |
| 0.125 GB/s | direct-8 | 66.83 [66.81-66.86] | 71.08 [71.06-71.11] | 66.46 [66.46-66.47] | 8.66 | 0 / 0 / 256 / 0 / 0 |
