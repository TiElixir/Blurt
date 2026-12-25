# Phase 0: does a low-precision start hurt the answer?

Measured 24 and 25 December 2026 on an RTX 5070 (12 GB), driver 596.36. Accuracy only: nothing here is a speed result.

## Answer

**A 2-bit start is safe if it is short and the KV cache is rebuilt at the switch.** On the 3B model with all 1,319 GSM8K
test questions, writing the first 10 tokens at 2-bit and the rest at 16-bit costs 0.38 points (95% interval: a loss of
1.74 to a gain of 0.99). The target was a loss of no more than 2 points, so it is met, including at the end of the interval.

| Model | Final stage | Final stage alone | 10 tokens at 2-bit | 50 tokens | 100 tokens |
|---|---|---|---|---|---|
| 1.5B (500 questions) | 16-bit | 76.20% | 75.60% | 65.40% | 36.20% |
| 3B (500 questions) | 16-bit | 86.80% | 87.20% | 77.20% | 59.60% |
| 3B (1,319 questions) | 16-bit | 86.81% | 86.43% | not run | not run |
| 7B (500 questions) | 8-bit | 92.40% | 93.00% | 91.20% | 82.40% |

KV cache rebuilt in every row.

## What it means for the engine

- **Leave 2-bit early.** By 50 tokens the 1.5B and 3B have lost about 10 points. The 7B still holds at 50 but not at 100.
  Emitted tokens are final, so reasoning mistakes made at 2-bit stay in the answer.
- **Rebuild the cache when leaving 2-bit.** Reusing it cost 8 to 36 points in every 2-bit test with the learned base.
- **Reusing the cache is nearly free when leaving 4-bit** on the 3B and 7B after 50 or more tokens (within half a point).
  It cost about 3 points on the 1.5B at 50 tokens and on the 3B at 10 tokens. Rebuild stays the default.
- **A 4-bit start is the safer choice** if 2-bit saves little loading time. Phase 4 has to settle that.

## Negative results

- **The plain 2-bit quantiser is unusable by itself:** 0.00% on the 3B, printing rows of quote marks. It still passed the
  N = 10 target (-0.23 points), because the 16-bit model recovers from 10 junk tokens. A pass on accuracy therefore does
  not mean the early text is worth reading. The learned quantiser was used for that reason.
- **Even the learned 2-bit base is poor for whole answers:** 21.38% on the 3B (all questions), 8.40% on the 1.5B, 53.80% on the 7B.
- **4-bit alone costs 4.8 points on the 3B and 7.8 on the 1.5B.** On the 7B it costs 1.4, which could be noise.
- **A base scale chosen only for 2-bit error ruins the 4-bit stage** (loss 9.16 against 0.72 at 16-bit). The scale has
  to take the 4-bit stage into account, which brings it to 0.92.

## Method

- **Format:** 2-bit base + 2-bit residual + 4-bit residual, groups of 64 weights, one bf16 scale per group and stage.
  Embeddings and `lm_head` start at 4-bit. Norms and biases stay at 16-bit.
- **Plain quantiser:** scales by search, minimising 2-bit error plus 16 times the 4-bit error.
- **Learned quantiser** (the one better quantiser the plan allows): block-wise learned rounding, as in SignRound. 400 steps
  for the base, 200 for the first residual, 128 sequences of 512 tokens. The calibration text was written by the
  16-bit model from 144 general prompts and holds no GSM8K questions. The 7B used the 3B's text.
- **Format choice** (group size, look-ahead weight) used 64 GSM8K training questions, never the test set.
- **Evaluation:** greedy decoding, repetition penalty off, up to 768 new tokens, the same questions and batches in every
  config of a model. The 500-question runs use the first 500 test questions. Intervals are paired bootstraps over
  questions with 10,000 draws.
- **Memory:** PyTorch was capped below free VRAM. Shared GPU memory grew by at most 8 MiB in any run.

## Limits

- Switches went straight to the final stage. The full 2 -> 4 -> 8 -> 16 path is tested on the real engine in Phase 4.
- With 500 questions, intervals are 2 to 5 points either side, too wide to confirm a 2-point limit on the 1.5B.
- The first 500 questions suit 2-bit slightly better than the full set does (25.60% against 21.38% on the 3B).
- One task, one prompt style and English only. The 7B was not compared with its own 16-bit version, which does not fit.

## Full results: 3B, learned quantiser, 1,319 questions

| Config | Accuracy | Difference from fixed-16 (points, 95% interval) | Fixed / broken | Unfinished |
|---|---|---|---|---|
| fixed-16 | 86.81% | reference | 0 / 0 | - |
| fixed-2 | 21.38% | -65.43 [-68.01, -62.77] | 9 / 872 | 37 |
| 2-n10-rebuild | 86.43% | -0.38 [-1.74, +0.99] | 38 / 43 | 6 |

## Full results: 3B, learned quantiser, 500 questions

| Config | Accuracy | Difference from fixed-16 (points, 95% interval) | Fixed / broken | Unfinished |
|---|---|---|---|---|
| fixed-16 | 86.80% | reference | 0 / 0 | - |
| fixed-8 | 86.40% | -0.40 [-2.60, +1.80] | 15 / 17 | 2 |
| fixed-4 | 82.00% | -4.80 [-7.80, -1.80] | 19 / 43 | 2 |
| fixed-2 | 25.60% | -61.20 [-65.60, -56.80] | 2 / 308 | 19 |
| 2-n10-rebuild | 87.20% | +0.40 [-1.80, +2.60] | 16 / 14 | 3 |
| 2-n10-keep | 68.40% | -18.40 [-22.40, -14.60] | 13 / 105 | 10 |
| 2-n50-rebuild | 77.20% | -9.60 [-13.00, -6.40] | 14 / 62 | 4 |
| 2-n50-keep | 59.80% | -27.00 [-31.20, -22.80] | 9 / 144 | 11 |
| 2-n100-rebuild | 59.60% | -27.20 [-31.60, -23.00] | 12 / 148 | 3 |
| 2-n100-keep | 48.20% | -38.60 [-43.20, -34.20] | 7 / 200 | 15 |
| 4-n10-rebuild | 87.20% | +0.40 [-1.60, +2.40] | 14 / 12 | 1 |
| 4-n10-keep | 84.40% | -2.40 [-5.40, +0.40] | 21 / 33 | 3 |
| 4-n50-rebuild | 84.80% | -2.00 [-4.60, +0.60] | 18 / 28 | 1 |
| 4-n50-keep | 84.60% | -2.20 [-5.00, +0.60] | 21 / 32 | 1 |
| 4-n100-rebuild | 84.80% | -2.00 [-5.00, +0.80] | 22 / 32 | 2 |
| 4-n100-keep | 84.40% | -2.40 [-5.40, +0.60] | 24 / 36 | 1 |

| Start and N | keep minus rebuild (points, 95% interval) |
|---|---|
| 2-n10 | -18.80 [-22.80, -15.00] |
| 2-n50 | -17.40 [-21.40, -13.40] |
| 2-n100 | -11.40 [-15.00, -8.00] |
| 4-n10 | -2.80 [-5.60, +0.00] |
| 4-n50 | -0.20 [-2.40, +2.00] |
| 4-n100 | -0.40 [-2.40, +1.60] |

## Full results: 3B, plain quantiser, 1,319 questions

| Config | Accuracy | Difference from fixed-16 (points, 95% interval) | Fixed / broken | Unfinished |
|---|---|---|---|---|
| fixed-16 | 86.81% | reference | 0 / 0 | 3 |
| fixed-8 | 85.29% | -1.52 [-2.73, -0.30] | 22 / 42 | 4 |
| fixed-4 | 79.08% | -7.73 [-9.86, -5.61] | 55 / 157 | 15 |
| fixed-2 | 0.00% | -86.81 [-88.55, -84.91] | 0 / 1145 | 1319 |
| 2-n10-rebuild | 86.58% | -0.23 [-1.67, +1.21] | 46 / 49 | 10 |
| 2-n10-keep | 0.83% | -85.97 [-87.87, -84.00] | 2 / 1136 | 1028 |

| Start and N | keep minus rebuild (points, 95% interval) |
|---|---|
| 2-n10 | -85.75 [-87.64, -83.78] |

## Full results: 1.5B, learned quantiser, 500 questions

| Config | Accuracy | Difference from fixed-16 (points, 95% interval) | Fixed / broken | Unfinished |
|---|---|---|---|---|
| fixed-16 | 76.20% | reference | 0 / 0 | 5 |
| fixed-8 | 76.20% | +0.00 [-2.60, +2.80] | 24 / 24 | 3 |
| fixed-4 | 68.40% | -7.80 [-11.60, -4.00] | 29 / 68 | 7 |
| fixed-2 | 8.40% | -67.80 [-72.00, -63.60] | 4 / 343 | 53 |
| 2-n10-rebuild | 75.60% | -0.60 [-3.40, +2.20] | 25 / 28 | 4 |
| 2-n10-keep | 39.80% | -36.40 [-41.00, -31.80] | 14 / 196 | 50 |
| 2-n50-rebuild | 65.40% | -10.80 [-15.00, -6.60] | 35 / 89 | 3 |
| 2-n50-keep | 30.60% | -45.60 [-50.40, -40.80] | 15 / 243 | 88 |
| 2-n100-rebuild | 36.20% | -40.00 [-44.80, -35.20] | 15 / 215 | 10 |
| 2-n100-keep | 18.00% | -58.20 [-62.80, -53.60] | 8 / 299 | 102 |
| 4-n50-rebuild | 75.60% | -0.60 [-3.80, +2.60] | 32 / 35 | 4 |
| 4-n50-keep | 72.60% | -3.60 [-7.00, -0.20] | 29 / 47 | 4 |

| Start and N | keep minus rebuild (points, 95% interval) |
|---|---|
| 2-n10 | -35.80 [-40.60, -31.00] |
| 2-n50 | -34.80 [-39.80, -30.00] |
| 2-n100 | -18.20 [-22.20, -14.20] |
| 4-n50 | -3.00 [-6.00, -0.20] |

## Full results: 7B, learned quantiser, 500 questions

| Config | Accuracy | Difference from fixed-8 (points, 95% interval) | Fixed / broken | Unfinished |
|---|---|---|---|---|
| fixed-8 | 92.40% | reference | 0 / 0 | 1 |
| fixed-4 | 91.00% | -1.40 [-3.40, +0.60] | 10 / 17 | 0 |
| fixed-2 | 53.80% | -38.60 [-43.00, -34.00] | 6 / 199 | 5 |
| 2-n10-rebuild | 93.00% | +0.60 [-0.80, +2.00] | 8 / 5 | 0 |
| 2-n10-keep | 85.20% | -7.20 [-10.20, -4.20] | 13 / 49 | 1 |
| 2-n50-rebuild | 91.20% | -1.20 [-3.40, +0.80] | 11 / 17 | 0 |
| 2-n50-keep | 81.20% | -11.20 [-14.60, -7.80] | 12 / 68 | 2 |
| 2-n100-rebuild | 82.40% | -10.00 [-13.40, -6.60] | 15 / 65 | 1 |
| 2-n100-keep | 72.80% | -19.60 [-23.40, -15.80] | 7 / 105 | 2 |
| 4-n50-rebuild | 92.40% | +0.00 [-1.80, +1.80] | 10 / 10 | 1 |
| 4-n50-keep | 92.80% | +0.40 [-1.20, +2.00] | 10 / 8 | 2 |

| Start and N | keep minus rebuild (points, 95% interval) |
|---|---|
| 2-n10 | -7.80 [-10.80, -5.00] |
| 2-n50 | -10.00 [-13.20, -6.80] |
| 2-n100 | -9.60 [-12.60, -6.60] |
| 4-n50 | +0.40 [-1.40, +2.20] |

## Sample outputs

First test question (Janet's duck eggs). The part in bold was written at 2-bit; line breaks are shown as "/".

- 3B, plain, 10 tokens, rebuild, correct: a row of quote marks, then "To determine how much Janet makes every day at the
  farmers' market, we need to follow these steps: / 1. Calculate the total number of eggs laid per day..."
- 3B, learned, 10 tokens, rebuild, wrong: "**To determine how much money Janet makes every day** at the farmers' market, we need
  to follow these steps: / 1. Calculate the total number of eggs laid per day. / 2. Determine the number of eggs used for breakfast..."
- 3B, learned, 50 tokens, rebuild, correct: "**To determine how much money Janet makes every day at the farmers' market, we need to
  break down the problem step by step. / 1. Calculate the total number of eggs produced per day: / - Janet produces 16 eggs** per day..."
- 7B, learned, 10 tokens, rebuild, correct: "**Sure, let's break down the problem step by** step: / 1. Calculate the total number of
  eggs laid by Janet's ducks per day: / Janet's ducks lay 16 eggs per day..."

Every answer is saved in `results/phase0/runs/`. `python/phase0/run_all.sh` reruns whatever is missing, and
`paper.md` covers arXiv 2608.04048.
