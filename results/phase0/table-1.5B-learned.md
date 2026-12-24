### Qwen2.5-1.5B-Instruct-learned (500 questions)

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

| Start and N | keep minus rebuild (points, 95% interval) |
|---|---|
| 2-n10 | -35.80 [-40.60, -31.00] |
| 2-n50 | -34.80 [-39.80, -30.00] |

