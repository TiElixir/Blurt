# Speed results

GPU NVIDIA GeForce RTX 5070, driver 596.36. Weight files on D: Samsung SSD 990 EVO Plus 2TB, originals on D: Samsung SSD 990 EVO Plus 2TB.
Sequential read, unbuffered (GB/s): Qwen2.5-3B-Instruct stage 0 4.74, Qwen2.5-3B-Instruct stage 2 5.07.
From the file cache: 12.77 GB/s. A cold run that read faster than 7.22 GB/s is marked not cold.

Cells are median (min-max, IQR).

## Warnings

None: every run was valid, and every cold run was cold by the rule.

## Qwen2.5-3B-Instruct, cold

| llama.cpp config | n | First output byte, parent (ms) | Last output byte, parent (ms) | Exit, parent (ms) | llama.cpp model load window (ms) | llama.cpp load (ms) | llama.cpp prompt eval (ms) | llama.cpp eval (ms) | llama.cpp total (ms) |
|---|---|---|---|---|---|---|---|---|---|
| llama-F16 | 5 | 3097 (3040-3534, IQR 45) | 5824 (5767-6276, IQR 47) | 6330 (6270-6952, IQR 50) | 2857 (2842-3310, IQR 36) | 96 (91-107, IQR 6) | 96 (91-107, IQR 6) | 2703 (2701-2709, IQR 4) | 2823 (2819-2850, IQR 9) |
| llama-Q8_0 | 5 | 1830 (1812-1870, IQR 17) | 3419 (3400-3459, IQR 13) | 3718 (3703-3756, IQR 14) | 1648 (1643-1690, IQR 25) | 58 (57-65, IQR 2) | 58 (56-65, IQR 2) | 1561 (1559-1563, IQR 2) | 1646 (1644-1654, IQR 5) |
| llama-Q4_K_M | 5 | 1216 (1200-1219, IQR 17) | 2269 (2251-2271, IQR 16) | 2480 (2460-2480, IQR 17) | 1040 (1021-1043, IQR 13) | 64 (62-68, IQR 2) | 63 (61-68, IQR 2) | 1025 (1024-1027, IQR 1) | 1116 (1114-1119, IQR 3) |

Which wins:

- First token (parent clock; includes llama.cpp): **llama-Q4_K_M**, median 1216 ms (every run beat every run of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **llama-Q4_K_M**, median 2269 ms (every run beat every run of the others).
