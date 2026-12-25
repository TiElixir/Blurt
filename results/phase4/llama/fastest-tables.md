# Speed results

GPU NVIDIA GeForce RTX 5070, driver 596.36. Weight files on D: Samsung SSD 990 EVO Plus 2TB, originals on D: Samsung SSD 990 EVO Plus 2TB.
Sequential read, unbuffered (GB/s): Qwen2.5-3B-Instruct stage 0 4.78, Qwen2.5-3B-Instruct stage 2 6.28.
From the file cache: 12.97 GB/s. A cold run that read faster than 7.25 GB/s is marked not cold.

Cells are median (min-max, IQR).

## Warnings

None: every run was valid, and every cold run was cold by the rule.

## Qwen2.5-3B-Instruct, cold

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 358 (354-426, IQR 13) | 364 (361-441, IQR 13) | 365 (361-443, IQR 13) | 3544 (3528-3578, IQR 29) | 2526 (2492-2656, IQR 21) | 6.49 (6.49-6.49, IQR 0.00) | 5.24 (5.11-5.32, IQR 0.04) |
| direct-4 | 4-bit | 5 | 506 (505-510, IQR 3) | 513 (511-517, IQR 4) | 515 (512-517, IQR 3) | 2152 (2149-2159, IQR 5) | 421 (420-425, IQR 4) | 2.25 (2.25-2.25, IQR 0.00) | 5.40 (5.39-5.43, IQR 0.02) |
| direct-8 | 8-bit | 5 | 837 (803-852, IQR 10) | 844 (810-860, IQR 11) | 844 (810-861, IQR 11) | 2997 (2962-3029, IQR 10) | 736 (701-752, IQR 11) | 3.81 (3.81-3.81, IQR 0.00) | 5.39 (5.25-5.58, IQR 0.05) |
| direct-16 | 16-bit | 5 | 1229 (1206-1238, IQR 7) | 1235 (1213-1245, IQR 8) | 1236 (1213-1245, IQR 8) | 4321 (4297-4330, IQR 14) | 1153 (1130-1162, IQR 9) | 6.33 (6.33-6.33, IQR 0.00) | 5.93 (5.91-6.03, IQR 0.04) |

| llama.cpp config | n | First output byte, parent (ms) | Last output byte, parent (ms) | Exit, parent (ms) | llama.cpp model load window (ms) | llama.cpp load (ms) | llama.cpp prompt eval (ms) | llama.cpp eval (ms) | llama.cpp total (ms) |
|---|---|---|---|---|---|---|---|---|---|
| llama-F16 | 5 | 1589 (1585-1626, IQR 8) | 4320 (4315-4356, IQR 7) | 4471 (4464-4505, IQR 9) | 1378 (1373-1384, IQR 3) | 96 (96-129, IQR 5) | 96 (95-128, IQR 5) | 2703 (2701-2704, IQR 2) | 2827 (2825-2859, IQR 3) |
| llama-Q8_0 | 5 | 1068 (1055-1073, IQR 7) | 2656 (2645-2659, IQR 6) | 2762 (2753-2764, IQR 1) | 893 (889-899, IQR 4) | 59 (58-60, IQR 0) | 58 (58-60, IQR 0) | 1561 (1558-1562, IQR 0) | 1646 (1644-1648, IQR 2) |
| llama-Q4_K_M | 5 | 828 (818-845, IQR 21) | 1887 (1870-1899, IQR 17) | 1987 (1969-2004, IQR 17) | 648 (639-660, IQR 12) | 63 (62-85, IQR 2) | 62 (61-84, IQR 2) | 1026 (1024-1030, IQR 2) | 1117 (1113-1139, IQR 8) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 25 | 23 | 1 | 124 | 82 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 2 -> 4 | 5 | 25 | 109.6 (109.3-118.3, IQR 7.5) | 115.9 (115.6-124.7, IQR 7.4) |
| prog-2-rebuild | 4 -> 8 | 5 | 49 | 127.4 (126.8-132.1, IQR 0.5) | 133.4 (132.7-138.1, IQR 0.5) |
| prog-2-rebuild | 8 -> 16 | 5 | 174 | 153.9 (151.2-154.9, IQR 3.1) | 165.0 (162.3-166.0, IQR 3.0) |
| prog-2-rebuild | single units to 16-bit | 35 a run | - | largest per run: 2.5 (2.2-4.3, IQR 0.3) | - |

Which wins:

- First token (process start, from the log): **prog-2-rebuild**, median 364 ms (every run beat every run of the others).
- First token (parent clock; includes llama.cpp): **prog-2-rebuild**, median 365 ms (every run beat every run of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **llama-Q4_K_M**, median 1887 ms (every run beat every run of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 1153 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 2.25 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-rebuild) by 149 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-rebuild) by 479 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-rebuild) by 871 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-4 BEATS the best progressive config (prog-2-rebuild) by 1392 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-8 BEATS the best progressive config (prog-2-rebuild) by 547 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-rebuild) by 777 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-rebuild ends at 16-bit.
