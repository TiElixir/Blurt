# Speed results

GPU NVIDIA GeForce RTX 5070, driver 596.36. Weight files on D: Samsung SSD 990 EVO Plus 2TB, originals on D: Samsung SSD 990 EVO Plus 2TB.
Sequential read, unbuffered (GB/s): Qwen2.5-3B-Instruct stage 0 6.83, Qwen2.5-3B-Instruct stage 2 5.95, Qwen2.5-1.5B-Instruct stage 0 5.93, Qwen2.5-1.5B-Instruct stage 2 7.00, Qwen2.5-7B-Instruct stage 0 5.96, Qwen2.5-7B-Instruct stage 2 6.22.
From the file cache: 12.81 GB/s. A cold run that read faster than 8.33 GB/s is marked not cold.

Cells are median (min-max, IQR).

## Warnings

None: every run was valid, and every cold run was cold by the rule.
- left out of the plan: Qwen2.5-7B-Instruct direct-16: the 16-bit weights (15.2 GB) do not fit in 12 GB of VRAM

## Qwen2.5-3B-Instruct, cold

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 357 (323-366, IQR 13) | 364 (329-373, IQR 12) | 364 (330-373, IQR 12) | 3482 (3410-3535, IQR 52) | 2480 (2441-2792, IQR 106) | 6.49 (6.49-6.49, IQR 0.00) | 5.34 (4.59-5.48, IQR 0.31) |
| prog-2-keep | 16-bit | 5 | 359 (351-420, IQR 42) | 365 (357-426, IQR 41) | 366 (358-427, IQR 41) | 3042 (2952-3046, IQR 8) | 2353 (2328-2509, IQR 113) | 6.49 (6.43-6.49, IQR 0.00) | 5.44 (4.96-5.48, IQR 0.29) |
| prog-4-rebuild | 16-bit | 5 | 512 (478-927, IQR 15) | 519 (484-933, IQR 17) | 520 (485-933, IQR 17) | 3594 (3590-4033, IQR 35) | 2521 (2473-2899, IQR 59) | 6.49 (6.43-6.49, IQR 0.06) | 5.36 (4.36-5.49, IQR 0.20) |
| direct-4 | 4-bit | 5 | 509 (485-578, IQR 35) | 515 (493-584, IQR 35) | 516 (493-585, IQR 35) | 2139 (2120-2211, IQR 36) | 424 (402-494, IQR 35) | 2.25 (2.25-2.25, IQR 0.00) | 6.41 (4.69-6.48, IQR 1.12) |
| direct-8 | 8-bit | 5 | 733 (732-842, IQR 71) | 741 (738-848, IQR 71) | 741 (739-849, IQR 71) | 2885 (2882-2991, IQR 71) | 633 (630-740, IQR 71) | 3.81 (3.81-3.81, IQR 0.00) | 6.39 (5.39-6.42, IQR 0.69) |
| direct-16 | 16-bit | 5 | 1220 (1210-1377, IQR 55) | 1228 (1216-1383, IQR 55) | 1229 (1217-1384, IQR 55) | 4296 (4282-4452, IQR 55) | 1147 (1134-1301, IQR 55) | 6.33 (6.33-6.33, IQR 0.00) | 6.00 (5.19-6.02, IQR 0.22) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 25 | 25 | 1 | 124 | 85 |
| prog-2-keep | 22 | 38 | 12 | 127 | 56 |
| prog-4-rebuild | 0 | 41 | 1 | 125 | 91 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 2 -> 4 | 5 | 25 | 108.4 (84.1-117.9, IQR 0.2) | 114.6 (90.4-124.2, IQR 0.2) |
| prog-2-rebuild | 4 -> 8 | 5 | 47 | 126.5 (125.4-127.2, IQR 1.0) | 132.4 (131.4-133.3, IQR 1.0) |
| prog-2-rebuild | 8 -> 16 | 5 | 171 | 150.4 (150.2-155.1, IQR 2.6) | 161.5 (161.2-166.3, IQR 2.7) |
| prog-2-rebuild | single units to 16-bit | 35 a run | - | largest per run: 2.6 (2.3-3.5, IQR 0.2) | - |
| prog-2-keep | 2 -> 4 | 5 | 22 | 0.1 (0.0-8.6, IQR 0.0) | - |
| prog-2-keep | 4 -> 8 | 5 | 60 | 0.1 (-0.3-0.1, IQR 0.1) | - |
| prog-2-keep | 8 -> 16 | 5 | 200 | 0.0 (-0.0-2.7, IQR 0.4) | - |
| prog-2-keep | single units to 16-bit | 37 a run | - | largest per run: 2.9 (2.2-6.2, IQR 0.3) | - |
| prog-4-rebuild | 4 -> 8 | 5 | 41 | 126.4 (125.8-128.0, IQR 0.8) | 132.4 (131.8-134.0, IQR 0.8) |
| prog-4-rebuild | 8 -> 16 | 5 | 165 | 152.5 (150.0-153.0, IQR 2.4) | 163.6 (161.1-164.1, IQR 2.5) |
| prog-4-rebuild | single units to 16-bit | 35 a run | - | largest per run: 2.7 (2.2-4.6, IQR 1.2) | - |

Which wins:

- First token (process start, from the log): **prog-2-rebuild**, median 364 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-rebuild**, median 364 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **direct-4**, median 2139 ms (every run beat every run of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 1147 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 2.25 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-rebuild) by 151 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-rebuild) by 377 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-rebuild) by 864 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-4 BEATS the best progressive config (prog-2-keep) by 903 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-8 BEATS the best progressive config (prog-2-keep) by 157 ms (their runs overlap); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-keep) by 1254 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.

## Qwen2.5-3B-Instruct, warm

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 373 (364-375, IQR 3) | 380 (371-382, IQR 1) | 381 (372-383, IQR 1) | 3620 (3596-3626, IQR 2) | 2683 (2634-2786, IQR 11) | 6.49 (6.43-6.49, IQR 0.06) | 4.84 (4.59-4.98, IQR 0.02) |
| prog-2-keep | 16-bit | 5 | 378 (372-387, IQR 8) | 385 (379-394, IQR 10) | 386 (380-395, IQR 10) | 3084 (3049-3118, IQR 15) | 2728 (2710-2809, IQR 77) | 6.49 (6.49-6.49, IQR 0.00) | 4.45 (4.37-4.56, IQR 0.11) |
| prog-4-rebuild | 16-bit | 5 | 434 (426-443, IQR 10) | 441 (434-450, IQR 12) | 442 (434-451, IQR 11) | 3545 (3480-3571, IQR 50) | 2711 (2633-2786, IQR 116) | 6.49 (6.43-6.49, IQR 0.06) | 4.85 (4.61-5.04, IQR 0.29) |
| direct-4 | 4-bit | 5 | 383 (378-395, IQR 9) | 390 (387-403, IQR 9) | 391 (387-403, IQR 9) | 2014 (2013-2025, IQR 7) | 300 (295-311, IQR 9) | 2.25 (2.25-2.25, IQR 0.00) | 8.89 (8.79-9.18, IQR 0.12) |
| direct-8 | 8-bit | 5 | 565 (552-570, IQR 4) | 572 (561-577, IQR 5) | 573 (561-578, IQR 5) | 2717 (2706-2727, IQR 5) | 463 (452-470, IQR 6) | 3.81 (3.81-3.81, IQR 0.00) | 9.67 (9.33-9.87, IQR 0.25) |
| direct-16 | 16-bit | 5 | 967 (957-978, IQR 7) | 976 (964-985, IQR 7) | 977 (967-986, IQR 7) | 4045 (4034-4052, IQR 7) | 894 (882-903, IQR 8) | 6.33 (6.33-6.33, IQR 0.00) | 7.93 (7.92-8.17, IQR 0.06) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 9 | 24 | 1 | 146 | 76 |
| prog-2-keep | 6 | 49 | 17 | 155 | 26 |
| prog-4-rebuild | 0 | 46 | 1 | 142 | 70 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 2 -> 4 | 5 | 9 | 93.1 (83.1-94.3, IQR 10.6) | 99.5 (89.4-100.7, IQR 10.6) |
| prog-2-rebuild | 4 -> 8 | 5 | 33 | 125.9 (125.7-126.8, IQR 0.9) | 132.0 (131.6-133.0, IQR 0.8) |
| prog-2-rebuild | 8 -> 16 | 5 | 180 | 150.8 (150.4-152.5, IQR 1.1) | 161.9 (161.5-163.7, IQR 0.8) |
| prog-2-rebuild | single units to 16-bit | 34 a run | - | largest per run: 3.0 (2.8-3.9, IQR 0.9) | - |
| prog-2-keep | 2 -> 4 | 5 | 6 | 0.1 (0.0-9.5, IQR 5.6) | - |
| prog-2-keep | 4 -> 8 | 5 | 56 | 0.1 (0.0-2.6, IQR 0.1) | - |
| prog-2-keep | 8 -> 16 | 5 | 230 | 0.2 (-0.0-3.4, IQR 2.8) | - |
| prog-2-keep | single units to 16-bit | 37 a run | - | largest per run: 2.5 (2.3-3.6, IQR 0.5) | - |
| prog-4-rebuild | 4 -> 8 | 5 | 46 | 127.6 (126.6-133.9, IQR 0.9) | 133.6 (132.7-139.8, IQR 0.9) |
| prog-4-rebuild | 8 -> 16 | 5 | 186 | 153.9 (152.9-156.4, IQR 0.7) | 165.0 (164.0-167.6, IQR 0.8) |
| prog-4-rebuild | single units to 16-bit | 34 a run | - | largest per run: 3.0 (2.4-3.3, IQR 0.7) | - |

Which wins:

- First token (process start, from the log): **prog-2-rebuild**, median 380 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-rebuild**, median 381 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **direct-4**, median 2014 ms (every run beat every run of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 894 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 2.25 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-rebuild) by 10 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-rebuild) by 192 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-rebuild) by 596 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-4 BEATS the best progressive config (prog-2-keep) by 1070 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-8 BEATS the best progressive config (prog-2-keep) by 368 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-keep) by 961 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.

## Qwen2.5-3B-Instruct, t0.5

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 2096 (2077-2102, IQR 3) | 2110 (2084-2113, IQR 6) | 2110 (2085-2115, IQR 7) | 3533 (3521-3538, IQR 4) | 19210 (19183-19226, IQR 10) | 6.43 (6.41-6.43, IQR 0.02) | 0.50 (0.50-0.50, IQR 0.00) |
| prog-2-keep | 16-bit | 5 | 2088 (2078-2107, IQR 12) | 2096 (2087-2114, IQR 12) | 2096 (2088-2115, IQR 12) | 3525 (3511-3541, IQR 8) | 19195 (19186-19314, IQR 12) | 6.41 (6.41-6.43, IQR 0.02) | 0.50 (0.50-0.50, IQR 0.00) |
| prog-4-rebuild | 16-bit | 5 | 3686 (3658-3699, IQR 1) | 3693 (3665-3706, IQR 3) | 3694 (3666-3707, IQR 3) | 5334 (5300-5344, IQR 5) | 19214 (19202-19244, IQR 3) | 6.41 (6.41-6.43, IQR 0.02) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-4 | 4-bit | 5 | 3637 (3628-3662, IQR 25) | 3644 (3637-3671, IQR 31) | 3645 (3638-3672, IQR 31) | 5267 (5265-5299, IQR 27) | 3553 (3545-3580, IQR 30) | 2.25 (2.25-2.25, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-8 | 8-bit | 5 | 6941 (6927-6963, IQR 13) | 6948 (6934-6972, IQR 20) | 6949 (6935-6973, IQR 21) | 9094 (9079-9115, IQR 16) | 6839 (6826-6864, IQR 20) | 3.81 (3.81-3.81, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-16 | 16-bit | 5 | 12709 (12593-12769, IQR 64) | 12725 (12601-12776, IQR 63) | 12727 (12601-12777, IQR 63) | 15791 (15667-15843, IQR 64) | 12488 (12459-12510, IQR 33) | 6.33 (6.33-6.33, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 256 | 0 | 0 | 0 | 0 |
| prog-2-keep | 256 | 0 | 0 | 0 | 0 |
| prog-4-rebuild | 0 | 256 | 0 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Which wins:

- First token (process start, from the log): **prog-2-keep**, median 2096 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-keep**, median 2096 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **prog-2-keep**, median 3525 ms (not clear of the spread of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 12488 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 2.25 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-keep) by 1549 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-keep) by 4853 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-keep) by 10629 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-4 loses to the best progressive config (prog-2-keep) by 1743 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-keep) by 5570 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-keep) by 12267 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.

## Qwen2.5-3B-Instruct, t0.125

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 7779 (7768-7794, IQR 8) | 7786 (7774-7800, IQR 7) | 7789 (7775-7801, IQR 7) | 9202 (9193-9217, IQR 10) | 76437 (76429-76454, IQR 13) | 6.41 (6.41-6.43, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| prog-2-keep | 16-bit | 5 | 7790 (7777-7809, IQR 13) | 7797 (7783-7817, IQR 13) | 7797 (7784-7818, IQR 13) | 9217 (9205-9237, IQR 12) | 76445 (76432-76461, IQR 20) | 6.41 (6.41-6.43, IQR 0.02) | 0.13 (0.13-0.13, IQR 0.00) |
| prog-4-rebuild | 16-bit | 5 | 14309 (14204-14331, IQR 73) | 14315 (14211-14338, IQR 72) | 14316 (14212-14338, IQR 72) | 15944 (15839-15963, IQR 66) | 76460 (76425-76527, IQR 30) | 6.41 (6.41-6.43, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| direct-4 | 4-bit | 5 | 14083 (14023-14119, IQR 53) | 14091 (14029-14125, IQR 53) | 14092 (14030-14125, IQR 53) | 15720 (15660-15749, IQR 54) | 13912 (13900-13914, IQR 11) | 2.25 (2.25-2.25, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| direct-8 | 8-bit | 5 | 27209 (27174-27294, IQR 110) | 27216 (27182-27300, IQR 110) | 27216 (27183-27301, IQR 110) | 29360 (29325-29445, IQR 109) | 27024 (27014-27042, IQR 11) | 3.81 (3.81-3.81, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| direct-16 | 16-bit | 5 | 49636 (49617-49645, IQR 11) | 49642 (49625-49652, IQR 12) | 49642 (49626-49653, IQR 12) | 52712 (52694-52722, IQR 8) | 49489 (49487-49524, IQR 3) | 6.33 (6.33-6.33, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 256 | 0 | 0 | 0 | 0 |
| prog-2-keep | 256 | 0 | 0 | 0 | 0 |
| prog-4-rebuild | 0 | 256 | 0 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Which wins:

- First token (process start, from the log): **prog-2-rebuild**, median 7786 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-rebuild**, median 7789 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **prog-2-rebuild**, median 9202 ms (not clear of the spread of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 49489 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 2.25 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-rebuild) by 6305 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-rebuild) by 19430 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-rebuild) by 41856 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-4 loses to the best progressive config (prog-2-rebuild) by 6518 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-rebuild) by 20158 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-rebuild) by 43509 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-rebuild ends at 16-bit.

## Qwen2.5-1.5B-Instruct, cold

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 275 (268-297, IQR 14) | 282 (275-305, IQR 15) | 283 (275-305, IQR 15) | 2088 (2081-2112, IQR 11) | 1292 (1276-1392, IQR 47) | 3.46 (3.42-3.46, IQR 0.00) | 5.04 (4.70-5.44, IQR 0.45) |
| prog-2-keep | 16-bit | 5 | 317 (278-387, IQR 15) | 324 (285-393, IQR 15) | 325 (286-393, IQR 15) | 1948 (1875-1976, IQR 27) | 1250 (1229-1410, IQR 34) | 3.46 (3.42-3.46, IQR 0.00) | 5.35 (4.78-5.47, IQR 0.33) |
| prog-4-rebuild | 16-bit | 5 | 316 (305-337, IQR 20) | 323 (312-344, IQR 20) | 324 (312-344, IQR 20) | 2098 (2080-2104, IQR 15) | 1312 (1281-1332, IQR 34) | 3.46 (3.42-3.46, IQR 0.04) | 5.29 (5.06-5.44, IQR 0.19) |
| direct-4 | 4-bit | 5 | 312 (290-355, IQR 40) | 320 (296-362, IQR 41) | 320 (297-362, IQR 43) | 1374 (1346-1417, IQR 41) | 272 (248-314, IQR 41) | 1.34 (1.34-1.34, IQR 0.00) | 6.24 (4.93-6.37, IQR 0.98) |
| direct-8 | 8-bit | 5 | 424 (412-477, IQR 52) | 430 (418-483, IQR 50) | 431 (419-484, IQR 50) | 1736 (1723-1790, IQR 50) | 377 (363-429, IQR 50) | 2.12 (2.12-2.12, IQR 0.00) | 6.01 (5.24-6.35, IQR 1.08) |
| direct-16 | 16-bit | 5 | 717 (704-779, IQR 11) | 723 (711-786, IQR 12) | 724 (711-786, IQR 12) | 2393 (2377-2457, IQR 11) | 679 (666-741, IQR 12) | 3.36 (3.36-3.36, IQR 0.00) | 5.39 (5.12-5.49, IQR 0.17) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 1 | 27 | 5 | 101 | 121 |
| prog-2-keep | 1 | 35 | 18 | 102 | 102 |
| prog-4-rebuild | 0 | 33 | 5 | 100 | 117 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 4 -> 8 | 5 | 28 | 71.8 (71.4-72.3, IQR 0.3) | 76.3 (76.0-76.8, IQR 0.3) |
| prog-2-rebuild | 8 -> 16 | 5 | 135 | 57.7 (56.9-79.5, IQR 1.9) | 63.4 (62.6-85.2, IQR 2.0) |
| prog-2-rebuild | 2 -> 4 | 4 | 4 | 44.8 (41.3-48.8, IQR 6.9) | 48.6 (44.9-52.6, IQR 6.9) |
| prog-2-rebuild | single units to 16-bit | 28 a run | - | largest per run: 1.9 (1.8-3.0, IQR 1.2) | - |
| prog-2-keep | 4 -> 8 | 5 | 36 | 1.7 (0.1-4.1, IQR 3.3) | - |
| prog-2-keep | 8 -> 16 | 5 | 154 | 0.4 (0.0-2.8, IQR 0.4) | - |
| prog-2-keep | 2 -> 4 | 4 | 5.5 | 0.1 (-0.2-0.2, IQR 0.2) | - |
| prog-2-keep | single units to 16-bit | 28 a run | - | largest per run: 3.0 (2.0-4.1, IQR 1.1) | - |
| prog-4-rebuild | 4 -> 8 | 5 | 33 | 71.8 (71.6-72.3, IQR 0.2) | 76.4 (76.2-76.9, IQR 0.2) |
| prog-4-rebuild | 8 -> 16 | 5 | 139 | 57.8 (57.6-60.4, IQR 2.0) | 63.5 (63.3-66.1, IQR 2.0) |
| prog-4-rebuild | single units to 16-bit | 29 a run | - | largest per run: 2.1 (1.6-3.7, IQR 1.5) | - |

Which wins:

- First token (process start, from the log): **prog-2-rebuild**, median 282 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-rebuild**, median 283 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **direct-4**, median 1374 ms (every run beat every run of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 679 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 1.34 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-rebuild) by 37 ms (their runs overlap); it is at 4-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-rebuild) by 148 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-rebuild) by 441 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-rebuild ends at 16-bit.
- 256 tokens: direct-4 BEATS the best progressive config (prog-2-keep) by 574 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-8 BEATS the best progressive config (prog-2-keep) by 212 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-keep) by 445 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.

## Qwen2.5-1.5B-Instruct, warm

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 318 (311-327, IQR 1) | 325 (318-334, IQR 2) | 326 (319-335, IQR 2) | 2146 (2116-2155, IQR 12) | 1112 (1056-1186, IQR 40) | 3.42 (3.42-3.46, IQR 0.04) | 6.50 (6.00-7.13, IQR 0.17) |
| prog-2-keep | 16-bit | 5 | 310 (296-316, IQR 11) | 317 (303-325, IQR 11) | 318 (304-325, IQR 11) | 2017 (1964-2054, IQR 53) | 1102 (1015-1195, IQR 42) | 3.42 (3.42-3.46, IQR 0.04) | 6.07 (5.44-6.82, IQR 0.41) |
| prog-4-rebuild | 16-bit | 5 | 334 (330-340, IQR 5) | 342 (338-347, IQR 5) | 343 (339-348, IQR 6) | 2171 (2147-2175, IQR 11) | 1079 (1042-1133, IQR 15) | 3.42 (3.42-3.46, IQR 0.04) | 6.75 (6.35-7.25, IQR 0.53) |
| direct-4 | 4-bit | 5 | 286 (283-295, IQR 8) | 294 (292-303, IQR 8) | 295 (293-303, IQR 8) | 1352 (1343-1356, IQR 7) | 249 (247-257, IQR 8) | 1.34 (1.34-1.34, IQR 0.00) | 8.37 (8.35-8.97, IQR 0.29) |
| direct-8 | 8-bit | 5 | 333 (325-343, IQR 5) | 342 (332-350, IQR 6) | 342 (333-351, IQR 6) | 1649 (1637-1661, IQR 8) | 287 (278-296, IQR 6) | 2.12 (2.12-2.12, IQR 0.00) | 9.08 (8.69-9.27, IQR 0.16) |
| direct-16 | 16-bit | 5 | 507 (484-512, IQR 20) | 514 (494-519, IQR 20) | 515 (494-520, IQR 20) | 2183 (2162-2189, IQR 18) | 469 (448-474, IQR 21) | 3.36 (3.36-3.36, IQR 0.00) | 8.61 (8.34-8.83, IQR 0.22) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 0 | 6 | 1 | 93 | 156 |
| prog-2-keep | 0 | 11 | 15 | 91 | 137 |
| prog-4-rebuild | 0 | 5 | 1 | 87 | 164 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 4 -> 8 | 5 | 6 | 49.1 (48.0-52.8, IQR 2.0) | 53.0 (51.9-55.4, IQR 3.0) |
| prog-2-rebuild | 8 -> 16 | 5 | 100 | 54.0 (53.7-54.9, IQR 0.2) | 59.7 (59.3-60.5, IQR 0.3) |
| prog-2-rebuild | single units to 16-bit | 29 a run | - | largest per run: 2.5 (2.3-3.1, IQR 0.2) | - |
| prog-2-keep | 4 -> 8 | 5 | 11 | 3.2 (0.1-3.6, IQR 3.2) | - |
| prog-2-keep | 8 -> 16 | 5 | 119 | 0.1 (-0.0-2.8, IQR 0.4) | - |
| prog-2-keep | single units to 16-bit | 29 a run | - | largest per run: 3.6 (2.2-5.3, IQR 1.6) | - |
| prog-4-rebuild | 4 -> 8 | 5 | 5 | 49.4 (48.2-51.9, IQR 1.3) | 53.4 (52.0-56.5, IQR 1.4) |
| prog-4-rebuild | 8 -> 16 | 5 | 92 | 57.0 (54.8-58.4, IQR 0.8) | 62.5 (60.4-63.9, IQR 0.9) |
| prog-4-rebuild | single units to 16-bit | 28 a run | - | largest per run: 1.8 (1.5-2.1, IQR 0.4) | - |

Which wins:

- First token (process start, from the log): **direct-4**, median 294 ms (every run beat every run of the others).
- First token (parent clock; includes llama.cpp): **direct-4**, median 295 ms (every run beat every run of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **direct-4**, median 1352 ms (every run beat every run of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 469 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 1.34 GiB (every run beat every run of the others).
- first token: direct-4 BEATS the best progressive config (prog-2-keep) by 22 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-keep) by 25 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-keep) by 198 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-4 BEATS the best progressive config (prog-2-keep) by 665 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-8 BEATS the best progressive config (prog-2-keep) by 368 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-keep) by 166 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.

## Qwen2.5-1.5B-Instruct, t0.5

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 1136 (1123-1155, IQR 19) | 1143 (1132-1162, IQR 20) | 1144 (1133-1163, IQR 20) | 2209 (2199-2231, IQR 13) | 9651 (9640-9670, IQR 26) | 3.42 (3.41-3.42, IQR 0.01) | 0.50 (0.50-0.50, IQR 0.00) |
| prog-2-keep | 16-bit | 5 | 1123 (1111-1158, IQR 30) | 1131 (1118-1165, IQR 32) | 1132 (1119-1166, IQR 32) | 2104 (2092-2143, IQR 33) | 9639 (9626-9673, IQR 32) | 3.41 (3.41-3.42, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| prog-4-rebuild | 16-bit | 5 | 1873 (1865-1874, IQR 4) | 1880 (1874-1881, IQR 5) | 1881 (1874-1882, IQR 5) | 2938 (2936-2947, IQR 8) | 9643 (9638-9645, IQR 1) | 3.41 (3.41-3.42, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-4 | 4-bit | 5 | 1860 (1856-1865, IQR 6) | 1867 (1863-1872, IQR 5) | 1868 (1863-1873, IQR 5) | 2921 (2918-2926, IQR 4) | 1820 (1815-1824, IQR 4) | 1.34 (1.34-1.34, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-8 | 8-bit | 5 | 3507 (3500-3518, IQR 9) | 3514 (3509-3525, IQR 10) | 3515 (3509-3525, IQR 10) | 4822 (4814-4830, IQR 9) | 3460 (3453-3470, IQR 10) | 2.12 (2.12-2.12, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-16 | 16-bit | 5 | 6325 (6312-6345, IQR 17) | 6334 (6320-6353, IQR 17) | 6334 (6320-6353, IQR 20) | 7999 (7989-8019, IQR 17) | 6289 (6274-6307, IQR 19) | 3.36 (3.36-3.36, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 194 | 62 | 0 | 0 | 0 |
| prog-2-keep | 194 | 62 | 0 | 0 | 0 |
| prog-4-rebuild | 0 | 256 | 0 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 2 -> 4 | 5 | 194 | 92.5 (92.4-97.4, IQR 0.2) | 96.5 (96.3-101.3, IQR 0.1) |
| prog-2-keep | 2 -> 4 | 5 | 194 | 0.1 (0.0-5.0, IQR 0.1) | - |

Which wins:

- First token (process start, from the log): **prog-2-keep**, median 1131 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-keep**, median 1132 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **prog-2-keep**, median 2104 ms (every run beat every run of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 6289 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 1.34 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-keep) by 736 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-keep) by 2383 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-keep) by 5203 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-4 loses to the best progressive config (prog-2-keep) by 816 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-keep) by 2718 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-keep) by 5895 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.

## Qwen2.5-1.5B-Instruct, t0.125

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 16-bit | 5 | 4106 (4092-4155, IQR 12) | 4113 (4098-4161, IQR 10) | 4113 (4099-4162, IQR 10) | 5057 (5032-5107, IQR 33) | 38277 (38261-38331, IQR 4) | 3.41 (3.41-3.41, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| prog-2-keep | 16-bit | 5 | 4102 (4092-4117, IQR 7) | 4108 (4098-4125, IQR 7) | 4111 (4099-4126, IQR 7) | 5040 (5028-5060, IQR 18) | 38273 (38264-38290, IQR 8) | 3.41 (3.41-3.41, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| prog-4-rebuild | 16-bit | 5 | 7057 (7040-7065, IQR 21) | 7063 (7047-7071, IQR 22) | 7066 (7048-7072, IQR 22) | 8119 (8104-8127, IQR 22) | 38277 (38270-38333, IQR 3) | 3.41 (3.41-3.44, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| direct-4 | 4-bit | 5 | 7038 (7030-7094, IQR 62) | 7045 (7037-7119, IQR 62) | 7045 (7037-7119, IQR 62) | 8100 (8086-8169, IQR 62) | 6995 (6988-7069, IQR 59) | 1.34 (1.34-1.34, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| direct-8 | 8-bit | 5 | 13670 (13649-13740, IQR 83) | 13677 (13655-13747, IQR 81) | 13677 (13656-13747, IQR 81) | 14982 (14961-15052, IQR 85) | 13563 (13553-13649, IQR 28) | 2.12 (2.12-2.12, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| direct-16 | 16-bit | 5 | 24925 (24900-24977, IQR 28) | 24931 (24907-24984, IQR 27) | 24931 (24907-24985, IQR 27) | 26597 (26576-26652, IQR 26) | 24807 (24797-24811, IQR 3) | 3.36 (3.36-3.36, IQR 0.00) | 0.12 (0.12-0.12, IQR 0.00) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 256 | 0 | 0 | 0 | 0 |
| prog-2-keep | 256 | 0 | 0 | 0 | 0 |
| prog-4-rebuild | 0 | 256 | 0 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |
| direct-16 | 0 | 0 | 0 | 0 | 256 |

Which wins:

- First token (process start, from the log): **prog-2-keep**, median 4108 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-keep**, median 4111 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **prog-2-keep**, median 5040 ms (not clear of the spread of the others).
- Final precision (16-bit, among the configs that end there): **direct-16**, median 24807 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 1.34 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-keep) by 2936 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-8 loses to the best progressive config (prog-2-keep) by 9569 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- first token: direct-16 loses to the best progressive config (prog-2-keep) by 20823 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-4 loses to the best progressive config (prog-2-keep) by 3060 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-keep) by 9943 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 16-bit.
- 256 tokens: direct-16 loses to the best progressive config (prog-2-keep) by 21557 ms (no overlap between their runs); it is at 16-bit from the first token, prog-2-keep ends at 16-bit.

## Qwen2.5-7B-Instruct, cold

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 8-bit | 5 | 697 (648-719, IQR 37) | 704 (655-726, IQR 38) | 704 (655-726, IQR 36) | 5223 (4931-5230, IQR 21) | 2178 (2074-2906, IQR 161) | 8.66 (8.66-8.66, IQR 0.00) | 4.88 (3.44-5.20, IQR 0.47) |
| prog-2-keep | 8-bit | 5 | 744 (674-1232, IQR 386) | 751 (682-1238, IQR 385) | 751 (682-1239, IQR 385) | 4518 (4451-5018, IQR 364) | 1962 (1865-2428, IQR 385) | 8.66 (8.66-8.66, IQR 0.00) | 4.62 (3.82-4.87, IQR 0.74) |
| prog-4-rebuild | 8-bit | 5 | 1028 (990-1343, IQR 110) | 1035 (999-1350, IQR 110) | 1035 (999-1350, IQR 110) | 5325 (5147-5628, IQR 111) | 2320 (2209-2553, IQR 304) | 8.66 (8.66-8.66, IQR 0.00) | 4.67 (4.13-4.90, IQR 0.74) |
| direct-4 | 4-bit | 5 | 1064 (941-1102, IQR 62) | 1070 (947-1109, IQR 61) | 1071 (948-1109, IQR 64) | 4059 (3936-4097, IQR 69) | 880 (757-918, IQR 61) | 4.83 (4.83-4.83, IQR 0.00) | 5.64 (5.39-6.96, IQR 0.44) |
| direct-8 | 8-bit | 5 | 1637 (1630-1844, IQR 133) | 1645 (1636-1850, IQR 133) | 1645 (1637-1851, IQR 133) | 5899 (5892-6103, IQR 133) | 1419 (1411-1625, IQR 134) | 8.66 (8.66-8.66, IQR 0.00) | 6.35 (5.49-6.37, IQR 0.60) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 33 | 40 | 182 | 0 | 0 |
| prog-2-keep | 33 | 69 | 152 | 0 | 0 |
| prog-4-rebuild | 0 | 70 | 186 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 2 -> 4 | 5 | 33 | 288.9 (287.2-311.2, IQR 8.3) | 300.4 (297.9-322.8, IQR 8.4) |
| prog-2-rebuild | 4 -> 8 | 5 | 74 | 324.7 (324.2-338.0, IQR 3.3) | 340.2 (339.7-353.6, IQR 3.3) |
| prog-2-keep | 2 -> 4 | 5 | 33 | 0.0 (-0.1-22.6, IQR 22.4) | - |
| prog-2-keep | 4 -> 8 | 5 | 104 | 0.8 (0.1-3.4, IQR 2.9) | - |
| prog-4-rebuild | 4 -> 8 | 5 | 70 | 324.0 (321.8-329.5, IQR 4.5) | 339.5 (337.3-345.1, IQR 4.6) |

Which wins:

- First token (process start, from the log): **prog-2-rebuild**, median 704 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-rebuild**, median 704 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **direct-4**, median 4059 ms (every run beat every run of the others).
- Final precision (8-bit, among the configs that end there): **direct-8**, median 1419 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 4.83 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-rebuild) by 366 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 8-bit.
- first token: direct-8 loses to the best progressive config (prog-2-rebuild) by 941 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 8-bit.
- 256 tokens: direct-4 BEATS the best progressive config (prog-2-keep) by 460 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 8-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-keep) by 1381 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 8-bit.

## Qwen2.5-7B-Instruct, warm

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 8-bit | 5 | 581 (572-586, IQR 4) | 588 (579-593, IQR 5) | 589 (580-594, IQR 5) | 4996 (4983-4999, IQR 8) | 2301 (2271-2329, IQR 21) | 8.66 (8.66-8.66, IQR 0.00) | 4.57 (4.53-4.66, IQR 0.03) |
| prog-2-keep | 8-bit | 5 | 584 (568-592, IQR 13) | 592 (575-600, IQR 12) | 592 (575-601, IQR 12) | 4040 (4021-4080, IQR 10) | 2632 (2575-2642, IQR 14) | 8.66 (8.66-8.66, IQR 0.00) | 3.34 (3.32-3.43, IQR 0.03) |
| prog-4-rebuild | 8-bit | 5 | 848 (838-856, IQR 7) | 855 (846-864, IQR 7) | 856 (846-865, IQR 7) | 4960 (4954-4967, IQR 8) | 2672 (2655-2682, IQR 20) | 8.66 (8.66-8.66, IQR 0.00) | 3.84 (3.81-3.85, IQR 0.01) |
| direct-4 | 4-bit | 5 | 830 (815-844, IQR 16) | 837 (823-851, IQR 15) | 838 (824-852, IQR 13) | 3829 (3813-4050, IQR 14) | 637 (626-651, IQR 14) | 4.83 (4.83-4.83, IQR 0.00) | 8.02 (7.97-8.21, IQR 0.05) |
| direct-8 | 8-bit | 5 | 1369 (1343-1393, IQR 20) | 1376 (1351-1402, IQR 19) | 1376 (1352-1403, IQR 21) | 5629 (5606-5657, IQR 19) | 1150 (1126-1177, IQR 18) | 8.66 (8.66-8.66, IQR 0.00) | 8.09 (7.93-8.27, IQR 0.22) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 53 | 43 | 161 | 0 | 0 |
| prog-2-keep | 54 | 119 | 83 | 0 | 0 |
| prog-4-rebuild | 0 | 119 | 137 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |

Stall at each switch (time between the two tokens around it, less the usual time):

| Config | Switch | Times | After token (median) | Stall (ms) | of which KV rebuild (ms) |
|---|---|---|---|---|---|
| prog-2-rebuild | 2 -> 4 | 5 | 53 | 312.4 (293.6-314.0, IQR 2.1) | 324.0 (305.2-325.6, IQR 2.1) |
| prog-2-rebuild | 4 -> 8 | 5 | 95 | 334.0 (331.2-334.6, IQR 0.9) | 349.5 (346.7-350.2, IQR 0.8) |
| prog-2-keep | 2 -> 4 | 5 | 54 | 21.7 (21.0-24.8, IQR 0.7) | - |
| prog-2-keep | 4 -> 8 | 5 | 173 | 0.2 (0.1-3.4, IQR 3.0) | - |
| prog-4-rebuild | 4 -> 8 | 5 | 119 | 337.9 (336.6-341.8, IQR 1.3) | 353.5 (352.2-357.4, IQR 1.3) |

Which wins:

- First token (process start, from the log): **prog-2-rebuild**, median 588 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-rebuild**, median 589 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **direct-4**, median 3829 ms (not clear of the spread of the others).
- Final precision (8-bit, among the configs that end there): **direct-8**, median 1150 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 4.83 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-rebuild) by 249 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 8-bit.
- first token: direct-8 loses to the best progressive config (prog-2-rebuild) by 788 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 8-bit.
- 256 tokens: direct-4 BEATS the best progressive config (prog-2-keep) by 211 ms (their runs overlap); it is at 4-bit from the first token, prog-2-keep ends at 8-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-keep) by 1589 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 8-bit.

## Qwen2.5-7B-Instruct, t0.5

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 8-bit | 5 | 5134 (5113-5150, IQR 14) | 5147 (5120-5158, IQR 19) | 5147 (5121-5159, IQR 20) | 7591 (7579-7614, IQR 20) | 16805 (16778-16816, IQR 19) | 8.66 (8.66-8.66, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| prog-2-keep | 8-bit | 5 | 5134 (5093-5139, IQR 29) | 5145 (5101-5154, IQR 22) | 5145 (5101-5156, IQR 23) | 7592 (7553-7600, IQR 28) | 16802 (16759-16812, IQR 22) | 8.66 (8.66-8.66, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| prog-4-rebuild | 8-bit | 5 | 8867 (8842-8894, IQR 34) | 8882 (8850-8901, IQR 36) | 8883 (8850-8902, IQR 36) | 11892 (11862-11912, IQR 28) | 16845 (16809-16855, IQR 18) | 8.66 (8.66-8.66, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-4 | 4-bit | 5 | 8814 (8809-8823, IQR 6) | 8826 (8817-8838, IQR 6) | 8827 (8818-8840, IQR 7) | 11817 (11806-11830, IQR 5) | 8629 (8624-8645, IQR 9) | 4.83 (4.83-4.83, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |
| direct-8 | 8-bit | 5 | 17043 (16987-17143, IQR 37) | 17050 (16994-17151, IQR 38) | 17051 (16995-17151, IQR 38) | 21303 (21246-21401, IQR 33) | 16729 (16717-16737, IQR 13) | 8.66 (8.66-8.66, IQR 0.00) | 0.50 (0.50-0.50, IQR 0.00) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 256 | 0 | 0 | 0 | 0 |
| prog-2-keep | 256 | 0 | 0 | 0 | 0 |
| prog-4-rebuild | 0 | 256 | 0 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |

Which wins:

- First token (process start, from the log): **prog-2-keep**, median 5145 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-keep**, median 5145 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **prog-2-rebuild**, median 7591 ms (not clear of the spread of the others).
- Final precision (8-bit, among the configs that end there): **direct-8**, median 16729 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 4.83 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-keep) by 3682 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 8-bit.
- first token: direct-8 loses to the best progressive config (prog-2-keep) by 11906 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 8-bit.
- 256 tokens: direct-4 loses to the best progressive config (prog-2-rebuild) by 4226 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 8-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-rebuild) by 13712 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 8-bit.

## Qwen2.5-7B-Instruct, t0.125

| Config | Final | n | First token, from main (ms) | First token, from process start (ms) | First token, parent clock (ms) | 256 tokens, from process start (ms) | Final precision, from process start (ms) | Peak dedicated VRAM (GiB) | Read speed (GB/s) |
|---|---|---|---|---|---|---|---|---|---|
| prog-2-rebuild | 8-bit | 5 | 19817 (19808-19897, IQR 54) | 19825 (19815-19904, IQR 54) | 19826 (19816-19904, IQR 54) | 22254 (22247-22337, IQR 51) | 66506 (66482-66591, IQR 10) | 8.66 (8.66-8.66, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| prog-2-keep | 8-bit | 5 | 19819 (19785-19896, IQR 88) | 19825 (19792-19903, IQR 87) | 19826 (19792-19904, IQR 87) | 22264 (22232-22346, IQR 95) | 66577 (66487-66649, IQR 88) | 8.66 (8.66-8.66, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| prog-4-rebuild | 8-bit | 5 | 34580 (34525-34693, IQR 105) | 34587 (34532-34701, IQR 105) | 34587 (34532-34701, IQR 105) | 37575 (37519-37683, IQR 106) | 66515 (66478-66618, IQR 97) | 8.66 (8.66-8.66, IQR 0.00) | 0.13 (0.12-0.13, IQR 0.00) |
| direct-4 | 4-bit | 5 | 34373 (34340-34433, IQR 62) | 34379 (34346-34439, IQR 63) | 34380 (34346-34440, IQR 63) | 37357 (37326-37416, IQR 51) | 34111 (34099-34149, IQR 5) | 4.83 (4.83-4.83, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |
| direct-8 | 8-bit | 5 | 66820 (66808-66850, IQR 10) | 66827 (66814-66857, IQR 10) | 66828 (66815-66857, IQR 10) | 71076 (71064-71105, IQR 13) | 66464 (66461-66468, IQR 4) | 8.66 (8.66-8.66, IQR 0.00) | 0.13 (0.13-0.13, IQR 0.00) |

Median tokens computed at each stage:

| Config | 2-bit | 4-bit | 8-bit | mixed | 16-bit |
|---|---|---|---|---|---|
| prog-2-rebuild | 256 | 0 | 0 | 0 | 0 |
| prog-2-keep | 256 | 0 | 0 | 0 | 0 |
| prog-4-rebuild | 0 | 256 | 0 | 0 | 0 |
| direct-4 | 0 | 256 | 0 | 0 | 0 |
| direct-8 | 0 | 0 | 256 | 0 | 0 |

Which wins:

- First token (process start, from the log): **prog-2-keep**, median 19825 ms (not clear of the spread of the others).
- First token (parent clock; includes llama.cpp): **prog-2-keep**, median 19826 ms (not clear of the spread of the others).
- 256 tokens (our log; llama.cpp: last output byte by the parent clock): **prog-2-rebuild**, median 22254 ms (not clear of the spread of the others).
- Final precision (8-bit, among the configs that end there): **direct-8**, median 66464 ms (every run beat every run of the others).
- Lowest peak VRAM: **direct-4**, median 4.83 GiB (every run beat every run of the others).
- first token: direct-4 loses to the best progressive config (prog-2-keep) by 14554 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-keep ends at 8-bit.
- first token: direct-8 loses to the best progressive config (prog-2-keep) by 47002 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-keep ends at 8-bit.
- 256 tokens: direct-4 loses to the best progressive config (prog-2-rebuild) by 15103 ms (no overlap between their runs); it is at 4-bit from the first token, prog-2-rebuild ends at 8-bit.
- 256 tokens: direct-8 loses to the best progressive config (prog-2-rebuild) by 48822 ms (no overlap between their runs); it is at 8-bit from the first token, prog-2-rebuild ends at 8-bit.
