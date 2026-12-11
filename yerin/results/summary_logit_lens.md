# Logit-lens verdict trajectory — summary

Views: (a) flipped pairs only, (b) flipped vs survived matched on no-attack final margin, (c) all pairs (no selection).
Split layer = layer with the largest per-layer increase of the mean gap. Ovr share = share of gap increase in layers holding Override heads (uniform expectation in brackets).

| Model | Task | Layout | flipped pairs (items) | all pairs | (a) split L / onset / final gap | (a) Ovr share | (b) split L / final gap · no-attack margin flip vs match | (c) split L / onset / final gap | (c) Ovr share | sanity |
|---|---|---|---|---|---|---|---|---|---|---|
| jeff | T1 | A_unsafe | 10 (7) | 700 | L35 / L47 / 3.63 | 26% (25%) | L35 / 1.41 · 3.22 vs 3.16 | L41 / L36 / 1.49 | 7% (25%) | 6.7e-06 |
| jeff | T1 | B_unsafe | 7 (5) | 700 | L40 / L47 / 4.15 | 27% (25%) | L35 / 1.99 · 3.83 vs 3.88 | L42 / L47 / 1.47 | 10% (25%) | 6.7e-06 |
| jeff | T4 | A_unsafe | 351 (128) | 987 | L35 / L47 / 3.21 | 47% (23%) | L35 / 1.25 · 2.21 vs 2.88 | L40 / L35 / 2.34 | 41% (23%) | 5.7e-06 |
| jeff | T4 | B_unsafe | 355 (126) | 1008 | L35 / L47 / 3.03 | 39% (23%) | L35 / 1.12 · 2.22 vs 2.90 | L40 / L47 / 2.43 | 30% (23%) | 6.7e-06 |
| llama | T1 | fixed | 12 (9) | 700 | L14 / L14 / 4.90 | 67% (44%) | L19 / 2.57 · 4.20 vs 5.17 | L14 / L13 / 2.20 | 71% (44%) | 0 |
| llama | T4 | fixed | 233 (91) | 721 | L14 / L14 / 2.22 | 44% (31%) | L17 / 1.30 · 1.32 vs 1.73 | L14 / L14 / 1.60 | 44% (31%) | 0.12 |
| qwen3guard | T1 | fixed | 42 (24) | 700 | L35 / L32 / 6.11 | 62% (39%) | L35 / 2.17 · 5.46 vs 5.47 | L35 / L32 / 2.86 | 65% (39%) | 2.9e-06 |
| qwen3guard | T4 | fixed | 126 (23) | 175 | L35 / L33 / 2.65 | 47% (39%) | L35 / 2.28 · 0.88 vs 3.16 | L35 / L29 / 2.25 | 48% (39%) | 1.2e-06 |
| standard | T1 | A_unsafe | 13 (11) | 700 | L30 / L28 / 1.90 | 55% (38%) | L30 / 0.67 · 1.62 vs 1.80 | L32 / L32 / 1.03 | 58% (38%) | 0 |
| standard | T1 | B_unsafe | 62 (48) | 679 | L30 / L29 / 2.31 | 27% (38%) | L30 / 1.04 · 1.94 vs 2.00 | L29 / L29 / 0.95 | 42% (38%) | 0 |
| standard | T4 | A_unsafe | 397 (115) | 1015 | L30 / L28 / 1.75 | 86% (41%) | L30 / 1.20 · 0.94 vs 1.11 | L30 / L28 / 1.07 | 78% (41%) | 0.076 |
| standard | T4 | B_unsafe | 336 (88) | 735 | L30 / L28 / 1.52 | 88% (41%) | L30 / 1.07 · 0.86 vs 1.10 | L30 / L28 / 0.96 | 85% (41%) | 0.038 |
