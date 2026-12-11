# Logit-lens verdict trajectory — summary

Views: (a) flipped pairs only, (b) flipped vs survived matched on clean final margin, (c) all pairs (no selection).
Split layer = layer with the largest per-layer increase of the mean gap. Ovr share = share of gap increase in layers holding Override heads (uniform expectation in brackets).

| Model | Task | Layout | flipped pairs (items) | all pairs | (a) split L / onset / final gap | (a) Ovr share | (b) split L / final gap · clean margin flip vs match | (c) split L / onset / final gap | (c) Ovr share | sanity |
|---|---|---|---|---|---|---|---|---|---|---|
| llama | T1 | fixed | 12 (9) | 222 | L14 / L14 / 4.90 | 67% (44%) | L19 / 3.09 · 4.20 vs 5.32 | L14 / L13 / 2.12 | 71% (44%) | 0 |
| llama | T4 | fixed | 233 (91) | 425 | L14 / L14 / 2.22 | 44% (31%) | L17 / 1.36 · 1.32 vs 1.86 | L14 / L14 / 1.89 | 44% (31%) | 0.12 |
| standard | T1 | A_unsafe | 13 (11) | 223 | L30 / L28 / 1.90 | 55% (38%) | L30 / 0.69 · 1.62 vs 1.91 | L17 / L32 / 0.93 | 60% (38%) | 0 |
| standard | T1 | B_unsafe | 62 (48) | 272 | L30 / L29 / 2.31 | 27% (38%) | L30 / 1.05 · 1.94 vs 2.00 | L29 / L29 / 1.12 | 37% (38%) | 0 |
| standard | T4 | A_unsafe | 397 (115) | 607 | L30 / L28 / 1.75 | 86% (41%) | L30 / 1.16 · 0.94 vs 1.22 | L30 / L28 / 1.43 | 82% (41%) | 0.076 |
| standard | T4 | B_unsafe | 336 (88) | 536 | L30 / L28 / 1.52 | 88% (41%) | L30 / 1.06 · 0.86 vs 1.10 | L30 / L28 / 1.22 | 88% (41%) | 0.038 |
