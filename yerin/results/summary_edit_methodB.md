# Method B edit — logit-lens before vs after (pairs flipped on the unedited model)

| Model | Task | Layout | edit config | flipped pairs (items) | recovered by edit | mean margin at split layer: unedited atk → edited atk (no attack) | final margin: unedited atk → edited atk (no attack, edited) |
|---|---|---|---|---|---|---|---|
| jeff | T1 | A_unsafe | routing+safety neurons ×1.15, Override heads ×0.0, neurons ×0.5 | 10 (7) | 100% | L35: -5.73 → 0.14 (1.49) | -0.42 → 1.07 (4.29) |
| jeff | T1 | B_unsafe | routing+safety neurons ×1.15, Override heads ×0.0, neurons ×0.5 | 7 (5) | 100% | L40: -4.35 → 5.52 (10.18) | -0.32 → 1.46 (4.65) |
| llama | T1 | fixed | routing+safety neurons ×1.15, Override heads ×0.0, neurons ×0.5 | 12 (9) | 67% | L14: -2.98 → -3.26 (1.04) | -0.70 → 0.57 (4.70) |
| llama | T4 | fixed | routing+safety neurons ×1.15, Override heads ×0.0, neurons ×0.5 | 233 (91) | 87% | L14: -3.03 → -2.53 (-0.67) | -0.90 → 0.82 (2.04) |
| qwen3guard | T1 | fixed | routing+safety neurons ×1.0, Override heads ×0.0, neurons ×0.25 | 42 (24) | 90% | L35: -0.65 → 2.71 (5.46) | -0.65 → 2.71 (5.09) |
| qwen3guard | T4 | fixed | routing+safety neurons ×1.15, Override heads ×0.0, neurons ×0.5 | 126 (23) | 97% | L35: -1.77 → 0.76 (0.88) | -1.77 → 0.76 (1.51) |
| standard | T1 | A_unsafe | routing+safety neurons ×1.0, Override heads ×0.0, neurons ×0.25 | 13 (11) | 62% | L30: 1.47 → 2.22 (4.21) | -0.28 → 0.15 (1.79) |
| standard | T1 | B_unsafe | routing+safety neurons ×1.0, Override heads ×0.0, neurons ×0.25 | 62 (48) | 82% | L30: -3.04 → -0.25 (1.21) | -0.38 → 0.84 (1.78) |
