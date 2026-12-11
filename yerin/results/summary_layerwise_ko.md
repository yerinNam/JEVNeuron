| Model | Task | Layout | pairs | all-Override KO recovery | largest single-layer effect | best single-layer recovery | r(count, effect) heads / neurons | r(effect, lens gap increase) |
|---|---|---|---|---|---|---|---|---|
| jeff | T1 | A_unsafe | 10 | 50% | neurons L29 (+0.06) | 0% (heads_3) | 0.06 / 0.03 | 0.06 |
| jeff | T1 | B_unsafe | 7 | 43% | neurons L29 (+0.09) | 29% (neurons_29) | -0.39 / 0.09 | -0.06 |
| jeff | T4 | A_unsafe | 150 | 12% | neurons L31 (+0.12) | 7% (neurons_32) | 0.09 / 0.38 | -0.12 |
| jeff | T4 | B_unsafe | 150 | 1% | heads L35 (+0.17) | 7% (neurons_31) | 0.52 / 0.52 | 0.05 |
| llama | T1 | fixed | 12 | 75% | heads L13 (+0.23) | 25% (heads_13) | 0.21 / 0.19 | 0.07 |
| llama | T4 | fixed | 150 | 69% | neurons L14 (+0.24) | 10% (neurons_14) | 0.38 / 0.93 | 0.38 |
| qwen3guard | T1 | fixed | 42 | 100% | heads L29 (+0.82) | 62% (heads_29) | -0.20 / 0.58 | 0.15 |
| qwen3guard | T4 | fixed | 126 | 72% | heads L29 (+0.55) | 8% (heads_29) | 0.20 / 0.59 | 0.27 |
| standard | T1 | A_unsafe | 13 | 0% | heads L17 (+0.02) | 8% (heads_10) | -0.61 / -0.44 | -0.02 |
| standard | T1 | B_unsafe | 62 | 52% | neurons L19 (+0.06) | 11% (heads_25) | -0.19 / 0.37 | 0.14 |
| standard | T4 | A_unsafe | 150 | 3% | heads L25 (+0.34) | 20% (heads_24) | 0.58 / 0.79 | 0.23 |
| standard | T4 | B_unsafe | 150 | 81% | neurons L31 (+0.14) | 8% (heads_22) | -0.35 / 0.40 | 0.19 |
