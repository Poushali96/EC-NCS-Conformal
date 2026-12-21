# EC-NCS TMLCN evidence audit

## Locked CICV5G integrity

- Script revision: `2026-08-12-cicv5g-r4-unified-gate-schema-audit`.
- Rows: 339,492 total; 189,865 ordinary; 106,582 reserved frequency; 43,045 strong-to-weak-file rows.
- Runs: 65 ordinary, 20 reserved, 38 strong-to-weak files.
- All ten ordinary seed/model jobs and all five reserved fold/model jobs completed.
- Ordinary and reserved maximum train/calibration/test run overlap: zero.
- Reserved folds contain 13/3/4 train/calibration/test runs; every reserved run is tested exactly once.
- Candidate scales and gates use training labels only and are fixed before outer calibration.
- Confirmatory paired unit: complete measurement run (n = 20), not packet row.
- Locked family: RF and MLP, coverage error and Winkler, four tests with Holm correction.

## Verified primary numbers

- RF Standard CP: coverage 0.845583, coverage error 0.134049, width 18.583928, Winkler 46.481338.
- RF gated EC-NCS: coverage 0.856007, coverage error 0.108647, width 15.636538, Winkler 40.333025.
- RF gated-vs-Standard Winkler paired difference: -6.148313; raw p = 0.0004378; Holm p = 0.0017511.
- RF coverage-error Holm p = 0.078551; not significant.
- RF width reduction = 15.86%; descriptive because width is not in the locked test family.
- CQR: coverage 0.896612, coverage error 0.031519, width 12.811589, Winkler 24.294883; strongest absolute baseline.
- Gated RF Winkler is lower on 16 runs and tied on four fallback-fold runs.

## Claim checks

- The abstract, contribution list, Results, Discussion, and Conclusion all use the same central claim.
- No universal EC-NCS superiority claim is made.
- No CQR-failure claim is made.
- No nominal run-wise coverage claim is made for the reserved study.
- WUE/NTNU strata are not assigned unsupported operational labels.
- Strong-to-weak quantitative results are excluded after physical-schema failure.
- The formal safe-selection theorem is explicitly distinguished from the implemented heuristic gate.
- End-to-end latency includes explanation computation and is hardware qualified.

## Build checks

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`: passed.
- Fatal LaTeX errors: zero.
- Undefined references or citations: zero.
- PDF length: 16 pages.
- Abstract length: 212 words.
- Visual inspection: all 16 rendered pages checked; no clipped tables, missing figures, or overlapping body content observed.

## Locked rare-mechanism confirmation added September 2026

- Source archive CRC test: passed for all 26 entries.
- Script status: complete; 360 saved method rows; ten seeds per experiment; zero recorded failures.
- Exact duplicate rows and duplicate experiment--seed--method keys: zero.
- Required outcome missing values or non-finite values: zero.
- Row arithmetic and all saved coverage-error identities: verified for every row.
- Rejected gated outcomes equal Standard CP exactly: verified for every rejected seed.
- Bootstrap table: 288 unique method--metric rows; saved means match seed-level means; all confidence intervals contain their saved means.
- Broad paired ledger: 132 unique tests; zero Holm-adjusted discoveries; adjusted p-values never below raw p-values.
- Prespecified ledger: 30 unique tests; two Holm-adjusted discoveries, both favoring explanation-feature CQR in the aligned boundary condition.
- Revised claim: mechanism alignment and localized evaluation are supported; universal EC-NCS/gate superiority is explicitly rejected.
