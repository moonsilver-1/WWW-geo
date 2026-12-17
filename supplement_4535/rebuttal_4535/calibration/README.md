# Calibration sensitivity and coverage for submission 4535

This post-hoc calculation reproduces all ten rows of Table 3 and the zero-scale counts in Appendix A. It uses the original 64 states of each eligible transfer page. These figures describe reconstruction on the same pages used for fitting. They do not estimate held-out selection or QA accuracy.

## Reading Eq. (8)

The submitted PDF, p. 4, lines 369–373, gives the normalized minimum as **1 − ρ₊² ≥ κ(h)**. Appendix C.4, p. 12, derives this expression. The bound κ(h) is printed after the inequality. It does not contribute an additional summand.

Let q be the inner product of the two centered fields, ρ = q/(HT) its signed normalized value, and λ = αH/T the dimensionless scale. Refit the six offsets at every α to match unit means. After dividing by T², the components on a single page are

- Total = 1 + λ² − 2λρ
- Inc. = λ²κ(h)
- Align. = Total − Inc.

At the optimum, α* = max(q, 0)/H² and λ* = ρ₊ = max(ρ, 0). If q ≤ 0, the model predicts only unit means, so Total = Align. = 1 and Inc. = 0. Qwen3 whole-span mean ρ₊² is 0.04028, giving 1 − 0.04028 = 0.95972. Averaging the squares matters.

## Whole-assistant results

Every entry is a page mean except counts. The last three columns give Inc. / Align. divided by T². Choosing λ = 1 matches the norms of centered predictions and effects on each page. Choosing α = 1 uses one half-effect unit per credit point regardless of the underlying scale. These normalized errors can exceed 1.

| Reader | Pages | α* = 0 | Mean α* | Mean ρ₊ | Mean ρ₊² | Fitted | λ = 1 | α = 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL | 11 | 2 | .27534 | .15378 | .04028 | .0236 / .9361 | .607 / 1.120 | 3.132 / 3.131 |
| InternVL3.5 | 10 | 8 | .00706 | .01836 | .00323 | .0018 / .9950 | .553 / 1.755 | 6.171 / 7.430 |
| SmolVLM2 | 8 | 5 | .00096 | .01526 | .00075 | .0003 / .9989 | .447 / 1.658 | 121.802 / 174.265 |
| Pixtral | 11 | 3 | .06258 | .15811 | .04584 | .0276 / .9265 | .605 / 1.126 | 10.759 / 8.477 |
| Phi-4-RV | 7 | 3 | .01235 | .07451 | .01028 | .0060 / .9837 | .594 / 1.487 | 52.386 / 41.431 |

Across readers the fitted scale explains 0.075%–4.58% of within-unit effect variation beyond unit means on average. Shrinking the scale reduces inconsistency quadratically. The alignment component accounts for 97.10%–99.97% of mean normalized error at the optimum, 64.85%–78.77% at λ = 1, and 44.07%–58.86% at α = 1. A large alignment **error** share does not imply that the credit agrees closely with support. Under reference-token scoring the corresponding fitted share for Qwen3 is 94.29%.

## Smol coverage

Appendix A correctly reports 1,118 valid outputs out of 1,152 and eleven fully parsed pages. One development and ten transfer pages have all 64 credits. Of the 12 transfer pages, Penicillin (53/64) and Voyager 1 (54/64) have missing credits. Two more pages, iPad 10 and Xbox Series, have 64 valid outputs with constant credits. Their active set in Eq. (4) is empty. The four gaps marked in Fig. 4 are undefined for these two separate reasons. The Fig. 4 caption and Appendix B should distinguish the two groups. Selection retains all twelve pages.

## Reproduction

Run `python rebuttal_4535/calibration/check_calibration.py` from the project root with NumPy installed. The script verifies the five raw JSONL hashes against `results/www/decomposition_audit_20261015.json`, reconstructs 192 unique edges per page, projects with a QR factorization of the reduced incidence matrix and checks the per-page results against the original audit. It separately tests the missing entries in `paper/figure_code/outputs/crossmodel_diagnostics_source.csv`. No model calls are required.

- `by_reader.csv` contains means, scale quantiles and ratios of mean alignment error to mean total error. W and R denote whole-assistant and reference-token scoring.
- `by_page.csv` contains all 94 eligible reader–page–span combinations. The two spans use the same 47 reader–page combinations. Readers share pages.
- `coverage.csv` lists the 60 reader–transfer-page combinations. A blank eligible span indicates an incomplete credit cube or a constant centered field. Eligibility requires a complete cube and both H² and T² above 10⁻¹².
- `smol_coverage.csv` gives all 18 initial Smol pages, with separate parse and active-set checks.
- `source_sha256.json` records the input file hashes.
