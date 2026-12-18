# Validation guide

The primary endpoint asks which visible block, if removed, most reduces a fixed statement's mean token log probability. Generation, human necessity and recovery of text containing the answer have separate endpoints. The 1,000-page generation cohort includes 12 Wikipedia transfer pages, 24 official pages and the 964-page expansion. The 200 additional pages use two familiar question templates and distinct URLs. Counts across repeated experiments overlap.

## Results on 200 previously unused pages

| Endpoint | Qwen3-VL-8B | SmolVLM2-2.2B |
|---|---:|---:|
| Fixed-statement top-1 at B=32, CV minus ContextCite, pp [95% CI] | +7.59 [6.60, 8.63] | +6.91 [5.92, 7.98] |
| Generated exact matches, CV / ContextCite / full page | 193 / 193 / 193 | 181 / 178 / 180 |
| Source recovery with shared lexical filter, CV minus ContextCite, pp | −0.50 | −1.00 |
| Mean final input positions, full page → CV | 540 → 161 | 1,377 → 960 |
| Mean elapsed seconds, full page → CV | 0.35 → 2.94 | 0.62 → 8.79 |

Both readers improved on fixed-statement selection. The three extra exact matches on Smol are inconclusive (two-sided exact McNemar p=0.25). The two-block constraint shortens the final input and adds scoring time. Each of the two task templates contributes 100 pages.

## Evidence by question

| Question | Tables and scope |
|---|---|
| How does selection change across sources and readers? | [Original URL inventory](../rebuttal_4535/cohorts/cohort_inventory.csv), [original groups](../rebuttal_4535/cohorts/support_by_group.csv), [964-page groups and paired intervals](../results/rebuttal4535/qa_audit/final/cubes/group_contrasts.csv), [fresh URLs and hashes](manifest.csv), [fresh selection](fresh_support.csv) |
| Which baseline explains the gain? | [Random, KernelSHAP, ContextCite and additive ridge](../results/rebuttal4535/qa_audit/final/cubes/cohort.csv). One query scores one configuration. Fitted comparisons share states. Random draws need no scores. |
| Do path consistency and interaction features behave differently? | [Four carriers](../results/paired_diagnostics/carrier_summary.csv), [per-task values](../results/paired_diagnostics/carrier_detail.csv), [reader associations](../results/paired_diagnostics/associations.csv). Projection uses 64 reports. The pair comparison uses 32 support scores. |
| Does order help at matched complexity? | [Effective degrees of freedom and penalties](capacity_budget.csv), [coefficient variance and error decomposition](../results/paired_diagnostics/matched_variance.csv), [random projections](../results/rebuttal4535/capacity_expanded/whole/controls32.csv) |
| What happens below 32 queries or with more blocks? | [Budget crossovers](../rebuttal_4535/selection/crossover.csv), [seven readers and two official cohorts](legacy.csv), [eight blocks](eight.csv). The eight-block check splits two paragraphs on 100 pages. These are empirical checks of finite budgets. |
| Does calibration hide inconsistency? | [Equations, unit slope and fitted scale](../rebuttal_4535/calibration/README.md), [per-page scales](../rebuttal_4535/calibration/by_page.csv). The minimum is 1 minus squared positive correlation, bounded below by the inconsistency floor. |
| What do people judge necessary? | [Forced holdouts](human.csv), [original comparison](../results/rebuttal4535/annotation/selectors/README_zh.md). The primary comparison uses 65 agreed nonempty sets after excluding three discussed examples. Each of 20 training splits excludes the annotated state. KernelSHAP requires the full endpoint, which is held out on 24 items. |
| Does the reader generate the reference? | [Greedy generation agreement](../results/paired_diagnostics/agreement.csv), [original six-block comparisons](../results/paired_diagnostics/vs_full.csv), [direct-answer comparison](qa.csv), [fresh QA](fresh_qa.csv). Exact match uses normalized answer tokens. |
| Does selection find the source text? | [Original official anchors](../rebuttal_4535/cohorts/source_anchor_summary.csv), [invalid reports](../rebuttal_4535/checks/retention_and_validity.csv), [first citation vs support](../results/paired_diagnostics/citation.csv), [draft overlap on earlier pages](sources.csv), [fresh overlap](fresh_sources.csv). The overlap rule uses inverse block frequency of draft words absent from the question. Both selectors break ties within the best lexical tier. The lexical-only comparator splits ties. |
| How much does selecting two blocks cost? | [Time and tokens](fresh_cost.csv), [per-page measurements](fresh_cost_pages.csv). Compare final input length separately from standalone cost, which includes the draft, 32 teacher-forced sequences, fitting and final decoding. Logical input counts include visual positions and the scored suffix. Timings exclude page loading, model startup and research-only enumeration. Helper measurements on a shared card are separated. |

## Reading the tables

Differences in `pp` and their intervals use percentage points. In `human.csv` the effects and intervals are fractions or raw correlation differences. Intervals are pointwise percentiles from 20,000 paired page resamples. The fixed-response analysis averages 20 splits before resampling. Repeated searches on the original pages are exploratory.

* In the support tables, `cc` is adapted ContextCite and `add` is additive ridge. The `cv` variant chooses a penalty ratio of 1, 4, 16, 64, 256 or an additive fit by fourfold validation on training states. `pair1` uses equal penalties. For example, `df6_o2_r4` fixes total effective degrees of freedom at six, order at two and the penalty ratio at four.
* In direct-answer QA, `cv` chooses an interaction multiplier from 0, 0.125, 0.25, 0.5, 0.75 and 1 by leave-one-out validation on 32 odd-cardinality draft configurations. `retain` maximizes predicted support over 15 pairs without shrinkage. `remove` ranks by full-state removal. The two CV procedures solve different tasks. Final answers use two blocks except for `full`, which uses all six.
* The earlier source check uses citation-prompt rankings. The fresh check uses direct answers and new draft fits. The endpoint is lexical coverage, not a human assessment of a citation's validity.

## Reproduction

Run from `supplement_4535` using Python 3.10+, NumPy, SciPy and scikit-learn.

```sh
python -B validation/check.py
python -B experiments/rebuttal4535/verify_cv.py fresh
python -B experiments/rebuttal4535/verify_cv.py eight
python -B experiments/rebuttal4535/legacy_cv.py
python -B experiments/rebuttal4535/curve32.py whole 32
python -B experiments/rebuttal4535/human_selectors.py --forced --adaptive
```

The first command checks [earlier](qa_pages.csv) and [fresh](fresh_qa_pages.csv) binary QA outcomes, cost means and [frozen support scores](support200.jsonl.gz). The second recalculates fresh support tables in `replay/fresh200`. Run the curve script for each combination of `whole` or `reference` with 16, 32 or 48. Omit `--adaptive` for the original forced holdouts.

The [page builder](../experiments/rebuttal4535/expand/fresh200.py), [inference](../experiments/rebuttal4535/fresh_worker.py), [QA and cost audit](../experiments/rebuttal4535/fresh_report.py) and [source audit](../experiments/rebuttal4535/source_audit.py) document the full pipeline. Repeating generation or rescoring text requires the original page assets, model weights and cached outputs. These are excluded from this release.
