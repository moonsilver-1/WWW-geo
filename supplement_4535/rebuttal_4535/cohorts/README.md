# Transfer cohorts and free-answer checks

Run `python rebuttal_4535/cohorts/check_cohorts.py` from the project root with NumPy. The script reads the local archives and writes its outputs beside itself. It performs no model calls. `input_hashes.json` records the source digests. The tables below combine checks of submitted numbers and exploratory analyses of archived runs.

## Cohort inventory

`cohort_inventory.csv` contains 42 unique source URLs and 42 distinct question strings after case and spacing normalization. The six development URLs follow the REST path in `src/evidence_state/realweb_fetch.py`. Their questions and statements come from Qwen3's main archive. Development and transfer serve different roles. The 12 Wikipedia transfer pages and 24 official pages provide 36 transfer inputs before repeating across readers.

The Wikipedia pilot and extension each cover technology, products and health, with two development and four transfer pages per topic. The protocol at `results/realweb_extension/protocol.md` records the curated selection of paragraphs, an image and a caption or page label. The official cohort uses eight pages per joint publisher/topic group, with four source text spans, an image and a heading. Its recorded seed, aliases and repeated entities appear in `data/www_multisite_v1/manifest.json` and the associated block files. Neither cohort is a random sample of the Web. The official site and topic effects cannot be separated.

Four official pages revisit an entity from Wikipedia, each with a different question. They cover iPad 10, iPhone 15, Webb and Perseverance/Mars 2020. The diabetes page also relates to the insulin topic. Excluding the four repeated entities leaves 20 official URLs, with whole-span gains of 9.94 pp for Qwen3 and 5.48 pp for Smol. That exclusion does not remove every related topic.

## Support selection

`support_by_group.csv` aggregates existing test scores for B = 32. A_j denotes the whole assistant span and A_reference denotes statement tokens only. Each of the 20 seeds receives equal weight within a page. We bootstrap paired page differences with 20,000 resamples and seed 20261008, taking the 2.5th and 97.5th percentiles. The code verifies all seven Table 1 gains and all four Table 2 gains and intervals after rounding. Group intervals are exploratory and pointwise. Group sizes of four or eight make the endpoints sensitive to individual pages.

| Whole assistant, gain over adapted ContextCite in pp | Qwen3 | Smol |
|---|---:|---:|
| Apple, 8 pages | 21.30 [11.32, 33.30] | 6.38 [2.91, 11.44] |
| NASA, 8 pages | 8.78 [0.09, 17.48] | 7.29 [3.12, 12.25] |
| NIH/NIDDK, 8 pages | 4.77 [−0.98, 13.25] | 5.22 [0.30, 10.46] |
| All 24 | 11.62 [5.89, 17.85] | 6.30 [3.67, 9.15] |

For reported credit, `coverage` is page-averaged valid coverage on support-eligible states. `reported_valid_only` divides each run's zero-coded score by coverage, dropping runs with no valid decisions before averaging within pages. `valid_seeds` counts the included page–seed pairs. Smol's whole-span accuracy changes from .324 to .335 on Wikipedia (240/240 runs) and from .256 to .347 on official pages (474/480 runs). Invalid reports can depress comparisons of reported credit across readers. The two fitted methods in the gain calculation both use complete support data.

## Free answers at full evidence

`generation_checks.csv` lists every included answer. `generation_summary.csv` groups the checks by reader. The five later readers each have 12 Wikipedia transfer answers. Qwen3 and Smol also have 24 official answers each. All 108 distinct reader–page combinations are complete. The two original transfer archives lack free-answer records. We exclude development, slot permutations and blur variants.

The experimental runner and archived versions call generation with `do_sample=False` and up to 200 generated tokens. Only the all-present state stores `answer_generation` from the question and blocks without the supplied statement. The field `gen` stores an attribution response. Main Qwen3 and InternVL3.5 Wikipedia manifests lack runner hashes. The remaining five archives have matching runner digests. Raw and budget digests for all seven archives match their validation records.

Across the 108 decoded responses, 0 match the entire fixed statement verbatim and 30 match after removing valid evidence tags, normalizing case and spacing, and closing spaces before punctuation. A separate post-hoc comparison finds the archived answer aliases in 104 responses (57/60 Wikipedia and 47/48 official). It applies case-folded NFKC normalization, whitespace normalization and word boundaries, requiring at least one variant in each group. The official aliases were frozen before inference. Wikipedia aliases were defined for a post-hoc source-text audit. No aliases were derived here from generated answers.

For example, Qwen3's Kepler answer is “2009 [EV-1]”, which contains the year and differs from the full reference sentence. Smol's Juno answer contains the target date alongside an invalid [EV-7] tag. Lexical checks can count incorrect or negated claims and can miss paraphrases. No test of post-selection QA, human agreement, citation validity or causal evidence follows from these counts.

## Do exact effects locate the answer text?

`source_anchor_summary.csv` and `source_anchor_pages.csv` use the official B = 32 test splits and the archived lexical criterion. A present answer-bearing text unit makes the state eligible, including singleton and non-positive-effect cases. Eligibility averages 58.87% of test states. The support-selection denominator differs. For the new diagnostic we compute half the observed score drop upon deleting each present unit from the complete response cube, then average lexical hits over tied maxima within 1e-10. The exact rule can access held-out scores. It provides a diagnostic with no estimation error and has no budget constraint.

| Reader and span | Reported | Pairwise | ContextCite | Exact measured effect |
|---|---:|---:|---:|---:|
| Qwen3 whole | .843 | .533 | .492 | .533 |
| Qwen3 reference | .843 | .818 | .841 | .820 |
| Smol whole | .304 | .737 | .760 | .738 |
| Smol reference | .304 | .736 | .759 | .739 |

The Qwen3 whole-span pairwise difference from reported credit is −30.96 pp [−41.27, −20.73]. The difference from the exact rule is −0.003 pp [−1.73, 1.74]. The lexical shortfall persists when the response surface is known exactly. Changing the scored span matters for this reader. Similar aggregate means do not establish agreement on each decision. All four pairwise-minus-ContextCite intervals contain zero. Reported-credit coverage on this lexical denominator is 100% for Qwen3 and 71.29% for Smol, with invalid reports scored as misses.
