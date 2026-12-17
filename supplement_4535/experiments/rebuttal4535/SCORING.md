# Free-answer scoring for submission 4535

Run from the project root with Python and NumPy.

```powershell
python -B experiments/rebuttal4535/test_score_qa.py --archives
python -B experiments/rebuttal4535/score_qa.py --pages pages.jsonl --runs reader_a.jsonl reader_b.jsonl --out scores
```

Pass additional page files after `--pages` if needed. Each page provides `cohort`, `page`, `url`, `group`, `question`, `statement` and `aliases`. For original expansion files without a cohort field, `--default-cohort NAME` supplies that field. Each run provides `model`, `cohort`, `page` and an `answers` object mapping method names to generated strings. The scorer reads no model weights. Keep statements and aliases out of the free-answer prompt.

## Reading the scores

**Primary outcome.** An answer receives one lexical hit if it contains a whole occurrence of at least one alias in each required group and does not abstain. A multi-part answer may mention the parts in any order. The scorer removes bracketed evidence tags, applies Unicode NFKC and case folding, and collapses whitespace. Word boundaries and number checks exclude incidental hits such as 9 inside 19, a decimal or a citation. Punctuation in the supplied aliases otherwise matters. An abstention earns zero, including an empty or tag-only answer, “INSUFFICIENT EVIDENCE” or a recognized refusal phrase. The phrase detector is heuristic. Inspect individual outputs to resolve suspected false positives.

**Limitations.** A lexical hit may occur in a negation, a list of competing answers or a copied passage. A correct paraphrase, spelling variant or date format may miss the alias set. These results measure answer-string recovery. They do not establish semantic correctness, citation validity, or a human judgment of evidence importance. The archived Wikipedia labels came from a post-hoc source-anchor audit. The official-source aliases were fixed before the original model runs.

**Diagnostics.** `strict_equal` compares the raw output to the complete fixed statement, including case, punctuation and spaces. `equal_after_tag_strip` repeats the historical check after stripping valid tags [EV-1] through [EV-6], closing whitespace before punctuation, and normalizing case and spacing. The short-answer diagnostics `em` and `f1` tokenize the generated answer after tag removal, retaining letters, digits and internal decimal separators. They compare against the best concatenation of one alias per group in the supplied group order. EM requires an identical token sequence. F1 counts the multiset intersection, with denominator equal to the combined token count and numerator twice the overlap. Extra prose can depress both. F1 ignores order. Abstentions receive zero on both short-answer metrics.

## Output files

- `by_page.csv` retains raw answers, aliases, matches and all scores. `alias_present` includes matches in discounted refusals. `alias_hit` applies the abstention rule.
- `summary.csv` gives equal-page means for each reader, cohort and method. A blank group denotes the entire cohort. Named groups are descriptive subsets. The columns `n_expected` and `n_pages` distinguish the intended denominator from available runs.
- `paired.csv` compares each method to available full or empty controls and pairwise selection to alternatives with the same final numeric suffix. Each comparison uses only pages with both strings. The two rates use this common denominator. Differences run from method minus control, with rates on 0–1 and differences on a 100-point scale. Wins, losses and ties refer to the alias-hit indicator. Positive abstention differences mean more refusals.
- `audit.json` records hashes, job counts, unobserved pages and partially observed methods. Omit unavailable methods. A supplied empty string represents a genuine empty output and scores zero. Duplicate jobs with the same reader, cohort and page, duplicate JSON keys, or repeated URLs within one cohort raise errors.

For each comparison, draw 20,000 paired resamples of pages with replacement, seed 20261008, and take the 2.5th and 97.5th percentiles of the mean page differences. Intervals are pointwise. Readers sharing pages stay separate. An interval for one page is left blank. Constant observed differences give degenerate bootstrap intervals. These intervals condition on the completed generations and the observed page set. They do not account for training-split, decoding or selector-seed variation. Missing jobs can bias complete-case comparisons. Check coverage before reporting results.

## Historical regression

The optional archive test reads `answer_generation` from the all-present transfer state of seven validated JSONL archives under `results/www`. It verifies the file hashes, loads the 12 Wikipedia groups from `experiments/www/source_anchor_labels.json` and the 24 official groups from the hashed `data/www_multisite_v1` block files. It compares every result to the existing 108-row audit. Five readers on Wikipedia and two on official pages supplied 108 outputs on 36 pages. The independent check reproduced 0 verbatim matches, 30 cleaned statement matches, and 104 lexical hits (57/60 Wikipedia, 47/48 official). These full-context checks do not measure changes after selection. Keep them separate from the new generation experiment.
