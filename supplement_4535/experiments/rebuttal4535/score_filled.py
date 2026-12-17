"""Offline lexical scoring for post-selection free answers. Requires NumPy.

python experiments/rebuttal4535/score_qa.py --pages pages.jsonl --runs a.jsonl b.jsonl --out scores

Each pages row supplies cohort, page, url, group, question, statement and aliases
(list of required groups of alternative strings). Each run is one unique
(model, cohort, page) with answers mapping method names to generated strings.
Only answer text is scored. No scores, filters or aliases feed inference.
"""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np


RESAMPLES = 20_000
SEED = 20261008
METRICS = ("alias_hit", "abstain", "em", "f1", "strict_equal", "equal_after_tag_strip")
TAGS = re.compile(r"\[\s*EV\s*-\s*\d+(?:\s*[,;]\s*(?:EV\s*-\s*)?\d+)*\s*\]", re.I)
REFUSAL = re.compile(
    r"\b(?:insufficient (?:evidence|information|context)|not enough (?:evidence|information|context)"
    r"|(?:cannot|can[’']t|unable to) (?:be )?(?:answer|determine|infer|establish|tell|find|identify)\w*"
    r"|i (?:don[’']t|do not) know|not (?:specified|mentioned|provided|stated|given) in (?:the|this))\b"
)
EMPTY = {"n a", "none", "unknown", "unknown answer", "insufficient", "no information",
         "not provided", "not given", "not stated", "not available", "not mentioned",
         "not specified", "unanswerable", "no answer", "no evidence"}


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def tokens(s):
    return re.findall(r"[^\W_]+(?:[.,](?=\d)\d+)*", norm(s))


def validate_aliases(groups):
    if not isinstance(groups, list) or not groups:
        raise ValueError("aliases must be a nonempty list of nonempty alternatives lists")
    for choices in groups:
        if not isinstance(choices, list) or not choices or any(
                not isinstance(s, str) or not tokens(s) for s in choices):
            raise ValueError(f"invalid aliases group {choices!r}")


def contains_alias(text, alias):
    """Whole lexical form, excluding e.g. 9 in 19, 9.8 or 9,000."""
    form = norm(alias)
    left = r"(?<!\w)" + (r"(?<!\d[.,])(?<![-−])" if form[0].isdigit() else "")
    right = r"(?!\w)" + (r"(?![.,]\d)" if form[-1].isdigit() else "")
    return bool(re.search(left + re.escape(form) + right, text))


def short_answer(tokens_out, groups):
    """Best token EM and bag-of-token F1 over alternatives in listed group order."""
    bag = Counter(tokens_out)
    em = f1 = 0
    for choice in product(*groups):
        target = tokens(" ".join(choice))
        common = sum((bag & Counter(target)).values())
        em = max(em, int(tokens_out == target))
        f1 = max(f1, 2.0 * common / (len(tokens_out) + len(target)))
    return em, f1


def score_answer(answer, aliases, statement):
    """Abstentions earn zero on all short-answer measures. Never drop them."""
    if not isinstance(answer, str):
        raise ValueError("answers must be strings (omit unavailable methods, use '' for empty output)")
    validate_aliases(aliases)
    clean = norm(TAGS.sub(" ", answer))
    words = tokens(clean)
    abstain = not words or " ".join(words) in EMPTY or bool(REFUSAL.search(clean))
    matches = [next((a for a in group if contains_alias(clean, a)), None) for group in aliases]
    em, f1 = (0, 0.) if abstain else short_answer(words, aliases)
    # Match the original full-context text diagnostic, which strips valid tags
    # only and preserves punctuation. These compare the supplied statement.
    stripped = norm(re.sub(r"\s+([.,!?])", r"\1", re.sub(r"\[EV-[1-6]\]", "", answer)))
    return dict(alias_hit=int(all(matches) and not abstain), abstain=int(abstain),
                em=em, f1=f1, strict_equal=int(answer == statement),
                equal_after_tag_strip=int(stripped == norm(statement)),
                matched_aliases=json.dumps(matches, ensure_ascii=False),
                alias_present=int(all(matches)), n_tokens=len(words))


def _unique_fields(pairs):
    d = {}
    for key, value in pairs:
        if key in d:
            raise ValueError(f"duplicate JSON field {key!r}")
        d[key] = value
    return d


def rows(paths, required):
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line, object_pairs_hook=_unique_fields)
                    if not isinstance(r, dict):
                        raise ValueError("expected a JSON object")
                    for k in required:
                        if not isinstance(r.get(k), str) or not r[k].strip():
                            raise ValueError(f"expected nonempty {k}")
                except ValueError as e:
                    raise ValueError(f"{path}:{line_no}: {e}") from e
                yield r


def score_runs(page_paths, run_paths, default_cohort=None):
    pages, used_urls, seen, scored = {}, set(), set(), []
    for p in rows(page_paths, ("page", "url", "group", "question", "statement")):
        cohort = p.setdefault("cohort", default_cohort)
        if not isinstance(cohort, str) or not cohort.strip():
            raise ValueError(f"missing cohort on page {p['page']!r}, provide --default-cohort")
        key = p["cohort"], p["page"]
        url = p["cohort"], p["url"]
        if key in pages or url in used_urls:
            raise ValueError(f"duplicate page or URL within cohort {key!r}")
        validate_aliases(p.get("aliases"))
        pages[key] = p
        used_urls.add(url)
    for r in rows(run_paths, ("model", "cohort", "page")):
        key = r["cohort"], r["page"]
        job = r["model"], *key
        if job in seen:
            raise ValueError(f"duplicate job {job!r}")
        seen.add(job)
        if key not in pages:
            raise ValueError(f"unknown cohort/page {key!r}")
        p = pages[key]
        if any(k in r and r[k] != p[k] for k in ("url", "question", "statement")):
            raise ValueError(f"run metadata disagrees with page {job!r}")
        answers = r.get("answers")
        if not isinstance(answers, dict) or not answers or any(not m.strip() for m in answers):
            raise ValueError(f"no usable method keys in job {job!r}")
        for method, answer in sorted(answers.items()):
            scored.append(dict(cohort=key[0], model=r["model"], group=p["group"],
                               page=key[1], url=p["url"], method=method, question=p["question"],
                               statement=p["statement"], aliases=json.dumps(p["aliases"], ensure_ascii=False),
                               answer=answer, **score_answer(answer, p["aliases"], p["statement"])))
    if not scored:
        raise ValueError("no scored answers")
    scored.sort(key=lambda r: (r["cohort"], r["model"], r["page"], r["method"]))
    return pages, scored


def comparisons(methods):
    """Each method against available global controls and pairwise vs same-k alternatives."""
    controls = {"full", "empty", "none", "no_context", "no_evidence"} & methods
    pairs = {(m, c) for m in methods - controls for c in controls}
    if "full" in controls:
        pairs.update(("full", c) for c in controls - {"full"})
    def retained_count(method):
        k = re.search(r"_(\d+)$", method)
        return int(k[1]) if k else None

    for m in methods - controls:
        if m.split("_")[0] in ("pairwise", "retainRef", "retain", "pairwiseRef"):
            pairs.update((m, c) for c in methods - controls - {m}
                         if retained_count(c) == retained_count(m))
    return sorted(pairs)


def paired_bootstrap(delta, seed=SEED):
    """Resample paired page differences. A one-page comparison has no interval."""
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("expected nonempty finite page differences")
    if len(delta) < 2:
        return None, None
    if np.ptp(delta) == 0:
        return float(delta[0]), float(delta[0])
    rng = np.random.default_rng(seed)
    batch = min(RESAMPLES, max(1, 500_000 // len(delta)))
    means = np.empty(RESAMPLES)
    for start in range(0, RESAMPLES, batch):
        out = means[start:start + batch]
        out[:] = rng.choice(delta, size=(len(out), len(delta))).mean(axis=1)
    return tuple(np.quantile(means, [.025, .975]).tolist())


def summarize(pages, scored):
    """Keep readers and cohorts separate. Compare only observed page intersections."""
    expected = Counter()
    groups = defaultdict(lambda: defaultdict(dict))
    for p in pages.values():
        for group in ("", p["group"]):
            expected[p["cohort"], group] += 1
    for r in scored:
        for group in ("", r["group"]):
            groups[r["cohort"], r["model"], group][r["method"]][r["page"]] = r
    summaries, pairs = [], []
    for (cohort, model, group), data in sorted(groups.items()):
        base = dict(cohort=cohort, model=model, group=group, n_expected=expected[cohort, group])
        for method, records in sorted(data.items()):
            counts = {k: sum(r[k] for r in records.values()) for k in METRICS}
            summaries.append(dict(**base, method=method, n_pages=len(records),
                                  hits=counts["alias_hit"], abstentions=counts["abstain"],
                                  **{k: v / len(records) for k, v in counts.items()}))
        for left, right in comparisons(set(data)):
            shared = sorted(data[left].keys() & data[right].keys())
            if not shared:
                continue
            row = dict(**base, method=left, control=right, n_paired=len(shared))
            for metric in ("alias_hit", "f1", "abstain"):
                x, y = (np.array([data[m][p][metric] for p in shared]) for m in (left, right))
                delta = (x - y) * 100.
                row[metric+"_method"] = float(x.mean())
                row[metric+"_control"] = float(y.mean())
                row[metric+"_pp"] = float(delta.mean())
                row[metric+"_lo"], row[metric+"_hi"] = paired_bootstrap(delta)
                if metric == "alias_hit":
                    row.update(wins=int(sum(delta > 0)), losses=int(sum(delta < 0)),
                               ties=int(sum(delta == 0)))
            pairs.append(row)
    return summaries, pairs


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("pages", "runs"):
        parser.add_argument("--"+role, type=Path, required=True, nargs="+", action="extend")
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    parser.add_argument("--default-cohort", help="For pages lacking a cohort field. Runs always require cohort.")
    args = parser.parse_args(argv)
    pages, scored = score_runs(args.pages, args.runs, args.default_cohort)
    summary, paired = summarize(pages, scored)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("by_page", scored), ("summary", summary), ("paired", paired)):
        write_csv(args.out/(name+".csv"), data)
    jobs = {(r["model"], r["cohort"], r["page"]) for r in scored}
    partial = [r for r in summary if not r["group"] and r["n_pages"] < r["n_expected"]]
    audit = dict(pages=len(pages), jobs=len(jobs), answers=len(scored),
                 unobserved_pages=sorted(set(pages) - {j[1:] for j in jobs}),
                 incomplete_methods=partial,
                 inputs_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [*args.pages, *args.runs, Path(__file__)]},
                 default_cohort=args.default_cohort, resamples=RESAMPLES, seed=SEED, numpy=np.__version__,
                 primary="alias_hit, all groups required, abstentions score zero",
                 limitation="Lexical matches can miss paraphrases and accept incorrect, negated or unrelated mentions.",
                 uncertainty="Pointwise paired 95% percentile intervals over pages within model and cohort. "
                             "A blank group denotes all pages in the cohort. No interval for n<2.")
    (args.out/"audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(f"{len(jobs)} jobs, {len(scored)} answers, {len(partial)} partial method/cohort rows. See {args.out}")


if __name__ == "__main__":
    main()
