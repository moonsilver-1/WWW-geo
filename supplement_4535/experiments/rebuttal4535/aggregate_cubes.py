"""Aggregate held-out support selection on complete six-unit cubes.

Example:
    python aggregate_cubes.py --runs a.jsonl b.jsonl --pages pages.jsonl --out reports --workers 4

Each input line is one object with model, page, cohort, group, whole,
reference, n_response_tokens and n_reference_tokens. The two arrays are 64
mean token log-probabilities in integer state order (first unit high bit).
Extra fields are ignored. Exact repeats of a (model, cohort, page) are
deduplicated. Conflicting repeats or invalid cubes fail with the input line.

page.csv, cohort.csv, group.csv give method results and paired advantages
over ContextCite. The corresponding *_contrasts.csv give pairwise vs every
other method. Positive gain_pp and regret_reduction both favor the method.
All intervals are pointwise percentile intervals resampling pages only.
Blank cells mean undefined, including CIs based on fewer than two pages.
See overview.json for coverage, settings, hashes and field conventions.
The optional --pages manifest supplies expected pages per cohort and group.
For a live snapshot, --allow-partial records and ignores an unfinished final
JSON line. Complete rows must still contain valid 64-state cubes.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

if __name__ in ("__main__", "__mp_main__"):
    for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_key] = "1"

import numpy as np
if __package__:
    from . import selectors_qa as qa
else:
    import selectors_qa as qa


BUDGETS = (16, 32, 48)
SEEDS = tuple(range(20))
BOOT_SEED, N_BOOT = 20261008, 20000
SPANS = {"whole": "n_response_tokens", "reference": "n_reference_tokens"}
METHODS = ("contextcite", "additive", "pairwise", "kernelshap", "random", "affine")
METRICS = ("selection_accuracy", "normalized_regret", "top2_support", "prediction_nmse")
CODE = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(qa.__file__))}


def _read_runs(paths, allow_partial=False):
    data, sources, locations = {}, [], {}
    for path in paths:
        digest = hashlib.sha256()
        n_rows = duplicates = 0
        truncated_tail = None
        with path.open("rb") as stream:
            for line_no, raw in enumerate(stream, 1):
                digest.update(raw)
                if not raw.strip():
                    continue
                here = f"{path}:{line_no}"
                try:
                    try:
                        row = json.loads(raw.decode("utf-8-sig"))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        if not allow_partial or raw.endswith(b"\n"):
                            raise
                        truncated_tail = line_no
                        continue
                    meta = {k:row[k] for k in ("model", "cohort", "page", "group")}
                    if not all(isinstance(s, str) and s.strip() for s in meta.values()):
                        raise ValueError("model, cohort, page and group must be nonempty strings")
                    key = meta["model"], meta["cohort"], meta["page"]
                    scores = {}
                    for span, count in SPANS.items():
                        if type(row[count]) is not int or row[count] < 1:
                            raise ValueError(f"invalid {count}")
                        values = row[span]
                        if not isinstance(values, list) or len(values) != 64 or any(
                                type(v) not in (int, float) or not -np.inf < v <= 0 for v in values):
                            raise ValueError(f"{span} needs 64 finite nonpositive scores")
                        scores[span] = (list(map(float, values)), row[count])
                    if key in data:
                        if (meta, scores) != data[key]:
                            raise ValueError(f"conflict with {locations[key]} for {key}")
                        duplicates += 1
                    else:
                        data[key], locations[key] = (meta, scores), here
                    n_rows += 1
                except (KeyError, ValueError, TypeError, OverflowError) as e:
                    raise ValueError(f"{here}: {e}") from e
        sources.append(dict(file=str(path), sha256=digest.hexdigest(), rows=n_rows,
                            duplicates=duplicates, ignored_tail_line=truncated_tail))
    if not data:
        raise ValueError("no complete cubes in inputs")
    return [data[k] for k in sorted(data)], sources


def _coverage(inputs, page_paths):
    """Track missing jobs independently of undefined held-out decisions."""
    expected, manifests, groups = {}, [], {}
    for path in map(Path, page_paths):
        raw = path.read_bytes()
        manifests.append(dict(file=str(path), sha256=hashlib.sha256(raw).hexdigest()))
        for i, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line.decode("utf-8-sig"))
            key = row["cohort"], row["page"]
            if not all(isinstance(x, str) and x.strip() for x in (*key, row["group"])):
                raise ValueError(f"{path}:{i}: invalid cohort, page or group")
            if key in expected:
                raise ValueError(f"{path}:{i}: duplicate manifest entry {key}")
            expected[key] = row["group"]
    observed = defaultdict(set)
    for meta, _ in inputs:
        cohort, page, group = meta["cohort"], meta["page"], meta["group"]
        key = cohort, page
        if manifests and expected.get(key) != group:
            raise ValueError(f"unknown manifest entry or mismatched group for {key}")
        if groups.setdefault(key, group) != group:
            raise ValueError(f"group differs between models for {key}")
        observed[meta["model"], cohort].add(page)
    totals = Counter()
    wanted = defaultdict(set)
    for (cohort, page), group in expected.items():
        totals[cohort, group] += 1
        totals[cohort, None] += 1
        wanted[cohort, group].add(page)
    coverage = []
    for (model, cohort), pages in sorted(observed.items()):
        target_groups = sorted(g for c, g in wanted if c == cohort)
        for group in target_groups:
            need = wanted[cohort, group]
            coverage.append(dict(model=model, cohort=cohort, group=group, n_expected=len(need),
                                 n_completed=len(need & pages), missing=sorted(need - pages)))
    return totals, manifests, coverage


def _mean(values):
    defined = [v for v in values if v is not None]
    return sum(defined)/len(defined) if defined else None


def _page_scores(cube):
    """Cache only score-dependent values, excluding page and cohort names."""
    summary = []
    for span, (values, tokens) in cube.items():
        results = qa.evaluate_cube(values, tokens, BUDGETS, SEEDS)
        for budget in BUDGETS:
            fits = [r["methods"] for r in results if r["budget"] == budget]
            baseline = [f["contextcite"] for f in fits]
            available = [r["selection_accuracy"] is not None for r in baseline]
            metrics = {}
            for name in METHODS:
                rows = [f[name] for f in fits]
                for metric in METRICS[:3]:
                    if [r[metric] is not None for r in rows] != available:
                        raise ValueError("unequal eligibility across methods or metrics")
                metrics[name] = {k:_mean(r.get(k) for r in rows) for k in METRICS}
            summary.append(dict(span=span, budget=budget, n_tokens=tokens,
                                n_defined=sum(available), n_runs=len(fits),
                                n_eligible=sum(r["n_eligible_states"] for r in baseline),
                                n_held_out=sum(r["n_test_states"] for r in baseline),
                                methods=metrics))
    return summary


def _write(path, data):
    # Atomic replacement prevents partially written caches after interruption.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", newline="",
                                     dir=path.parent, delete=False) as handle:
        if path.suffix == ".csv":
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        else:
            json.dump(data, handle, allow_nan=False, ensure_ascii=False, indent=2)
            handle.write("\n")
        temp = Path(handle.name)
    temp.replace(path)


def _fingerprint(cube):
    key = json.dumps([CODE, np.__version__, BUDGETS, SEEDS, cube], sort_keys=True)
    return hashlib.sha256(key.encode("utf8")).hexdigest()


def _score_task(args):
    fingerprint, cube, cache = args
    path = cache / (fingerprint + ".json") if cache else None
    if path and path.is_file():
        saved = json.loads(path.read_text(encoding="utf8"))
        if saved["key"] != fingerprint:
            raise ValueError(f"invalid cache key in {path}")
        return fingerprint, saved["scores"], True
    scores = _page_scores(cube)
    if path:
        _write(path, dict(key=fingerprint, scores=scores))
    return fingerprint, scores, False


def _bootstrap(pages):
    """Columns share a common sequence of page draws, preserving pairings."""
    n = len(pages)
    if n < 2:
        return {}
    values = np.array([[[p["methods"][m][k] for k in METRICS[:2]]
                        for m in METHODS] for p in pages], dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    means = np.empty((N_BOOT, len(METHODS), 2))
    step = max(1, min(2000, 500000 // n))
    flat = values.reshape(n, -1)
    for start in range(0, N_BOOT, step):
        part = means[start:start+step]
        draws = rng.integers(0, n, size=(len(part), n))
        # Reuse each draw's page multiplicities across methods. Avoid materializing
        # a [replicates, pages, methods, metrics] array for large cohorts.
        draws += np.arange(len(part))[:, None] * n
        weights = np.bincount(draws.ravel(), minlength=draws.size).reshape(draws.shape)
        part[:] = (weights @ flat).reshape(part.shape) / n
    samples = {}
    for j, method in enumerate(METHODS):
        samples[method, None] = means[:, j, :]
        for other in ("contextcite", "pairwise"):
            diff = means[:, j, :] - means[:, METHODS.index(other), :]
            samples[method, other] = diff * [100., -1.]
    return {key:np.quantile(arr, [.025, .975], axis=0) for key,arr in samples.items()}


def _intervals(intervals, key, names, sign=1):
    limits = intervals.get(key)
    if limits is not None and sign < 0:
        limits = -limits[::-1]
    return {f"{metric}_{suffix}": float(limits[i,j]) if limits is not None else None
            for j,metric in enumerate(names) for i,suffix in enumerate(("lo", "hi"))}


def _summary(records, level, expected=None):
    dims = ["model", "cohort"]
    if level != "cohort":
        dims.append("group")
    if level == "page":
        dims.append("page")
    dims.extend(("span", "budget"))
    grouped = defaultdict(list)
    for row in records:
        grouped[tuple(row[k] for k in dims)].append(row)
    stats, contrasts = [], []
    for key, block in sorted(grouped.items()):
        # Sorting by page ID reproduces the archived bootstrap seed convention.
        pages = sorted((r for r in block if r["n_defined"]), key=lambda r:r["page"])
        ci = _bootstrap(pages)
        base = dict(zip(dims, key))
        if level == "page":
            base.update(n_tokens=block[0]["n_tokens"], fingerprint=block[0]["fingerprint"])
        elif expected:
            base["n_expected"] = expected[base["cohort"], base.get("group")]
        total = sum(r["n_runs"] for r in block)
        defined = sum(r["n_defined"] for r in block)
        base.update(n_pages=len(block), n_defined_pages=len(pages), n_runs=total,
                    n_defined_runs=defined, defined_fraction=defined/total,
                    n_eligible=sum(r["n_eligible"] for r in block),
                    n_held_out=sum(r["n_held_out"] for r in block))

        def contrast(method, ref):
            deltas = [p["methods"][method]["selection_accuracy"] - p["methods"][ref]["selection_accuracy"]
                      for p in pages]
            savings = [p["methods"][ref]["normalized_regret"] - p["methods"][method]["normalized_regret"]
                       for p in pages]
            direct = ref == "contextcite"
            key = (method, ref) if direct else (ref, method)
            return dict(baseline=ref, gain_pp=100*_mean(deltas) if deltas else None,
                        regret_reduction=_mean(savings),
                        positive_pages=sum(d > 1e-12 for d in deltas),
                        negative_pages=sum(d < -1e-12 for d in deltas),
                        **_intervals(ci, key, ("gain_pp", "regret_reduction"), 1 if direct else -1))

        for method in METHODS:
            fields = {k:_mean(p["methods"][method][k] for p in block) for k in METRICS}
            stats.append(dict(**base, method=method, **fields,
                              **_intervals(ci, (method, None), METRICS[:2]),
                              **contrast(method, "contextcite")))
            if method != "pairwise":
                contrasts.append(dict(**base, method="pairwise", **contrast("pairwise", method)))
    return stats, contrasts


def aggregate(runs, out, workers=1, use_cache=True, pages=(), allow_partial=False):
    """Score JSONL paths, write CSVs, and return the overview metadata."""
    if workers < 1:
        raise ValueError("workers must be at least one")
    inputs, sources = _read_runs([Path(p) for p in runs], allow_partial)
    expected, manifests, coverage = _coverage(inputs, pages)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache" if use_cache else None
    if cache:
        cache.mkdir(exist_ok=True)
    tasks = {_fingerprint(cube):cube for _,cube in inputs}
    jobs = [(k,c,cache) for k,c in tasks.items()]
    if workers == 1:
        results = list(map(_score_task, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_score_task, jobs))
    scores = {k:s for k,s,_ in results}
    records = []
    for meta, cube in inputs:
        key = _fingerprint(cube)
        for row in scores[key]:
            records.append(dict(**meta, fingerprint=key, **row))
    files = {}
    for level in ("page", "cohort", "group"):
        methods, contrasts = _summary(records, level, expected)
        for filename, rows in ((level+".csv", methods), (level+"_contrasts.csv", contrasts)):
            _write(out/filename, rows)
            files[filename] = len(rows)
    summary = dict(
        sources=sources, scripts_sha256=CODE, numpy_version=np.__version__, files=files,
        manifests=manifests, coverage=coverage, allow_partial=allow_partial,
        n_model_cohort_pages=len(inputs), n_unique_score_cubes=len(tasks),
        n_cache_hits=sum(hit for _,_,hit in results), n_cache_misses=sum(not hit for _,_,hit in results),
        spans=SPANS, methods=METHODS, budgets=BUDGETS, seeds=SEEDS,
        bootstrap=dict(algorithm="paired-page percentile", replicates=N_BOOT, seed=BOOT_SEED,
                       confidence=0.95, pointwise=True, min_defined_pages=2),
        n_fully_undefined_page_span_budgets=sum(r["n_defined"] == 0 for r in records),
        n_partly_undefined_page_span_budgets=sum(0 < r["n_defined"] < r["n_runs"] for r in records),
        definitions={
            "unit":"Equal-weight pages after averaging defined splits per page. Models and cohorts stay separate.",
            "selection_accuracy":"Held-out positive best removal effect with at least two units present. Fractional ties.",
            "normalized_regret":"Best minus selected half-effect divided by full-cube support standard deviation.",
            "gain_pp":"100 times the paired page mean accuracy difference, method minus baseline.",
            "regret_reduction":"Paired page mean normalized regret difference, baseline minus method.",
            "defined_fraction":"Fraction of splits with at least one eligible held-out state. Counts include repeated splits.",
            "prediction_nmse":"All held-out states. Defined independently for support variance above 1e-12. Random has no prediction.",
            "top2_support":"Mean retained support of tied highest-scoring pairs relative to empty, in support SD units.",
            "random":"Exact expectation over present units and over present pairs. No support queries used for ranking.",
            "ridge":"Training-only 4-fold validation. Both additive and pairwise fits leave the intercept unpenalized.",
            "intervals":"Columns ending _lo and _hi are pointwise 95% limits. Empty cells are undefined.",
        })
    _write(out/"overview.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", action="extend", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pages", nargs="+", action="extend", type=Path, default=[])
    parser.add_argument("--allow-partial", action="store_true",
                        help="Ignore only a malformed, non-newline-terminated last run record.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-cache", action="store_true")
    opts = parser.parse_args()
    info = aggregate(opts.runs, opts.out, workers=opts.workers, use_cache=not opts.no_cache,
                     pages=opts.pages, allow_partial=opts.allow_partial)
    ignored = sum(s["ignored_tail_line"] is not None for s in info["sources"])
    missing = sum(len(c["missing"]) for c in info["coverage"])
    if ignored or missing:
        print(f"Partial inputs: {ignored} skipped tails and {missing} missing pages across active cohorts.")
    print(f"{info['n_model_cohort_pages']} model/cohort/page records, "
          f"{info['n_cache_hits']} cached, {info['n_cache_misses']} computed. Output {opts.out}")


if __name__ == "__main__":
    main()
