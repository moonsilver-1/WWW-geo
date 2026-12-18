"""Lexical source recovery, separate from causal influence. No gold in selection."""

from verify_cv import root, write, np, json, paired_bootstrap, sys
from score_qa import tokens, norm, contains_alias, TAGS
from odd_select import X, ids
from selectors_qa import _contextcite
from collections import Counter
import re


def rows(f):
    return list(map(json.loads, f.read_bytes().splitlines()))


def rank(p, draft, rankings):
    texts = [set(tokens(b.get("text", ""))) for b in p["blocks"]]
    terms = (
        set(tokens(TAGS.sub(" ", draft)))
        - set(tokens(p["question"]))
        - set(
            "a an of to is are it answer text the evidence and in for from was on by at this as image ev".split()
        )
    )
    freq = Counter(w for t in texts for w in t)
    common = np.array([sum(1 / freq[w] for w in sorted(t & terms)) for t in texts])
    # Only restrict to the top lexical tier when a draft term occurs.
    keep = common >= common.max() - 1e-10
    scores = {"lexical": common}
    for k, v in rankings.items():
        scores[k] = v
        scores[k + "_lex"] = np.where(keep, v, -np.inf)
    return {k: np.flatnonzero(v >= np.max(v) - 1e-10) for k, v in scores.items()}


def make(fresh):
    folder = root / "fresh200" if fresh else root
    pages = {p["page"]: p for p in rows(folder / "pages.jsonl")}
    samples = rows(
        folder / "results.jsonl" if fresh else root / "qa_audit/final/qa.jsonl"
    )
    dest = folder / "source_cv"
    dest.mkdir(exist_ok=True)
    bypage = []
    summary = []
    for r in samples:
        p = pages[r["page"]]
        if fresh:
            q = r["qa"]
            draft = q["full"]["text"]
            y = np.array(q["reference"])
            assert q["states"] == ids.tolist()
            b = X[ids].T @ y / 32
            fit = X[:, :7] @ b[:7] + q["t"] * (X[:, 7:] @ b[7:])
            v = fit[63] - fit[63 - (32 >> np.arange(6))]
            cc = _contextcite(y, ids, q["nref"])[0]
        else:
            draft = r["answers"]["full"]
            v, cc = [
                np.array(r["selection"][k]["scores"])
                for k in ["pairwise", "contextcite"]
            ]
        picks = rank(p, draft, dict(pair=v, cc=cc))
        # Ground truth enters only after all decisions.
        gold = np.array(
            [
                all(
                    any(contains_alias(norm(b.get("text", "")), a) for a in group)
                    for group in p["aliases"]
                )
                for b in p["blocks"]
            ]
        )
        tag = TAGS.search(draft)
        i = int(re.search(r"\d+", tag.group()).group()) - 1 if tag else -1
        bypage.append(
            dict(
                page=p["page"],
                model=r["model"],
                group="fresh" if fresh else p["cohort"],
                anchors=gold.sum(),
                citation=int(0 <= i < 6 and gold[i]),
                valid=int(0 <= i < 6),
                **{k: gold[z].mean() for k, z in picks.items()},
            )
        )
    write(dest / "pages.csv", bypage)
    for m, g in sorted(set((r["model"], r["group"]) for r in bypage)):
        block = [r for r in bypage if (r["model"], r["group"]) == (m, g)]
        for subset in ["all", "anchor_present", "valid_tag"]:
            if subset == "valid_tag" and fresh:
                continue
            sample = [
                r
                for r in block
                if subset == "all"
                or (r["anchors"] if subset == "anchor_present" else r["valid"])
            ]
            if not sample:
                continue
            for k, c in [
                ("pair", "cc"),
                ("pair_lex", "cc_lex"),
                ("pair_lex", "pair"),
                ("pair_lex", "lexical"),
            ] + ([] if fresh else [("pair_lex", "citation")]):
                a, b = np.array([[r[k], r[c]] for r in sample]).T
                lo, hi = paired_bootstrap(a - b, seed=20261008)
                summary.append(
                    dict(
                        model=m,
                        group=g,
                        subset=subset,
                        n=len(a),
                        method=k,
                        control=c,
                        acc=a.mean(),
                        base=b.mean(),
                        pp=(a - b).mean() * 100,
                        lo=lo * 100,
                        hi=hi * 100,
                    )
                )
    write(dest / "summary.csv", summary)


if __name__ == "__main__":
    make("fresh" in sys.argv)
