"""Read-only checks of existing transfer runs, plus post-hoc diagnostics. Python + NumPy."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "data"
WEB = ROOT / "results/www"
FROZEN = DATA / "www_multisite_v1"
EXPT = ROOT / "experiments/www"
STATES = list(product((-1, 1), repeat=6))
EARLY = ("qwen3b", "internvl3-2b")
LATER = ("qwen3vl8b", "internvl35_8b", "smolvlm2_22b", "pixtral12b", "phi4vision15b")
OFFICIAL = ("qwen3vl8b_multisite", "smolvlm2_22b_multisite")
INPUTS = {}


def digest(path):
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    INPUTS[str(path.relative_to(ROOT).as_posix())] = value
    return value


def read(path):
    digest(path)
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    digest(path)
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def save(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def contains(text, groups):
    return all(any(re.search(r"(?<!\w)" + re.escape(norm(alias)) + r"(?!\w)", norm(text))
                   for alias in variants) for variants in groups)


def interval(values):
    draws = np.random.default_rng(20261008).choice(values, (20000, len(values)), replace=True)
    return np.quantile(draws.mean(axis=1), [.025, .975])


def gain(values, prefix):
    d = np.array(values) * 100
    low, high = interval(d)
    return {prefix + "_pp": d.mean(), prefix + "_lo": low, prefix + "_hi": high}


def strip_tags(text):
    # Sensitivity to required evidence tags. Preserve non-tag wording and punctuation.
    return norm(re.sub(r"\s+([.,!?])", r"\1", re.sub(r"\[EV-[1-6]\]", "", text)))


def generation(model, raw, pages, labels):
    assert len(raw) == 64 * len(pages)
    assert {(r["page"], tuple(r["state"])) for r in raw} == set(product(pages, STATES))
    assert all(("answer_generation" in r) == (r["state"] == [1] * 6) for r in raw)
    gens = [r for r in raw if "answer_generation" in r and r["split"] == "transfer"]
    assert {r["page"] for r in gens} == set(labels) and len(gens) == len(labels)
    for r in gens:
        p = r["page"]
        g = r["answer_generation"]
        assert g.strip() and r["question"] == labels[p]["question"]
        assert r["statement"] == labels[p]["statement"]
        yield dict(model=model, page=p, statement=r["statement"], generation=g,
                   aliases=json.dumps(labels[p]["aliases"], ensure_ascii=False),
                   strict_equal=int(g == r["statement"]),
                   equal_after_tag_strip=int(strip_tags(g) == norm(r["statement"])),
                   alias_hit=int(contains(g, labels[p]["aliases"])))


def selectors(runs, model, channel, topics, overlap):
    pages = {}
    for p in sorted(topics):
        selected = [r for r in runs if r["page"] == p and r.get("score_channel", "A_j") == channel]
        assert len(selected) == 20 and {r["seed"] for r in selected} == set(range(20))
        assert all(r["split"] == "transfer" and len(r["test_states"]) == 32 and
                   {0, 63} <= set(r["train_states"]) and
                   set(r["test_states"]) == set(range(64)) - set(r["train_states"]) for r in selected)
        pages[p] = {m: np.mean([r["methods"][m]["selection_accuracy"] for r in selected])
                    for m in ("contextcite", "kernelshap", "pairwise", "reported", "affine")}
        reported = [r["methods"]["reported"] for r in selected]
        coverage = [r.get("decision_coverage", 1.) for r in reported]
        pages[p]["coverage"] = np.mean(coverage)
        valid_scores = [r["selection_accuracy"] / cov for r, cov in zip(reported, coverage) if cov > 0]
        pages[p]["reported_valid_only"] = np.mean(valid_scores) if valid_scores else np.nan
        pages[p]["valid_seeds"] = len(valid_scores)
    groups = {"all": list(pages)}
    groups.update({t: [p for p in pages if topics[p] == t] for t in sorted(set(topics.values()))})
    if model in OFFICIAL:
        groups["without_4_repeats"] = [p for p in pages if p not in overlap]
    for group, ids in groups.items():
        means = {m: np.mean([pages[p][m] for p in ids]) for m in pages[ids[0]]}
        means["valid_seeds"] = sum(pages[p]["valid_seeds"] for p in ids)
        diff = [pages[p]["pairwise"] - pages[p]["contextcite"] for p in ids]
        yield dict(model=model, span=channel, group=group, n_pages=len(ids),
                   **means, **gain(diff, "gain"), positive_pages=sum(d > 1e-12 for d in diff))


def anchors(model, channel, raw, runs, audit, blocks):
    # Use exactly the archived lexical eligibility rule, even on singleton states
    # or when all removal effects are non-positive. The diagnostic oracle can use
    # any score in the full response cube, including held-out neighbor states.
    lookup = {(r["page"], r["seed"]): r for r in audit["runs"]
              if (r["model"], r["budget"], r["channel"]) == (model, 32, channel)}
    assert len(lookup) == 24 * 20
    by_state = {(r["page"], tuple(r["state"])): r for r in raw}
    page_rows = []
    for page in sorted(blocks):
        label = np.array([u["lexical_answer_match"] for u in blocks[page]["units"]])
        records = [by_state[page, x] for x in STATES]
        y = np.array([r[channel] for r in records])
        assert all([u["original_tag"] - 1 for u in blocks[page]["units"]] == r["slot_order"] for r in records)
        exact_hits = {}
        for s, x in enumerate(STATES):
            ix = np.flatnonzero(np.array(x) > 0)
            if not label[ix].any():
                continue
            effects = (y[s] - y[s ^ (1 << (5 - ix))]) / 2
            winners = ix[np.abs(effects - effects.max()) <= 1e-10]
            exact_hits[s] = label[winners].mean()
        scores = []
        for run in runs:
            if run["page"] != page or run["score_channel"] != channel:
                continue
            old = lookup[page, run["seed"]]
            eligible = [s for s in run["test_states"] if s in exact_hits]
            assert 0 < len(eligible) == old["n_eligible"]
            methods = old["methods"]
            scores.append(dict(effect_oracle=np.mean([exact_hits[s] for s in eligible]),
                               **{m: methods[m]["recovery"] for m in ("reported", "pairwise", "contextcite")},
                               reported_coverage=methods["reported"]["coverage"],
                               eligible_fraction=len(eligible) / 32))
        assert len(scores) == 20
        page_rows.append(dict(page=page, model=model, span=channel,
                              **{k: np.mean([r[k] for r in scores]) for k in scores[0]}))
    return page_rows


def main():
    # The public replay uses frozen lexical flags without redistributing page text.
    flag_file = DATA / "official_flags.json"
    flags = read(flag_file) if flag_file.exists() else None
    dev = read(DATA / "realweb/fetch_summary.json")
    wiki = read(DATA / "realweb_extension/manifest.json")
    original = read(EXPT / "source_anchor_labels.json")["pages"]
    assert set(wiki) == set(original) and not set(wiki).intersection(dev)
    assert Counter(p["domain"] for p in dev.values()) == dict(technology=2, health=2, product=2)
    assert Counter(p["domain"] for p in wiki.values()) == dict(technology=4, health=4, product=4)
    for p in wiki:
        if flags is None:
            assert digest(DATA / "realweb_extension" / p / "blocks.json") == original[p]["blocks_sha256"]
        wiki[p]["aliases"] = original[p]["answer_groups"]
    manifest = read(FROZEN / "manifest.json")
    assert len(manifest["pages"]) == len(set(p["url"] for p in manifest["pages"])) == 24
    assert not any("wikipedia.org" in p["url"] for p in manifest["pages"])
    overlap = {p["id"] for p in manifest["pages"] if p["same_entity_as_original"]}
    assert len(overlap) == 4
    blocks = {}
    for p in manifest["pages"]:
        path = FROZEN / p["id"] / "blocks.json"
        if flags is None:
            assert digest(path) == p["files"]["blocks.json"]
            b = read(path)
        else:
            b = flags[p["id"]]
            assert b["id"] == p["id"] and b["url"] == p["url"]
            assert len(b["units"]) == 6 and all(type(u["lexical_answer_match"]) is bool for u in b["units"])
        blocks[p["id"]] = b
        b["aliases"] = b["answer_alias_groups"]
        if flags is None:
            assert all(u["lexical_answer_match"] == contains(u.get("text", ""), b["aliases"]) for u in b["units"])
    audit = read(WEB / "multisite_source_anchor_audit.json")
    assert digest(WEB / "multisite_source_anchor_audit.json") == read(WEB / "multisite_source_anchor_validation.json")["audit_sha256"]
    assert audit["labels_sha256"] == digest(FROZEN / "manifest.json")
    old = lines(ROOT / "paper/archive/loose_files/realpage_baseline_runs.jsonl")
    for model in EARLY:
        data = lines(ROOT / "results/realweb_extension" / f"extension_{model}.jsonl")
        assert not any("answer_generation" in r for r in data)
    generations, summaries, page_anchors, anchor_means = [], [], [], []
    runners = [EXPT / "run_web_eval.py", *sorted((EXPT / "runner_versions").glob("*/run_web_eval.py"))]
    for runner in runners:
        code = runner.read_text(encoding="utf8")
        assert "do_sample=False" in code and "record['answer_generation'] = reader.generate(blocks, question)" in code
    for model in EARLY + LATER + OFFICIAL:
        official = model in OFFICIAL
        topics = {p: b["publisher"] for p, b in blocks.items()} if official else {p: w["domain"] for p, w in wiki.items()}
        if model in EARLY:
            runs = [r for r in old if r["engine"] == model]
        else:
            valid = read(WEB / f"{model}_budget_validation.json")
            raw_path, budget_path = WEB / f"{model}.jsonl", WEB / f"{model}_budget_runs.jsonl"
            assert valid["passed"] and digest(raw_path) == valid["source_sha256"]
            assert digest(budget_path) == valid["budget_sha256"]
            version = read(WEB / f"{model}_manifest.json").get("runner_sha256")
            if version:
                assert version["run_web_eval.py"] in {digest(r) for r in runners}
            raw = lines(raw_path)
            if model == LATER[0]:
                for r in raw:
                    if r["page"] in dev and all(x == 1 for x in r["state"]):
                        dev[r["page"]].update(question=r["question"], statement=r["statement"])
            generations.extend(generation(model, raw, set(blocks) if official else set(dev) | set(wiki),
                                          blocks if official else wiki))
            runs = lines(budget_path)
            if official:
                assert digest(raw_path) == audit["sources"][model]
        runs = [r for r in runs if r["split"] == "transfer" and r["budget"] == 32]
        for channel in (("A_j",) if model in EARLY else ("A_j", "A_reference")):
            summaries.extend(selectors(runs, model, channel, topics, overlap))
            if official:
                rows = anchors(model, channel, raw, runs, audit, blocks)
                page_anchors.extend(rows)
                means = {k: np.mean([r[k] for r in rows]) for k in rows[0] if k not in ("model", "page", "span")}
                ci = {}
                for a, b in [("pairwise", "reported"), ("pairwise", "contextcite"), ("pairwise", "effect_oracle")]:
                    ci.update(gain([r[a] - r[b] for r in rows], a + "_minus_" + b))
                anchor_means.append(dict(model=model, span=channel, **means, **ci))
    inventory = []
    for cohort, records in (("wiki_development", dev), ("wiki_transfer", wiki), ("official_transfer", blocks)):
        for p, record in sorted(records.items()):
            url = (f"https://en.wikipedia.org/api/rest_v1/page/html/{record['title']}"
                   if p in dev else record["url"])
            inventory.append(dict(cohort=cohort, page=p, url=url,
                                  group=record.get("publisher", record.get("domain")),
                                  question=record["question"], statement=record["statement"],
                                  repeated_entity=" ".join(record.get("original_cohort_same_entity", [])),
                                  related_topic=" ".join(record.get("original_cohort_related_topic", []))))
    assert len(inventory) == len({i["url"] for i in inventory}) == len({norm(i["question"]) for i in inventory}) == 42
    assert len(generations) == len({(r["page"], r["model"]) for r in generations}) == 108
    assert len({r["page"] for r in generations}) == 36
    gen_counts = []
    for m in LATER + OFFICIAL + ("All",):
        g = [r for r in generations if r["model"] == m or m == "All"]
        gen_counts.append(dict(model=m, n=len(g), **{k: sum(r[k] for r in g)
                               for k in ("strict_equal", "equal_after_tag_strip", "alias_hit")}))
    main_rows = [r for r in summaries if r["group"] == "all" and r["span"] == "A_j" and r["model"] not in OFFICIAL]
    table1 = [2.81, 8.73, 7.95, 13.38, 5.12, 5.56, 4.62]
    assert [round(r["gain_pp"], 2) for r in main_rows] == table1
    official_rows = [r for r in summaries if r["group"] == "all" and r["model"] in OFFICIAL]
    table2 = [[11.62, 5.89, 17.85], [5.65, 3.23, 8.08], [6.30, 3.67, 9.15], [6.61, 4.03, 9.39]]
    assert [[round(r[k], 2) for k in ("gain_pp", "gain_lo", "gain_hi")] for r in official_rows] == table2
    save("cohort_inventory.csv", inventory)
    save("support_by_group.csv", summaries)
    save("generation_checks.csv", generations)
    save("generation_summary.csv", gen_counts)
    save("source_anchor_pages.csv", page_anchors)
    save("source_anchor_summary.csv", anchor_means)
    (OUT / "input_hashes.json").write_text(json.dumps(INPUTS, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print("Reproduced Table 1 gains and Table 2 gains/intervals. Full-state text checks:", gen_counts[-1])


if __name__ == "__main__":
    main()
