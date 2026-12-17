"""Run python -B experiments/rebuttal4535/test_score_qa.py [--archives]."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from . import score_qa as qa
else:
    import score_qa as qa


ARCHIVES = "--archives" in sys.argv
if ARCHIVES:
    sys.argv.remove("--archives")


class TestLexicalQA(unittest.TestCase):
    def test_exact(self):
        r = qa.score_answer(" ２００９ [EV-3] .", [["2009"]], "2009.")
        self.assertEqual((r["strict_equal"], r["equal_after_tag_strip"], r["alias_hit"],
                          r["em"], r["f1"], r["abstain"]), (0, 1, 1, 1, 1., 0))
        self.assertEqual(qa.score_answer("2009.", [["2009"]], "2009.")["strict_equal"], 1)

    def test_word_and_number_boundaries(self):
        for alias, text in [("ESA", "NASA and research"), ("9", "19"), ("9", "9.1"),
                            ("9", "19.9"), ("9", "9,000"), ("9", "−9"), ("18", "A18 chip"),
                            ("9", "[EV-9]"), ("1", "[EV-1, EV-2]")]:
            self.assertFalse(qa.score_answer(text, [[alias]], "unused")["alias_hit"], text)
        self.assertEqual(qa.score_answer("9.", [["9"]], "unused")["alias_hit"], 1)

    def test_alternatives_and_required_groups(self):
        groups = [["stomach"], ["duodenum", "duodenal"]]
        r = qa.score_answer("Duodenal, stomach.", groups, "unused")
        self.assertEqual((r["alias_hit"], r["em"], r["f1"]), (1, 0, 1.))
        r = qa.score_answer("stomach stomach", groups, "unused")
        self.assertEqual((r["alias_hit"], r["em"], r["f1"]), (0, 0, .5))
        self.assertEqual(qa.score_answer("stomach duodenum", groups, "unused")["em"], 1)
        self.assertEqual(qa.score_answer("β-cells", [["beta cells", "β-cells"]], "unused")["em"], 1)
        for malformed in ([], [""], [[]], [[""]], "text"):
            with self.assertRaises(ValueError):
                qa.score_answer("anything", malformed, "unused")

    def test_abstentions_and_lexical_limit(self):
        for text in ("", "?", "[EV-1]", "Unknown.", "INSUFFICIENT EVIDENCE.",
                     "I cannot determine the date.", "There is insufficient evidence for 2009."):
            r = qa.score_answer(text, [["2009"]], "unused")
            self.assertEqual((r["abstain"], r["alias_hit"], r["em"], r["f1"]), (1, 0, 0, 0.), text)
        # This intentionally illustrates the lack of a truth or negation judge.
        self.assertEqual(qa.score_answer("It was not 2009.", [["2009"]], "unused")["alias_hit"], 1)

    def test_pairing(self):
        methods = {"full", "empty", "pairwise_1", "pairwise_2", "additive_1",
                   "contextcite_2", "extra_1", "random_2", "kernelshap_2"}
        pairs = qa.comparisons(methods)
        self.assertIn(("pairwise_1", "extra_1"), pairs)
        self.assertIn(("pairwise_2", "full"), pairs)
        self.assertIn(("pairwise_2", "empty"), pairs)
        self.assertIn(("pairwise_2", "contextcite_2"), pairs)
        self.assertNotIn(("pairwise_2", "additive_1"), pairs)
        self.assertNotIn(("pairwise_1", "pairwise_2"), pairs)

    def test_bootstrap(self):
        delta = np.array([100., -100., 0., 0., 0., 0., 100., 100.])
        draws = np.random.default_rng(20261008).choice(delta, (20000, len(delta)))
        np.testing.assert_allclose(qa.paired_bootstrap(delta), np.quantile(draws.mean(1), [.025, .975]))
        self.assertEqual(qa.paired_bootstrap([1.]), (None, None))
        self.assertEqual(qa.paired_bootstrap([0., 0.]), (0., 0.))


def page(i, cohort="wiki"):
    return dict(cohort=cohort, page=f"p{i}", url=f"u{i}", group="example",
                question="When?", statement="In 2009.", aliases=[["2009"]])


def run(i, answers, cohort="wiki", model="reader"):
    return dict(model=model, page=f"p{i}", cohort=cohort, answers=answers)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)

    def write(self, name, data):
        path = self.folder/name
        path.write_text("".join(json.dumps(r)+"\n" for r in data), encoding="utf-8")
        return path

    def test_bad_jobs(self):
        p = self.write("p", [page(1)])
        good = self.write("good", [run(1, {"full": "2009"})])
        with self.assertRaisesRegex(ValueError, "duplicate job"):
            qa.score_runs([p], [good, good])
        with self.assertRaisesRegex(ValueError, "duplicate page"):
            qa.score_runs([p, p], [good])
        for bad in (run(2, {"full": "2009"}), run(1, {"full": None}),
                    run(1, {}), dict(run(1, {"full": "2009"}), question="Different")):
            with self.assertRaises(ValueError):
                qa.score_runs([p], [self.write("bad", [bad])])
        bad_json = self.folder/"bad_keys"
        bad_json.write_text('{"answers":{"full":"a","full":"b"}}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            qa.score_runs([p], [bad_json])

    def test_default_cohort(self):
        pilot = page(1)
        pilot.pop("cohort")
        p = self.write("p", [pilot])
        results = self.write("r", [run(1, {"full": "2009"}, "new")])
        with self.assertRaisesRegex(ValueError, "missing cohort"):
            qa.score_runs([p], [results])
        pages, scored = qa.score_runs([p], [results], default_cohort="new")
        self.assertIn(("new", "p1"), pages)
        self.assertEqual(scored[0]["alias_hit"], 1)

    def test_missing_methods_cohorts_readers(self):
        p = self.write("p", [page(i) for i in range(4)])
        q = self.write("q", [page(0, "new")])
        a = self.write("a", [run(0, {"full": "2009", "pairwise_1": "2009", "contextcite_1": ""}),
                             run(1, {"full": "2009", "pairwise_1": "2010", "contextcite_1": "2009"})])
        b = self.write("b", [run(2, {"pairwise_1": "2009"}),
                             run(0, {"full": "2011"}, cohort="new"),
                             run(0, {"full": "2012"}, model="other")])
        out = self.folder/"scores"
        qa.main(["--pages", str(p), str(q), "--runs", str(a), "--runs", str(b), "--out", str(out)])
        audit = json.loads((out/"audit.json").read_text(encoding="utf-8"))
        self.assertEqual((audit["jobs"], audit["answers"], audit["unobserved_pages"]),
                         (5, 9, [["wiki","p3"]]))
        with (out/"paired.csv").open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if not r["group"] and r["control"] == "contextcite_1"]
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["n_paired"], r["wins"], r["losses"], r["alias_hit_pp"]), ("2", "1", "1", "0.0"))
        with (out/"summary.csv").open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if not r["group"]]
        self.assertEqual(len(rows), 5)
        cc = next(r for r in rows if r["method"] == "contextcite_1")
        self.assertEqual((cc["n_pages"], cc["abstentions"], cc["hits"]), ("2", "1", "1"))


@unittest.skipUnless(ARCHIVES, "pass --archives for the local 108-response regression")
class TestHistoricalGenerations(unittest.TestCase):
    def test_full_context(self):
        root = Path(__file__).resolve().parents[2]
        def read(path):
            return json.loads(path.read_text(encoding="utf-8"))

        wiki = read(root/"experiments/www/source_anchor_labels.json")["pages"]
        official = root/"data/www_multisite_v1"
        labels = {k: (v["question"], v["answer_groups"]) for k, v in wiki.items()}
        for p in read(official/"manifest.json")["pages"]:
            path = official/p["id"]/"blocks.json"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), p["files"]["blocks.json"])
            d = read(path)
            labels[d["id"]] = (d["question"], d["answer_alias_groups"])
        self.assertEqual(len(labels), 36)
        web = root/"results/www"
        actual = {}
        for archive in ("qwen3vl8b", "internvl35_8b", "smolvlm2_22b", "pixtral12b", "phi4vision15b",
                        "qwen3vl8b_multisite", "smolvlm2_22b_multisite"):
            path = web/(archive+".jsonl")
            meta = read(web/(archive+"_validation.json"))
            self.assertTrue(meta["passed"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), meta["source_sha256"])
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["split"] != "transfer" or r["state"] != [1] * 6:
                    continue
                key = archive, r["page"]
                self.assertNotIn(key, actual)
                question, aliases = labels[r["page"]]
                self.assertEqual(r["question"], question)
                actual[key] = qa.score_answer(r["answer_generation"], aliases, r["statement"])
        self.assertEqual(len(actual), 108)
        fields = ("strict_equal", "equal_after_tag_strip", "alias_hit")
        self.assertEqual([sum(s[k] for s in actual.values()) for k in fields], [0, 30, 104])
        self.assertEqual(sum(s["alias_hit"] for (_, p), s in actual.items() if p in wiki), 57)
        with (root/"rebuttal_4535/cohorts/generation_checks.csv").open(encoding="utf-8") as f:
            previous = {(r["model"], r["page"]): r for r in csv.DictReader(f)}
        self.assertEqual(actual.keys(), previous.keys())
        for key, s in actual.items():
            for k in fields:
                self.assertEqual(s[k], int(previous[key][k]), (key, k))
        print("Verified 108 archived answers: 0 verbatim, 30 cleaned, 57/60 + 47/48 lexical hits.")


if __name__ == "__main__":
    unittest.main()
