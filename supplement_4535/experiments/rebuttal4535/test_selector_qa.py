"""Run python -B experiments/rebuttal4535/test_selector_qa.py [--archives].

The default tests need only NumPy. --archives also checks all 20 splits at
16, 32 and 48 queries against saved unpenalized-intercept runs. No model
inference or external data. Aggregation checks use temporary files. In standalone copies use
the default test suite.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from . import selectors_qa as qa
else:
    import selectors_qa as qa


ARCHIVES = "--archives" in sys.argv
if ARCHIVES:
    sys.argv.remove("--archives")


class SelectorTest(unittest.TestCase):
    def setUp(self):
        self.bits = np.array([qa.state_bits(i) for i in range(64)])
        self.y = -3. + self.bits @ [.79, .32, .15, .07, .03, .01]

    def test_indices_and_split(self):
        self.assertEqual(qa.state_bits(32), [1, 0, 0, 0, 0, 0])
        self.assertEqual(qa.state_bits(1), [0, 0, 0, 0, 0, 1])
        self.assertEqual(qa.train_states(16, 0),
                         [0, 1, 3, 5, 10, 15, 17, 27, 31, 32, 38, 39, 42, 48, 55, 63])
        for b in (16, 32, 48):
            for seed in range(20):
                ids = qa.train_states(b, seed)
                self.assertEqual(ids, sorted(set(ids)))
                self.assertEqual((len(ids), ids[0], ids[-1]), (b, 0, 63))

    def test_training_only_and_json(self):
        for seed in range(20):
            ids = qa.train_states(seed=seed)
            full = qa.select_evidence(self.y, 12, seed=seed)
            masked = np.full(64, np.nan)
            masked[ids] = self.y[ids]
            samples = {i:self.y[i] for i in ids}
            for input_data in (masked, self.y[ids], samples, json.loads(json.dumps(samples))):
                self.assertEqual(full, qa.select_evidence(input_data, 12, seed=seed))
            self.assertEqual(full, json.loads(json.dumps(full, allow_nan=False)))
            for method, choice in full.items():
                self.assertEqual(choice["top1"], choice["top2"][:1])
                self.assertEqual(len(set(choice["top2"])), 2)
                if method != "random":
                    self.assertEqual(choice["top2"], [0, 1])
            self.assertAlmostEqual(sum(full["kernelshap"]["scores"]), self.y[63]-self.y[0])

    def test_interaction_and_free_intercept(self):
        x = 2*self.bits - 1
        y = -4 + .2*x[:, 1] + .6*x[:, 4]*x[:, 5]
        a = qa.select_evidence(y, 10)
        b = qa.select_evidence(y-5, 10)
        self.assertEqual(set(a["pairwise"]["top2"]), {4, 5})
        for name in ("pairwise", "additive", "kernelshap"):
            np.testing.assert_allclose(a[name]["scores"], b[name]["scores"], atol=1e-10)

    def test_ties_and_degenerate_cubes(self):
        draws = set()
        for s in range(20):
            result = qa.select_evidence(np.zeros(32), 1, tie_seed=s)
            draw = result["random"]["top2"]
            self.assertTrue(all(item["top2"] == draw for item in result.values()))
            draws.add(tuple(draw))
        self.assertGreater(len(draws), 1)
        flat = qa.evaluate_cube(np.zeros(64), 1, [32], [0])[0]["methods"]
        for item in flat.values():
            self.assertIsNone(item["selection_accuracy"])
            self.assertIsNone(item["normalized_regret"])
            self.assertIsNone(item.get("prediction_nmse"))
            self.assertEqual(item["n_eligible_states"], 0)
        rows = qa.evaluate_cube(self.y, 10, [32], [0])
        valid = [i for i in rows[0]["test_states"] if sum(self.bits[i]) >= 2]
        random = rows[0]["methods"]["random"]
        expected = np.mean([1 / sum(self.bits[i]) for i in valid])
        self.assertAlmostEqual(random["selection_accuracy"], expected)
        tied = qa.evaluate_cube(-2 + .1*self.bits.sum(1), 10, [32], [0])[0]["methods"]
        for item in tied.values():
            self.assertAlmostEqual(item["selection_accuracy"], 1.)

    def test_bad_inputs(self):
        for i in (-1, 64):
            self.assertRaises(ValueError, qa.state_bits, i)
        self.assertRaises(ValueError, qa.train_states, 3)
        self.assertRaises(ValueError, qa.select_evidence, [0.] * 31, 10)
        self.assertRaises(ValueError, qa.select_evidence, [1.] * 32, 10)
        self.assertRaises(ValueError, qa.select_evidence, [np.nan] * 32, 10)
        self.assertRaises(ValueError, qa.select_evidence, self.y, 0)
        self.assertRaises(ValueError, qa.evaluate_cube, self.y[:32], 4)

    @unittest.skipUnless(ARCHIVES, "pass --archives in the full local workspace")
    def test_archive_regression(self):
        root = Path(__file__).resolve().parents[2] / "results/www"

        def rows(name):
            with (root / name).open(encoding="utf8") as handle:
                for line in handle:
                    yield json.loads(line)

        orders = {(r["model"], r["page"], r["budget"], r["seed"]): r
                  for r in rows("order_ablation_runs.jsonl")
                  if r["degree"] == 1 and r["channel"] == "A_j" and r["split"] == "transfer"}
        count, additions = 0, 0
        errors = defaultdict(float)
        models = ["qwen3vl8b", "internvl35_8b", "smolvlm2_22b", "pixtral12b",
                  "phi4vision15b", "qwen3vl8b_multisite", "smolvlm2_22b_multisite"]
        for model in models:
            pages = defaultdict(dict)
            for r in rows(model+".jsonl"):
                if r["split"] == "transfer":
                    i = sum((x > 0) << (5-j) for j,x in enumerate(r["state"]))
                    self.assertNotIn(i, pages[r["page"]])
                    pages[r["page"]][i] = r
            archive = {(r["page"], r["budget"], r["seed"]): r
                       for r in rows(model+"_budget_runs.jsonl")
                       if r["score_channel"] == "A_j" and r["split"] == "transfer"}
            self.assertEqual(len(archive), len(pages)*60)
            for p, cube in pages.items():
                self.assertEqual(len(cube), 64)
                tokens = {r["n_response_tokens"] for r in cube.values()}
                self.assertEqual(len(tokens), 1)
                scores = [cube[i]["A_j"] for i in range(64)]
                for run in qa.evaluate_cube(scores, tokens.pop()):
                    key = p, run["budget"], run["seed"]
                    ref = archive[key]
                    for k in ("train_states", "test_states", "ridge_alpha"):
                        self.assertEqual(run[k], ref[k], (model, key, k))
                    expected = {k:ref["methods"][k] for k in
                                ("contextcite", "kernelshap", "pairwise", "affine")}
                    if (model, *key) in orders:
                        order = orders[model, *key]
                        self.assertEqual(run["additive_alpha"], order["alpha"])
                        expected["additive"] = {k:order[k] for k in
                                                ("selection_accuracy", "normalized_regret", "prediction_nmse")}
                        additions += 1
                    for method, fields in expected.items():
                        for k, value in fields.items():
                            result = run["methods"][method][k]
                            if value is None:
                                self.assertIsNone(result)
                            else:
                                delta = abs(value - result)
                                errors[method] = max(errors[method], delta)
                                self.assertLess(delta, 1e-8, (model, key, method, k, result, value))
                    count += 1
        self.assertEqual(count, (5*12+2*24)*60)
        self.assertEqual(additions, 4*12*60)
        print(f"Checked {count} runs and {additions} additive controls. Max errors {dict(errors)}")

    @unittest.skipUnless(ARCHIVES, "pass --archives in the full local workspace")
    def test_cube_summary(self):
        if __package__:
            from . import aggregate_cubes as agg
        else:
            import aggregate_cubes as agg
        root = Path(__file__).resolve().parents[2] / "results/www"
        model = "qwen3vl8b_multisite"
        ref = json.loads((root/f"{model}_analysis.json").read_text(encoding="utf8"))
        pages = defaultdict(dict)
        with (root/f"{model}.jsonl").open(encoding="utf8") as f:
            for r in map(json.loads, f):
                state = sum((x > 0) << (5-j) for j,x in enumerate(r["state"]))
                pages[r["page"]][state] = r
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.jsonl", Path(tmp)/"b.jsonl"
            out = Path(tmp)/"out"
            with a.open("w", encoding="utf8") as f:
                for page, values in sorted(pages.items(), reverse=True):
                    row = dict(model=model, cohort="official", group=page.split("_")[0], page=page,
                               n_response_tokens=values[0]["n_response_tokens"],
                               n_reference_tokens=values[0]["n_reference_tokens"],
                               whole=[values[i]["A_j"] for i in range(64)],
                               reference=[values[i]["A_reference"] for i in range(64)])
                    f.write(json.dumps(row)+"\n")
            flat = dict(model=model, cohort="unit_test", group="flat", page="test",
                        n_response_tokens=4, n_reference_tokens=2, whole=[-1.]*64, reference=[-1.]*64)
            b.write_text(json.dumps(flat)+"\n"+json.dumps(flat)+"\n", encoding="utf8")
            first = agg.aggregate([a,b], out)
            self.assertEqual(first["n_model_cohort_pages"], 25)
            self.assertEqual(first["n_fully_undefined_page_span_budgets"], 6)
            self.assertEqual(agg.aggregate([b,a], out)["n_cache_hits"], 25)
            with (out/"cohort.csv").open(encoding="utf8") as handle:
                for r in csv.DictReader(handle):
                    if r["cohort"] == "unit_test":
                        self.assertEqual(r["n_defined_runs"], "0")
                        self.assertEqual(r["gain_pp"], "")
                        continue
                    if r["method"] != "pairwise":
                        continue
                    span = "A_j" if r["span"] == "whole" else "A_reference"
                    table = ref["score_channels"][span]["summary"]["transfer|"+r["budget"]]
                    for metric in ("selection_accuracy","normalized_regret"):
                        self.assertAlmostEqual(float(r[metric]),table["methods"]["pairwise"][metric])
                    contrast = table["pairwise_minus_contextcite"]
                    for col, val in zip(("gain_pp","gain_pp_lo","gain_pp_hi"),
                                        (contrast["mean"],*contrast["pointwise_page_CI95"])):
                        self.assertAlmostEqual(float(r[col]), 100*val)
            conflict = dict(flat, group="different")
            b.write_text(json.dumps(flat)+"\n"+json.dumps(conflict)+"\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "conflict"):
                agg.aggregate([b], out)


if __name__ == "__main__":
    unittest.main()
