"""CPU-only replay of submitted whole-span selection and post-hoc diagnostics.

Run python -B rebuttal_4535/selection/recheck.py from the repository root.
Python 3.12, numpy, scipy and sklearn. No external access or model calls.
"""
import os
for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
from itertools import product, combinations
import csv, json, hashlib, platform
import numpy as np
import sklearn
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "paper/archive/loose_files"
NEW = ROOT / "results/www"
MODELS = ["qwen3b", "internvl3-2b", "qwen3vl8b", "internvl35_8b",
          "smolvlm2_22b", "pixtral12b", "phi4vision15b",
          "qwen3vl8b_multisite", "smolvlm2_22b_multisite"]
ALPHAS = np.array([.01, .1, 1., 10.])
STATES = list(product((-1, 1), repeat=6))
X = np.array(STATES)
V = (X + 1) / 2
SUBSETS = [s for k in range(7) for s in combinations(range(6), k)]
ORDER = np.array(list(map(len, SUBSETS)))
W = np.column_stack([X[:, s].prod(axis=1) for s in SUBSETS])
assert np.array_equal(W.T @ W, 64 * np.eye(64))
MASK = X > 0
PLUS = np.arange(64)[:, None] | (1 << np.arange(5, -1, -1))
MINUS = np.arange(64)[:, None] & ~(1 << np.arange(5, -1, -1))
SOURCE_HASH = {}


def records(path):
    raw = path.read_bytes()
    SOURCE_HASH[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return map(json.loads, raw.decode("utf8").splitlines())


def load():
    lengths = json.loads((OLD/"response_token_lengths.json").read_text(encoding="utf8"))
    SOURCE_HASH["paper/archive/loose_files/response_token_lengths.json"] = hashlib.sha256(
        (OLD/"response_token_lengths.json").read_bytes()).hexdigest()
    archived, labels, responses, n_tokens, groups = {}, [], [], [], {}
    for i, model in enumerate(MODELS):
        source = ROOT/"results/realweb_extension"/f"extension_{model}.jsonl" if i < 2 else NEW/f"{model}.jsonl"
        raw = {}
        for r in records(source):
            if not r.get("error") and r.get("split", "transfer") == "transfer":
                k = r["page"], tuple(r["state"])
                assert k not in raw
                raw[k] = r
        pages = sorted({p for p, _ in raw})
        assert len(pages) == (24 if model.endswith("multisite") else 12)
        groups[model] = slice(len(labels), len(labels) + len(pages))
        for p in pages:
            vals = [raw[p, x] for x in STATES]
            assert len({r["statement"] for r in vals}) == 1
            if i < 2:
                length = lengths[model+"|"+p]
                assert hashlib.sha256(vals[0]["statement"].encode()).hexdigest() == length["statement_sha256"]
                n_tokens.append(length["n_tokens"])
            else:
                lengths_set = {r["n_response_tokens"] for r in vals}
                assert len(lengths_set) == 1
                n_tokens.append(lengths_set.pop())
            labels.append((model, p))
            responses.append([r["A_j"] for r in vals])
        history = OLD/"realpage_baseline_runs.jsonl" if i < 2 else NEW/f"{model}_budget_runs.jsonl"
        for r in records(history):
            if (r["engine"] == model and r["split"] == "transfer" and r.get("score_channel", "A_j") == "A_j"):
                archived[model, r["page"], r["budget"], r["seed"]] = r
    assert len(archived) == len(labels) * 60
    orders = {(r["model"], r["page"], r["budget"], r["seed"], r["degree"]): r["selection_accuracy"]
              for r in records(NEW/"order_ablation_runs.jsonl")
              if r["channel"] == "A_j" and r["split"] == "transfer"}
    assert len(orders) == 4 * 12 * 60 * 3
    return np.array(responses), np.asarray(n_tokens), labels, groups, archived, orders


def flip(Y):
    return (Y[:, PLUS] - Y[:, MINUS]) / 2


def score(S, truth, eligible):
    def maxima(A):
        return (A >= np.where(MASK, A, -np.inf).max(axis=2, keepdims=True) - 1e-10) & MASK
    chosen = maxima(S)
    hits = (chosen & maxima(truth)).sum(axis=2) / chosen.sum(axis=2).clip(1)
    assert eligible.any(axis=1).all()
    return (hits * eligible).sum(axis=1) / eligible.sum(axis=1)


def cc(logit, train):
    cols = []
    for tau in logit[:, train]:
        if np.ptp(tau) == 0:
            cols.append(np.zeros(6))
        else:
            fit = Lasso(alpha=.01, max_iter=20000, tol=1e-8).fit(V[train], tau)
            cols.append(fit.coef_)
    return np.asarray(cols)[:, None, :]


def solve(D, Y, train, alphas, penalized=False):
    if penalized:
        D = np.column_stack((np.ones(64), D))
    z = D[train]
    xbar = 0. if penalized else z.mean(axis=0)
    u, s, vt = np.linalg.svd(z - xbar, full_matrices=False)
    yy = Y[:, train]
    ybar = 0. if penalized else yy.mean(axis=1, keepdims=True)
    centered = yy - ybar
    if alphas is None:
        # H is the linear smoothing operator conditional on this fixed design and penalty.
        # Target tr(H)=6 including the unpenalized intercept, i.e. 5 slope df.
        a = brentq(lambda a: np.sum(s*s/(s*s+a))-5, 1e-12, 1e6)
        alphas = np.array([a])
    scale = s / (s*s + alphas[:, None])
    coeffs = ((centered @ u)[None] * scale[:, None, :]) @ vt
    pred = coeffs @ (D - xbar).T + ybar
    return pred, coeffs[:, :, int(penalized):], int(not penalized) + (scale * s).sum(axis=1)


def ridge(D, Y, train, folds, penalized=False):
    losses = np.zeros((4, len(Y)))
    for tr, va in folds:
        pred = solve(D, Y, train[tr], ALPHAS, penalized)[0]
        losses += np.square(pred[:, :, train[va]] - Y[:, train[va]]).mean(axis=2) / 4
    pred, coeff, df = solve(D, Y, train, ALPHAS, penalized)
    best = losses.argmin(axis=0)
    sel = best, np.arange(len(Y))
    return pred[sel], coeff[sel], losses[sel], df[best], ALPHAS[best]


def interval(v):
    boot = np.random.default_rng(20261008).choice(v, (20000, len(v)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975])
    return {"pp": 100*v.mean(), "lo": 100*lo, "hi": 100*hi, "positive_pages": int((v > 1e-12).sum())}


def write(name, rows):
    with (HERE / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    Y, n, labels, groups, archive, order_history = load()
    truth = flip(Y)
    lp = Y * n[:, None]
    assert (lp < 0).all()
    logit = lp - np.log(-np.expm1(lp))
    truth_max = np.where(MASK, truth, -np.inf).max(axis=2)
    can_rank = MASK.sum(axis=1) >= 2
    positive = can_rank & (truth_max > 1e-12)
    beta = Y @ W / 64
    norm = Y.var(axis=1)
    energy = (beta**2 * ORDER).sum(axis=1)
    assert np.all(norm > 0) and np.all(energy > 0)
    rng = np.random.default_rng(20261216)
    controls = []
    for _ in range(20):
        # 6 main effects plus 15 independent directions in the degree-2/3 subspace.
        q = np.linalg.qr(rng.standard_normal((35, 15)), mode="reduced")[0]
        controls.append(np.column_stack([X, W[:, (ORDER >= 2) & (ORDER <= 3)] @ q]))
    aggregate, pages, diagnostics, capacity, control_detail = [], [], [], [], []
    verified, ablation_checks, max_error, max_mse_error = 0, 0, 0., 0.
    free_mismatch = {m:{'runs':0, 'different_alpha':0, 'different_accuracy':0, 'different_nmse':0}
                     for m in MODELS}
    for b in [16, 32, 48] + list(range(17, 32)):
        metrics, coeffs, control_runs = [], {1: [], 2: [], 3: []}, []
        for seed in range(20):
            train = np.sort(np.r_[0, 63, np.random.default_rng(seed).choice(
                                  np.arange(1, 63), b-2, replace=False)])
            test = np.setdiff1d(np.arange(64), train)
            folds = list(KFold(4, shuffle=True, random_state=20261008).split(train))
            held = np.isin(np.arange(64), test)
            eligible = positive & held
            allheld = np.broadcast_to(can_rank & held, positive.shape)
            s_cc = cc(logit, train)
            res = dict(contextcite=score(s_cc, truth, eligible),
                       random=score(np.zeros_like(s_cc), truth, eligible),
                       cc_no_positivity_filter=score(s_cc, truth, allheld))
            losses = []
            for d in (1, 2, 3):
                D = W[:, (ORDER > 0) & (ORDER <= d)]
                pred, coef, cv, df, alpha = ridge(D, Y, train, folds)
                coeffs[d].append(coef)
                losses.append(cv)
                res[f"order{d}"] = score(flip(pred), truth, eligible)
                if d == 2:
                    res["pair_no_positivity_filter"] = score(flip(pred), truth, allheld)
                    # An explicit penalized constant reproduces the first two readers.
                    # All order comparisons, diagnostics and controls use a free intercept.
                    hist = pred.copy()
                    pair_alpha = alpha.copy()
                    nold = groups[MODELS[1]].stop
                    hist[:nold], _, _, _, pair_alpha[:nold] = ridge(D, Y[:nold], train, folds, penalized=True)
                    res["submitted_fit"] = score(flip(hist), truth, eligible)
                    hist_mse = np.square(hist[:,test]-Y[:,test]).mean(axis=1)/norm
                    free_mse = np.square(pred[:,test]-Y[:,test]).mean(axis=1)/norm
                    free_alpha = alpha
                if b == 32:
                    res[f"df{d}"] = df
                    fixed, _, df_fixed = solve(D, Y, train, None)
                    np.testing.assert_allclose(df_fixed, 6., atol=1e-9)
                    res[f"df6_order{d}"] = score(flip(fixed[0]), truth, eligible)
            res["cv12"] = np.where(losses[0] <= losses[1], res["order1"], res["order2"])
            res["cv12_choose_pair"] = (losses[0] > losses[1]).astype(float)
            if b == 32:
                ctrl = []
                for D in controls:
                    pred, _, _, df, _ = ridge(D, Y, train, folds)
                    ctrl.append([score(flip(pred), truth, eligible), df])
                control_runs.append(ctrl)
                res["projected22"], res["df_projected22"] = np.mean(ctrl, axis=0)
            if b in (16, 32, 48):
                compare = [archive[m, p, b, seed] for m, p in labels]
                for j, (ref, (m, p)) in enumerate(zip(compare, labels)):
                    assert ref["train_states"] == train.tolist() and ref["test_states"] == test.tolist()
                    assert ref["methods"]["pairwise"]["n_eligible_states"] == int(eligible[j].sum())
                    assert pair_alpha[j] == ref["ridge_alpha"], (m,p,b,seed,pair_alpha[j],ref["ridge_alpha"],res["order2"][j],ref["methods"]["pairwise"]["selection_accuracy"])
                    ref_mse = ref["methods"]["pairwise"]["prediction_nmse"]
                    max_mse_error = max(max_mse_error, abs(hist_mse[j] - ref_mse))
                    assert max_mse_error < 1e-8
                    audit = free_mismatch[m]
                    audit["runs"] += 1
                    audit["different_alpha"] += int(free_alpha[j] != ref["ridge_alpha"])
                    audit["different_nmse"] += int(abs(free_mse[j] - ref_mse) > 1e-8)
                    audit["different_accuracy"] += int(abs(res["order2"][j] - ref["methods"]["pairwise"]["selection_accuracy"]) > 1e-9)
                    for name, key in [("contextcite", "contextcite"), ("pairwise", "submitted_fit")]:
                        diff = abs(ref["methods"][name]["selection_accuracy"] - res[key][j])
                        assert diff < 1e-9, (m, p, b, seed, name, diff)
                        max_error = max(max_error, diff)
                    verified += 1
                    for d in (1, 2, 3):
                        idx = (m, p, b, seed, d)
                        if idx in order_history:
                            diff = abs(order_history[idx] - res[f"order{d}"][j])
                            assert diff < 1e-9, (m, p, b, seed, d, diff)
                            max_error = max(max_error, diff)
                            ablation_checks += 1
                if b == 32:
                    for key in ("kernelshap", "affine", "reported"):
                        res[key] = np.array([x["methods"][key]["selection_accuracy"] for x in compare])
            metrics.append(res)
        means = {k: np.mean([r[k] for r in metrics], axis=0) for k in metrics[0]}
        basic = {k: v for k, v in means.items() if k in ("contextcite", "random", "order1", "order2", "order3","submitted_fit",
                     "cv12", "cv12_choose_pair", "cc_no_positivity_filter", "pair_no_positivity_filter")}
        if b == 32:
            write("page_controls32", [dict(reader=m, page=p, **{k:v[j] for k,v in means.items()})
                                      for j, (m, p) in enumerate(labels)])
        for j, (m, p) in enumerate(labels):
            pages.append(dict(reader=m, page=p, budget=b, **{k:v[j] for k,v in basic.items()}))
        for m, ix in groups.items():
            rec = dict(reader=m, budget=b, n_pages=ix.stop-ix.start, **{k:v[ix].mean() for k,v in basic.items()})
            rec.update({f"submitted_minus_cc_{t}": v for t,v in interval(
                       means["submitted_fit"][ix] - means["contextcite"][ix]).items()})
            for k in ["contextcite", "order1", "order3", "cv12"]:
                rec.update({f"pair_minus_{k}_{t}": v for t,v in interval(
                    means["order2"][ix] - means[k][ix]).items()})
            aggregate.append(rec)
            if b == 32:
                rec = dict(reader=m, n_pages=ix.stop-ix.start, **{k:v[ix].mean() for k,v in means.items()})
                for upper, lower in [("order2","projected22"), ("df6_order2","df6_order1"),
                                   ("df6_order2","df6_order3"), ("order2","contextcite"),
                                   ("order2","order1"), ("order2","order3")]:
                    rec.update({f"{upper}_minus_{lower}_{t}":v for t,v in interval(means[upper][ix] - means[lower][ix]).items()})
                capacity.append(rec)
                for i, (acc, df) in enumerate(np.mean(control_runs, axis=0)):
                    control_detail.append(dict(reader=m, draw=i, projected22=acc[ix].mean(), df=df[ix].mean()))
            if b in (16, 32, 48):
                for d in (1, 2, 3):
                    co = np.asarray(coeffs[d])[:, ix, :]
                    active = (ORDER > 0) & (ORDER <= d)
                    weighted = ORDER[active]
                    var = co.var(axis=0, ddof=1)
                    estimation = ((co - beta[ix][:,active])**2 * weighted).sum(axis=2).mean(axis=0)
                    omitted = (beta[ix][:,ORDER>d]**2 * ORDER[ORDER>d]).sum(axis=1)
                    variance = (var * weighted).sum(axis=1)
                    bias2 = ((co.mean(axis=0) - beta[ix][:,active])**2 * weighted).sum(axis=1)
                    np.testing.assert_allclose(estimation, bias2 + 19/20 * variance, atol=1e-10)
                    np.testing.assert_allclose((np.square(flip(co[0] @ W[:,active].T)-truth[ix])).sum(axis=2).mean(axis=1),
                          ((co[0]-beta[ix][:,active])**2 * weighted).sum(axis=1) + omitted, atol=1e-10)
                    diagnostics.append(dict(reader=m, budget=b, degree=d, slopes=co.shape[-1],
                        mean_slope_var=var.mean(), sum_slope_var=var.sum(axis=1).mean(),
                        sum_slope_var_over_varA=(var.sum(axis=1)/norm[ix]).mean(),
                        weighted_slope_var_over_energy=(variance/energy[ix]).mean(),
                        est_over_energy=(estimation/energy[ix]).mean(), omitted_over_energy=(omitted/energy[ix]).mean(),
                        error_over_energy=((estimation+omitted)/energy[ix]).mean()))
        print("budget", b, "pair minus CC (pp)", {r["reader"]:round(r["submitted_minus_cc_pp"], 2)
              for r in aggregate if r["budget"] == b}, flush=True)
        if b == 32:
            write("controls32", capacity)
            write("projection_draws32", control_detail)
        write("coefficient_diagnostics", diagnostics)
        write("grid", sorted(aggregate, key=lambda r: (MODELS.index(r["reader"]), r["budget"])))
        write("page_grid", pages)
    assert verified == len(archive) and ablation_checks == len(order_history)
    write("free_intercept_vs_archive", [dict(reader=m, **v) for m,v in free_mismatch.items()])
    write("replay", [dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                matched_archive_runs=verified, matched_order_runs=ablation_checks,
                max_abs_accuracy_error=max_error, max_abs_pair_nmse_error=max_mse_error)])
    write("sources", [dict(source=k, sha256=v) for k,v in SOURCE_HASH.items()])
    crossover = []
    for m in MODELS:
        t = {r["budget"]:r for r in aggregate if r["reader"] == m and r["budget"] <= 32}
        out = {"reader":m, "pages":t[32]["n_pages"]}
        for b in (16, 32):
            for key in ("contextcite","submitted_fit","order2","submitted_minus_cc_pp",
                        "submitted_minus_cc_lo","submitted_minus_cc_hi","pair_minus_contextcite_pp",
                        "pair_minus_contextcite_lo","pair_minus_contextcite_hi","order1","random"):
                out[f"B{b}_{key}"] = t[b][key]
            out[f"B{b}_cv12_minus_cc_pp"] = 100*(t[b]["cv12"] - t[b]["contextcite"])
        for name, metric in [("submitted", "submitted_minus_cc_pp"), ("free", "pair_minus_contextcite_pp")]:
            first = min(b for b in t if t[b][metric] > 0)
            assert all(t[b][metric] > 0 for b in range(first,33))
            out[f"{name}_first_positive_B"] = first
            out[f"{name}_gain_at_first_B_pp"] = t[first][metric]
        crossover.append(out)
    write("crossover", crossover)


if __name__ == "__main__":
    run()
