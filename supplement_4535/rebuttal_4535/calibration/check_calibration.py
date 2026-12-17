"""Reproduce Table 3 of submission 4535 and audit sensitivity to calibration.

From the project root run: python rebuttal_4535/calibration/check_calibration.py
Only NumPy and the standard library are required. No training or inference.
"""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "results" / "www"
READERS = {
    "qwen3vl8b": "Qwen3-VL", "internvl35_8b": "InternVL3.5",
    "smolvlm2_22b": "SmolVLM2", "pixtral12b": "Pixtral", "phi4vision15b": "Phi-4-RV",
}
# n, zero scales W/R (Appendix A), kappa, (total, inconsistency, alignment) W then R.
TABLE3 = {
    "Qwen3-VL": (11, 2, 0, .607, .9597, .0236, .9361, .9081, .0519, .8562),
    "InternVL3.5": (10, 8, 4, .553, .9968, .0018, .9950, .9063, .0491, .8571),
    "SmolVLM2": (8, 5, 5, .447, .9993, .0003, .9989, .9992, .0003, .9989),
    "Pixtral": (11, 3, 3, .605, .9542, .0276, .9265, .9565, .0261, .9303),
    "Phi-4-RV": (7, 3, 3, .594, .9897, .0060, .9837, .9672, .0187, .9484),
}
STATES = list(product((-1, 1), repeat=6))
# Column i holds the 32 oriented edges parallel to coordinate i. Each unique
# edge represents both endpoints in E_x sum_i, with total weight 1/32.
LOW = np.array([[j for j, x in enumerate(STATES) if x[i] < 0] for i in range(6)]).T
HIGH = LOW + (1 << np.arange(5, -1, -1))
D = ((np.eye(64)[HIGH] - np.eye(64)[LOW]) / 2).reshape(192, 64)
Q, _ = np.linalg.qr(D[:, 1:])  # fix potential at the all-absent state to zero
assert np.linalg.matrix_rank(D) == Q.shape[1] == 63


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(y):
    return (Q @ (Q.T @ y.ravel())).reshape(y.shape)


def inner(a, b):
    return float((a * b).sum() / 32)


def sq(a):
    return inner(a, a)


def diagnose(h, d):
    hc, dc = h - h.mean(axis=0), d - d.mean(axis=0)
    H2, T2, q = sq(hc), sq(dc), inner(hc, dc)
    if min(H2, T2) <= 1e-12:
        return None
    rho = q / np.sqrt(H2 * T2)
    alpha = max(0., q) / H2
    kappa = sq(hc - project(hc)) / H2
    row = dict(H2=H2, T2=T2, q=q, kappa=kappa, rho_signed=rho,
               rho_plus=max(0., rho), rho_plus_sq=max(0., rho)**2, alpha=alpha)
    for name, scale in (("fit", alpha), ("alpha1", 1.), ("lambda1", np.sqrt(T2 / H2))):
        # Refit all six offsets for each scale. lambda = alpha*H/T.
        f = scale * hc
        p = project(f)
        total, inc, align = sq(f - dc)/T2, sq(f - p)/T2, sq(p - dc)/T2
        lam = scale * np.sqrt(H2 / T2)
        np.testing.assert_allclose([total, total, inc],
                                   [inc + align, 1 + lam**2 - 2 * rho * lam, lam**2 * kappa],
                                   rtol=1e-10, atol=1e-12)
        row.update({name+"_total": total, name+"_inc": inc, name+"_align": align})
    assert abs(row["fit_total"] - (1 - row["rho_plus_sq"])) < 1e-12
    assert row["fit_total"] >= kappa - 1e-12
    return row


def save(name, rows):
    with (HERE / (name + ".csv")).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(reader, span, pages):
    group = [r for r in pages if r["reader"] == reader and r["span"] == span]
    s = dict(reader=reader, span=span, n=len(group), zeros=sum(r["alpha"] == 0 for r in group))
    for key in group[0]:
        if key in ("reader", "page", "span"):
            continue
        vals = [r[key] for r in group]
        s[key] = np.mean(vals)
        if key in ("alpha", "rho_plus"):
            for p, x in zip(("min", "q25", "median", "q75", "max"), np.percentile(vals, [0,25,50,75,100])):
                s[f"{key}_{p}"] = x
    for tag in ("fit", "alpha1", "lambda1"):
        s[tag+"_align_share"] = s[tag+"_align"] / s[tag+"_total"]
    expected = TABLE3[reader]
    assert s["n"] == expected[0] and s["zeros"] == expected[1 if span == "W" else 2]
    assert round(s["kappa"], 3) == expected[3]
    start = 4 if span == "W" else 7
    assert tuple(round(s["fit_"+k], 4) for k in ("total","inc","align")) == expected[start:start+3]
    return s


def check_smol_coverage(raw, manifest):
    """Separate missing outputs from an empty active set in Figure 4."""
    figure_source = ROOT / "paper" / "figure_code" / "outputs" / "crossmodel_diagnostics_source.csv"
    manifest[figure_source.name] = digest(figure_source)
    with figure_source.open(encoding="utf-8") as f:
        gaps = {(r["page"], r["channel"]): r["gap"] for r in csv.DictReader(f)
                if r["model"] == "smolvlm2_22b" and r["budget"] == "32"}
    coverage = []
    for split, page in sorted({(r["split"], r["page"]) for r in raw}):
        page_rows = [r for r in raw if r["page"] == page]
        assert len(page_rows) == len({tuple(r["state"]) for r in page_rows}) == 64
        valid = [r["p"] for r in page_rows if r["parse_ok"] is True]
        complete = len(valid) == 64
        vmax, active = None, None
        if complete:
            var = np.var(valid, axis=0)
            vmax, active = var.max(), np.count_nonzero(var > .01)
        status = "development"
        if split == "transfer":
            status = "incomplete" if not complete else ("defined" if active else "no_active_unit")
            for channel in ("A_j", "A_reference"):
                assert bool(gaps[page, channel]) == (status == "defined")
        coverage.append(dict(split=split, page=page, n_valid=len(valid), complete=complete,
                             max_credit_variance=vmax, active_credits=active, fig4=status))
    assert len(coverage) == 18 and sum(r["n_valid"] for r in coverage) == 1118
    assert sum(r["complete"] for r in coverage) == 11
    transfer = [r for r in coverage if r["split"] == "transfer"]
    assert sum(r["n_valid"] for r in transfer) == 747 and sum(r["complete"] for r in transfer) == 10
    assert sum(r["fig4"] == "defined" for r in transfer) == 8
    save("smol_coverage", coverage)


def main():
    reference = DATA / "decomposition_audit_20261015.json"
    archive = json.loads(reference.read_text(encoding="utf-8"))
    assert archive["passed"]
    old = {(r["model"],r["page"],r["channel"]):r for r in archive["rows"]}
    hashes = {Path(f).name: h for f,h in archive["source_sha256"].items()}
    manifest = {reference.name: digest(reference)}
    pages, summary, coverage = [], [], []
    for model, reader in READERS.items():
        path = DATA / (model + ".jsonl")
        manifest[path.name] = digest(path)
        assert manifest[path.name] == hashes[path.name]
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if model == "smolvlm2_22b":
            check_smol_coverage(raw, manifest)
        table = {(r["page"], tuple(r["state"])): r for r in raw if r["split"] == "transfer"}
        assert len(table) == sum(r["split"] == "transfer" for r in raw) == 12 * 64
        for page in sorted({p for p,x in table}):
            rows = [table[page,x] for x in STATES]
            assert len({r["statement"] for r in rows}) == 1
            valid = sum(r["parse_ok"] is True for r in rows)
            coverage.append(dict(reader=reader, page=page, valid_credits=valid, eligible_spans=""))
            if valid != 64:
                continue
            scores = np.array([r["p"] for r in rows])
            h = scores[HIGH, np.arange(6)]
            assert h.shape == (32, 6) and ((h >= 0) & (h <= 1)).all()
            for channel, span in (("A_j","W"), ("A_reference","R")):
                A = np.array([r[channel] for r in rows])
                metrics = diagnose(h, (A[HIGH] - A[LOW])/2)
                if metrics is None:
                    continue
                coverage[-1]["eligible_spans"] += span
                ref = old[model, page, channel]
                for key in ("alpha", "H2", "T2", "kappa", "fit_total", "fit_inc", "fit_align"):
                    other = {"fit_total":"total_over_T2", "fit_inc":"inconsistency_over_T2",
                             "fit_align":"alignment_over_T2"}.get(key, key)
                    np.testing.assert_allclose(metrics[key], ref[other], rtol=1e-10, atol=1e-12)
                pages.append(dict(reader=reader, page=page, span=span, **metrics))
        for span in ("W","R"):
            summary.append(summarize(reader, span, pages))
    save("by_page", pages)
    save("by_reader", summary)
    save("coverage", coverage)
    (HERE/"source_sha256.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(f"Verified {len(pages)} page-span fits, Table 3 and Appendix A zero counts.")
    print("reader span n zeros alpha rho+ E[rho+^2] fit_Inc/Align alpha1_Inc/Align lambda1_Inc/Align")
    for r in summary:
        print(r["reader"], r["span"], r["n"], r["zeros"],
              *(f"{r[k]:.6f}" for k in ("alpha","rho_plus","rho_plus_sq","fit_inc","fit_align",
                                          "alpha1_inc","alpha1_align","lambda1_inc","lambda1_align")))


if __name__ == "__main__":
    main()
