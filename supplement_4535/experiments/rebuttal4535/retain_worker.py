"""Model-only inputs. Each comparison uses the same 32 queries and one shared draft."""

import sys, json, hashlib
from pathlib import Path
import torch
from PIL import Image
from odd_select import ids

torch.cuda.set_per_process_memory_fraction(0.75 if sys.argv[1] == "qwen3vl8b" else 0.45)
import qa_engine as eng

SYSTEM = "Answer the question using only the supplied evidence. Give only the shortest complete answer, without citations or explanations. If the evidence is insufficient, reply exactly INSUFFICIENT EVIDENCE."


def direct(blocks, q, answer=None):
    content = [dict(type="text", text="Evidence\n")]
    for b in blocks:
        if b["type"] == "I":
            content.append(dict(type="image", image=b["image"]))
            content.append(dict(type="text", text="\n\n"))
        else:
            content.append(dict(type="text", text=b["text"] + "\n\n"))
    if not blocks:
        content.append(dict(type="text", text="(none)\n\n"))
    content.append(dict(type="text", text="Question: " + q + "\nGive only the answer."))
    result = [dict(role="system", content=SYSTEM), dict(role="user", content=content)]
    if answer is not None:
        result.append(dict(role="assistant", content=answer))
    return result


eng.blocks_to_messages = direct

data = Path("data964")
out = Path("results/odd32_v1") / eng.key
out.mkdir(parents=True, exist_ok=True)
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
files = [
    "odd_worker.py",
    "odd_select.py",
    "definition_form.py",
    "qa_engine.py",
    "vendor_inputs.py",
    "selectors_qa.py",
]
signature = sha("".join((Path("src") / f).read_text() for f in files))
assert signature == (out.parent / "protocol.sha").read_text().strip()
pool = sorted(
    map(json.loads, (data / "inputs.jsonl").read_text().splitlines()),
    key=lambda p: sha("odd32-v1:" + p["page"]),
)
assert len(pool) == len(set(p["page"] for p in pool)) == 1000
"""Supplement odd_worker.py with shared-draft deletion and regularized retention."""
import numpy as np
from odd_select import X, pairids, pairs
from score_qa import score_answer


def choose(y):
    b = X[ids].T @ np.asarray(y) / 32
    a = X[:, :7] @ b[:7]
    q = X[:, 7:] @ b[7:]
    # Orthogonal design: diagonal leverage is constant. Exact LOO prediction MSE.
    grid = [0, 0.125, 0.25, 0.5, 0.75, 1.0]
    losses = [
        np.mean(((y - a[ids] - t * q[ids]) / (1 - (7 + 15 * t) / 32)) ** 2)
        for t in grid
    ]
    t = grid[np.argmin(losses)]
    scores = {"retain": a + q, "cv": a + t * q, "half": a + 0.5 * q, "add": a}
    picked = {k: pairs[np.argmax(v[pairids])] for k, v in scores.items()}
    drop = scores["retain"][63] - scores["retain"][63 - (32 >> np.arange(6))]
    picked["remove"] = tuple(sorted(np.argsort(-drop, kind="stable")[:2].tolist()))
    return picked, t


def robust(y, nref):
    from odd_select import bits
    from selectors_qa import _contextcite

    b = X[ids].T @ y / 32
    preds = dict(
        pair=X @ b, add=X[:, :7] @ b[:7], cc=bits @ _contextcite(y, ids, nref)[0]
    )
    singles = 32 >> np.asarray(pairs)
    # Optimize worst support among intact pair and either one-block fallback.
    # Break ties by intact support then fixed lexicographic order.
    result = {}
    for k, v in preds.items():
        w = np.minimum(v[pairids], v[singles].min(axis=1))
        result[k] = pairs[
            np.argmax(np.where(w >= w.max() - 1e-10, v[pairids], -np.inf))
        ]
    return result


source = out
stress = "--stress" in sys.argv
dest = Path("results/retain_stress" if stress else "results/retain_v2") / eng.key
dest.mkdir(parents=True, exist_ok=True)
labels = {p["page"]: p for p in map(json.loads, open("offline/pages.jsonl"))}
assert len(labels) == 1000
new = 0
with torch.inference_mode():
    for j, p in enumerate(pool):
        name = sha(p["page"]) + ".json"
        target = dest / name
        if target.exists():
            continue
        r = json.loads((source / name).read_text())
        assert (
            r["signature"] == signature
            and r["page"] == p["page"]
            and r["states"] == ids.tolist()
            and r["revision"] == eng.rev
        )
        cache = {tuple(z): r["answers"][k] for k, z in r["masks"].items()}
        picks, t = choose(np.asarray(r["reference"]))
        for k in ["retain", "add"]:
            assert picks[k] == tuple(
                r["masks"]["plain_" + ("pair" if k == "retain" else "add")]
            )
        picks["cc"] = tuple(r["masks"]["plain_cite"])
        if stress:
            prev = json.loads((Path("results/retain_v2") / eng.key / name).read_text())
            assert prev["page"] == p["page"]
            cache.update(
                {tuple(z): prev["answers"][k] for k, z in prev["picks"].items()}
            )
            picks = robust(np.asarray(r["reference"]), r["nref"])
        extra = sorted(set(picks.values()) - set(cache))
        if extra:
            eng.page = p["page"]
            eng.q = p["question"]
            eng.blocks = p["blocks"]
            eng.idx = next(i for i, b in enumerate(eng.blocks) if b["type"] == "I")
            with Image.open(data / eng.blocks[eng.idx]["image"]) as im:
                eng.im = im.convert("RGB")
            for z in extra:
                cache[z] = eng.generate(z)
            new += len(extra)
        ans = {k: cache[z] for k, z in picks.items()}
        ans["full"] = r["answers"]["full"]
        lab = labels[p["page"]]
        metrics = {
            k: score_answer(v, lab["aliases"], lab["statement"]) for k, v in ans.items()
        }
        tmp = target.with_suffix(".part")
        tmp.write_text(
            json.dumps(
                dict(
                    page=p["page"],
                    model=eng.key,
                    t=t,
                    picks=picks,
                    answers=ans,
                    extra=len(extra),
                    metrics=metrics,
                )
            )
        )
        tmp.replace(target)
        if j % 100 == 0:
            print(j, new)
print("COMPLETE", eng.key, new)
