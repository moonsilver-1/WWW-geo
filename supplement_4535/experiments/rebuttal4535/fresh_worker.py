"""Model-only inputs. Each comparison uses the same 32 queries and one shared draft."""

import sys, json, time, hashlib
from pathlib import Path
import torch
from PIL import Image
from odd_select import bits, ids
from score_qa import TAGS
from vendor_inputs import reference_text

helper = "--reverse" in sys.argv
torch.cuda.set_per_process_memory_fraction(
    0.75 if sys.argv[1] == "qwen3vl8b" else 0.33 if helper else 0.45
)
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


original = eng.blocks_to_messages
import numpy as np
from odd_select import X, pairids, pairs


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


def score(draft):
    def tokens(text):
        return eng.encode([eng.blocks], [eng.im], text).input_ids[0]

    prefix = tokens(None)
    full = tokens(draft)
    assert torch.equal(full[: len(prefix)], prefix)
    suffix = full[len(prefix) :]
    ref = eng.proc.tokenizer(reference_text(eng.key, draft), add_special_tokens=False)[
        "input_ids"
    ]
    assert ref and suffix[: len(ref)].tolist() == ref
    n = len(suffix)
    scores = {}

    def batch(ss, img):
        kept = [[b for b, bit in zip(eng.blocks, bits[i]) if bit] for i in ss]
        enc = eng.encode(kept, [eng.im] * len(ss) if img else [], draft)
        assert (enc.input_ids[:, -n:] == suffix).all()
        tokens = int(enc.attention_mask.sum())
        enc = enc.to("cuda")
        logits = (
            eng.model(**enc, use_cache=False, logits_to_keep=n + 1)
            .logits[:, -n - 1 : -1]
            .float()
        )
        v = (
            torch.log_softmax(logits, -1)
            .gather(2, enc.input_ids[:, -n:, None])
            .squeeze(2)
        )
        answer = torch.stack([v[:, : len(ref)].mean(1), v.mean(1)], 1).tolist()
        cost.append(tokens)
        return answer

    step = 4
    for image in [False, True]:
        order = [int(i) for i in ids if bool(bits[i, eng.idx]) == image]
        while order:
            ss = order[:step]
            try:
                vv = batch(ss, image)
                scores.update(zip(ss, vv))
                order = order[len(ss) :]
            except torch.cuda.OutOfMemoryError:
                if step == 1:
                    raise
                step //= 2
                torch.cuda.empty_cache()
    return dict(
        states=ids.tolist(),
        reference=[scores[i][0] for i in ids],
        whole=[scores[i][1] for i in ids],
        nref=len(ref),
        batch=step,
    )


from selectors_qa import _contextcite


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    v = fn()
    torch.cuda.synchronize()
    return v, time.perf_counter() - t


def decode(mask):
    bs = [b for i, b in enumerate(eng.blocks) if i in mask]
    enc = eng.encode([bs], [eng.im] if eng.idx in mask else []).to("cuda")
    n = enc.input_ids.shape[1]
    out = eng.model.generate(**enc, max_new_tokens=128, do_sample=False)
    tokens = out[0, n:]
    return dict(
        text=eng.proc.tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        inputs=n,
        outputs=len(tokens),
    )


def one(p):
    eng.page = p["page"]
    eng.q = p["question"]
    eng.blocks = p["blocks"]
    eng.idx = next(i for i, b in enumerate(eng.blocks) if b["type"] == "I")
    with Image.open(data / eng.blocks[eng.idx]["image"]) as im:
        eng.im = im.convert("RGB")
    eng.blocks_to_messages = direct
    full, tf = timed(lambda: decode(range(6)))
    draft = " ".join(TAGS.sub(" ", full["text"]).split()) or "INSUFFICIENT EVIDENCE"
    cost.clear()
    r, ts = timed(lambda: score(draft))
    y = np.asarray(r["reference"])
    (masks, t), tp = timed(lambda: choose(y))

    def context():
        co = _contextcite(y, ids, r["nref"])[0]
        return pairs[np.argmax((bits @ co)[pairids])]

    masks["cc"], tc = timed(context)
    picks = {k: masks[k] for k in ["cv", "cc", "retain", "add"]}
    cache = {z: timed(lambda: decode(z)) for z in sorted(set(picks.values()))}
    qa = dict(
        full=full,
        tf=tf,
        ts=ts,
        tp=tp,
        tc=tc,
        score_tokens=sum(cost),
        answers={k: cache[z] for k, z in picks.items()},
        picks=picks,
        t=t,
        **r,
    )
    eng.blocks_to_messages = original
    cube, seconds = timed(lambda: eng.score(target[p["page"]], list(range(64))))
    return dict(
        model=eng.key, page=p["page"], revision=eng.rev, qa=qa, seconds=seconds, **cube
    )


data = Path("fresh200")
out = Path("results/fresh200") / eng.key
out.mkdir(exist_ok=True, parents=True)
target = {
    r["page"]: r["statement"] for r in map(json.loads, open(data / "targets.jsonl"))
}
pool = sorted(
    map(json.loads, open(data / "inputs.jsonl")),
    key=lambda p: hashlib.sha256(p["page"].encode()).digest(),
)
assert len(target) == len(pool) == 200
cost = []
with torch.inference_mode():
    tasks = list(enumerate(pool))
    if "--middle" in sys.argv:
        tasks.sort(key=lambda x: abs(x[0] - 110))
    elif helper:
        tasks.reverse()
    for j, p in tasks:
        f = out / (p["page"] + ".json")
        if f.exists():
            continue
        if (
            helper
            and torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
            < 13 * 1024**3
        ):
            break
        start = time.monotonic()
        r = one(p)
        tmp = f.with_suffix(
            ".middle" if "--middle" in sys.argv else ".reverse" if helper else ".part"
        )
        tmp.write_text(
            json.dumps(
                dict(r, position=j, helper=helper, middle="--middle" in sys.argv)
            )
        )
        if not f.exists():
            tmp.replace(f)
        print(j, p["page"], round(time.monotonic() - start, 2), len(cost))
