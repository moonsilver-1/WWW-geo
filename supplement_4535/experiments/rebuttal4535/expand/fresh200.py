"""Freeze first 100 eligible records per new frame in preexisting source order."""

import build as b, csv, json, tarfile
from build import BASE, check, text
from collect_more import MORECACHE, get_candidates
from urllib.parse import unquote


def animal(doc, r):
    for el in doc.xpath("//sup|//style|//script"):
        el.drop_tree()
    title = text(doc.xpath("//h1")[0])
    name = r["latin"]
    ps = [text(x) for x in doc.xpath("//p") if len(text(x)) > 75]
    check(title == r["title"] and len(ps) >= 4 and name in ps[0][:220], "invalid entry")
    return (
        f"What is the scientific binomial of the {title} according to this page?",
        f"The scientific name of the {title} is {name}.",
        name,
        [("heading", title)] + [(f"paragraph{i}", p) for i, p in enumerate(ps[:4])],
    )


b.PARSERS.update(animals=animal)
b.TOPICS.update(animals="Wikipedia wildlife")
b.CACHE = MORECACHE
out = BASE.parents[2] / "results/rebuttal4535/fresh200"
(out / "images").mkdir(parents=True, exist_ok=True)
old = list(map(json.loads, (out.parent / "pages.jsonl").read_bytes().splitlines()))
prov = list(
    map(json.loads, (BASE / "frozen964/provenance.jsonl").read_bytes().splitlines())
)
norm = lambda u: unquote(u).rstrip("/").lower()
urls = {
    norm(r["url"])
    for r in old + list(csv.DictReader(b.INVENTORY.open(encoding="utf8")))
} | {norm(p["resolved_url"]) for p in prov}
qs = {p["question"] for p in old}
images = {p["image_sha256"] for p in prov}
rows = []
meta = []
for g, start in [("animals", 600), ("nobel", 480)]:
    n = 0
    for rank, (page, (url, r)) in enumerate(
        get_candidates(g)[start : start + 215], start + 1
    ):
        try:
            item, pr, raw, path = b.extract(g, page, url, r)
        except (
            ValueError,
            KeyError,
            AssertionError,
            IndexError,
            StopIteration,
            FileNotFoundError,
            RuntimeError,
        ):
            continue
        keys = {norm(url), norm(pr["resolved_url"])}
        if keys & urls or item["question"] in qs or pr["image_sha256"] in images:
            continue
        urls.update(keys)
        qs.add(item["question"])
        images.add(pr["image_sha256"])
        rows.append(item)
        meta.append(dict(pr, rank=rank))
        n += 1
        (out / path).write_bytes(raw)
        if n == 100:
            break
    print(g, n, flush=True)
if len(rows) != 200:
    raise SystemExit(1)
assert not set(p["page"] for p in old) & set(p["page"] for p in rows)
for file, data in [
    ("pages", rows),
    ("provenance", meta),
    ("inputs", [{k: r[k] for k in ["page", "question", "blocks"]} for r in rows]),
    ("targets", [dict(page=r["page"], statement=r["statement"]) for r in rows]),
]:
    path = out / (file + ".jsonl")
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data).encode()
    if path.exists():
        assert raw == path.read_bytes()
    else:
        path.write_bytes(raw)
with tarfile.open(out / "data.tar", "w") as t:
    for f in ["inputs.jsonl", "targets.jsonl"] + [
        next(b["image"] for b in r["blocks"] if b["type"] == "I") for r in rows
    ]:
        t.add(out / f, arcname=f)
print(b.digest((out / "pages.jsonl").read_bytes()))
