"""Independent validation of the frozen transfer cohort. Runs offline."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote, urlparse

from lxml import html
from PIL import Image

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen"
INVENTORY = HERE.parents[2] / "rebuttal_4535/cohorts/cohort_inventory.csv"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(url):
    parsed = urlparse(url)
    return parsed.netloc.lower(), unquote(parsed.path.rstrip("/").split("/")[-1]).casefold() if parsed.netloc=="en.wikipedia.org" else parsed.path.rstrip("/")


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC",value).casefold().split())


def hit(value,aliases):
    return all(any(re.search(r"(?<!\w)" + re.escape(normalized(a)) + r"(?!\w)", normalized(value))
                   for a in variant) for variant in aliases)


def main():
    manifest=read(FROZEN/"manifest.json")
    assert sha(INVENTORY)==manifest["excluded_inventory_sha256"]
    for section,root in [("code_and_inputs",HERE),("files",FROZEN)]:
        for path,expected in manifest[section].items():
            assert sha(root/path)==expected,path
    with INVENTORY.open(encoding="utf8") as handle:
        prior={key(row["url"]) for row in csv.DictReader(handle)}
    assert len(prior)==42
    pages,inputs,gold,provenance=[rows(FROZEN/(name+".jsonl")) for name in ["pages","inputs","gold","provenance"]]
    assert len(pages)==len(inputs)==len(gold)==len(provenance)==manifest["n_pages"]==120
    assert len({r["page"] for r in pages})==len({key(r["url"]) for r in pages})==120
    assert not {key(r["url"]) for r in pages}.intersection(prior)
    assert len({p["image_sha256"] for p in provenance})==len({p["source_html_sha256"] for p in provenance})==120
    assert all(len({r["group"] for r in pages[i:i+3]})==3 for i in range(0,120,3))
    pilot = rows(HERE / "pilot/pages.jsonl")
    assert {r["page"]:r for r in pilot}=={r["page"]:r for r in pages[:6]}
    assert len({r["page"] for r in pilot})==6
    cma={str(r["id"]):r for r in read(HERE/"probe/cma-list.json")["data"]}
    nobel={str(r["id"]):r for r in read(HERE/"probe/nobel.json")["laureates"]}
    stats=defaultdict(lambda:defaultdict(Counter))
    counts=Counter()
    sampled={r["page"]:r for r in read(FROZEN / "sampling.json")}
    for row,inp,target,p in zip(pages,inputs,gold,provenance):
        pid=row["page"]
        group=row["group"]
        counts[group]+=1
        assert pid==inp["page"]==target["page"]==p["page"] and row["url"]==p["url"]==p["resolved_url"]
        assert sampled[pid]["status"]=="retained"
        assert set(inp)=={"page","url","group","question","blocks"}
        assert set(target)=={"page","statement","aliases"} and row=={**inp,**target}
        blocks=inp["blocks"]
        assert [x["tag"] for x in blocks]==list(range(1,7))
        assert len({x["text"] for x in blocks if x["type"]=="T"})==5
        assert sum(1 for x in blocks if x["type"]=="I")==1
        assert all(set(x)=={"type","tag","caption","text" if x["type"]=="T" else "image"} for x in blocks)
        assert len(set(p["role_by_tag"]))==6
        img=next(x for x in blocks if x["type"]=="I")
        image=FROZEN/img["image"]
        assert image.resolve().is_relative_to((FROZEN/"images").resolve())
        cache=HERE/"cache"/pid
        assert sha(image)==sha(cache/"original.image")==p["image_sha256"]
        assert sha(cache/"source.html")==p["source_html_sha256"]
        with Image.open(image) as im:
            assert list(im.size)==p["image_size"] and min(im.size)>=80
            im.verify()
        source=html.fromstring((cache/"source.html").read_bytes(),parser=html.HTMLParser(encoding="utf-8"))
        answer=target["aliases"][0][0]
        if pid.startswith("nobel_"):
            birth=" ".join(source.xpath('//p[contains(@class,"born-date")]//text()'))
            assert re.findall(r"(?<!\d)\d{4}(?!\d)",birth)==[answer]
            assert nobel[pid[6:]]["birth"]["date"].startswith(answer)
            assert p["image_url"] in source.xpath("//main//img/@src")
            assert "-portrait-" in p["image_url"]
            role="birth"
        elif pid.startswith("cma_"):
            spec=cma[pid[4:]]
            assert spec["share_license_status"]=="CC0" and spec["images"]["web"]["url"]==p["image_url"]
            assert spec["accession_number"]==row["url"].split("/")[-1]
            assert len(spec["creators"])==1 and spec["creators"][0]["name"]==answer
            assert answer in " ".join(" ".join(source.xpath("//main//text()")).split())
            role="artist"
        else:
            assert pid.startswith("geo_")
            names=source.xpath('//table[contains(@class,"infobox")]//tr[th[starts-with(normalize-space(.),"Capital")]]/td//a[1]/text()')
            assert answer in names,(pid,names)
            assert "Flag_of_" in p["image_url"] and p["image_url"].split("://",1)[1] in " ".join(source.xpath('//table[contains(@class,"infobox")]//img/@src'))
            role="capital"
        assert hit(target["statement"],target["aliases"]) and not hit(row["question"],target["aliases"])
        tags=[t["tag"] for t in blocks if hit(t.get("text",""),target["aliases"])]
        assert tags and p["role_by_tag"].index(role)+1 in tags
        stats[group]["n_lexical_anchors"][len(tags)]+=1
        stats[group]["image_position"][img["tag"]]+=1
        stats[group]["primary_fact_position"][p["role_by_tag"].index(role)+1]+=1
    assert set(counts.values())=={40}
    statuses=[r for r in rows(HERE/"download_log.jsonl") if "outcome" in r]
    assert len({r["page"] for r in statuses})==len(statuses)
    records = []
    for r in statuses:
        d=sampled.get(r["page"],{})
        records.append(dict(page=r["page"],url=r["url"],status=d.get("status","beyond quota cutoff"),
                            download=r["outcome"],reason=r.get("reason",""),time_utc=r["time_utc"]))
    with (HERE/"attempts.csv").open("w",encoding="utf8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    validation=dict(passed=True, manifest_sha256=sha(FROZEN/"manifest.json"),
                    inputs_sha256=sha(FROZEN/"inputs.jsonl"), distinct_transfer_urls=120,
                    n_prior_urls=len(prior),n_overlapping_urls=0,unique_image_hashes=120,
                    attempts=len(records),statuses=Counter(r["status"] for r in records),
                    count_by_group=counts,group_summaries=stats,
                    n_unique_question_strings=len({x["question"] for x in inputs}),
                    n_unique_canonical_answers=len({x["aliases"][0][0] for x in gold}))
    (HERE/"validation.json").write_text(json.dumps(validation,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(json.dumps(validation, indent=2))


if __name__=="__main__":
    main()
