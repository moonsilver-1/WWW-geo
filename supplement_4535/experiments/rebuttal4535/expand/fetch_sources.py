"""Cache public English records only, before inference. No model interactions."""
import argparse, concurrent.futures, datetime, hashlib, json, re, time
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from threading import Lock

from bs4 import BeautifulSoup
import requests

BASE = Path(__file__).resolve().parent
PROBE, CACHE = BASE / "probe", BASE / "cache"
UA = {"User-Agent":"EvidenceQASampling/1.0 (academic study of multimodal Web QA; noncommercial)"}
COUNTRIES = """Argentina Australia Austria Bangladesh Belgium Bhutan Botswana Brazil Bulgaria Cambodia Canada Chile China Colombia Croatia Cuba Czech_Republic Denmark Ecuador Estonia Ethiopia Finland France Georgia_(country) Germany Greece Hungary Iceland India Indonesia Ireland Israel Italy Jamaica Japan Jordan Kazakhstan Kenya Laos Latvia Lithuania Luxembourg Madagascar Malaysia Mexico Mongolia Morocco Nepal New_Zealand Nigeria Norway Pakistan Panama Paraguay Peru Philippines Poland Portugal Romania Rwanda Serbia Singapore Slovakia Slovenia South_Korea Spain Sweden Switzerland Thailand Tunisia Turkey Uganda Ukraine United_Kingdom United_States Uruguay Vietnam Zambia Zimbabwe Albania Armenia Azerbaijan Belarus Costa_Rica Cyprus Lebanon Oman Qatar Saudi_Arabia Sierra_Leone Tanzania South_Sudan Sudan Angola Cameroon South_Africa Liberia Ghana Egypt Namibia Senegal Guatemala Honduras South_Korea Ecuador Hungary Venezuela""".split()
# Exclude candidates with particularly ambiguous capital conventions or title-answer duplication.
EXCLUDE = {"South_Africa","Israel","Malaysia","Indonesia","Singapore","Switzerland","Luxembourg","Ireland","Sudan"}
SEED = 20261217
LOCK = Lock()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def log(data):
    with LOCK:
        with (BASE / "download_log.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **data)) + "\n")


def fetch(path, url):
    if path.is_file():
        return path.read_bytes()
    if not url.startswith("https://"):
        raise ValueError("URL must be https")
    r=requests.get(url,headers=UA,timeout=(8,20))
    log(dict(page=path.parent.name, file=path.name, requested=url, resolved=r.url, status=r.status_code,
             n_bytes=len(r.content), sha256=digest(r.content)))
    r.raise_for_status()
    if path.suffix == ".html" and "html" not in r.headers.get("Content-Type",""):
        raise ValueError("No HTML")
    if path.suffix == ".image" and "image/" not in r.headers.get("Content-Type",""):
        raise ValueError("No image")
    path.write_bytes(r.content)
    save(path.with_name(path.name + ".meta.json"),dict(requested=url,resolved=r.url,sha256=digest(r.content)))
    return r.content


def candidates(group):
    records = {}
    if group == "nobel":
        for r in read(PROBE/"nobel.json")["laureates"]:
            if "knownName" not in r or not re.fullmatch(r"\d{4}",r.get("birth",{}).get("year","")) or len(r.get("nobelPrizes",[]))!=1:
                continue
            urls=[x["href"] for x in r["nobelPrizes"][0]["links"] if x["href"].endswith("/facts/")]
            if len(urls)==1:
                records["nobel_"+r["id"]]=(urls[0],r)
    elif group == "museum":
        for path in sorted(PROBE.glob("cma-list*.json")):
            for r in read(path)["data"]:
                actors=r["creators"]
                if (r.get("share_license_status")!="CC0" or not r.get("description") or
                    not r.get("images",{}).get("web") or len(actors)!=1 or actors[0].get("role")!="artist" or
                    actors[0].get("qualifier") or not actors[0].get("name") or len(actors[0]["name"].split()) < 2
                    or actors[0]["name"].casefold() in r["title"].casefold() or len(r["title"])>120):
                    continue
                records["cma_"+str(r["id"])]=(r["url"].replace("https://clevelandart.org/", "https://www.clevelandart.org/"),r)
    elif group == "country":
        for title in set(COUNTRIES).difference(EXCLUDE):
            records["geo_"+title.split("(")[0].rstrip("_").lower()]=("https://en.wikipedia.org/wiki/"+title, {"title":title})
    return sorted(records.items(),key=lambda r:digest(f"{SEED}/{r[0]}".encode()))


def download(spec):
    page,(url,data) = spec
    root = CACHE / page
    root.mkdir(exist_ok=True,parents=True)
    try:
        html=fetch(root/"source.html",url)
        soup=BeautifulSoup(html,"lxml")
        if page.startswith("cma_"):
            image=data["images"]["web"]["url"]
        elif page.startswith("nobel_"):
            tag=soup.select_one('main img[src*="portrait"]') or soup.select_one('meta[property="og:image"]')
            image=urljoin(url, tag.get("src",tag.get("content")))
        else:
            flags=[i for i in soup.select("table.infobox img[src]") if "Flag_of_" in i["src"]]
            image=urljoin(url,flags[0]["src"])
        raw=fetch(root/"original.image",image)
        log(dict(page=page, url=url, outcome="cached"))
        print("OK",page,len(html),len(raw),flush=True)
    except Exception as e:
        log(dict(page=page, url=url, outcome="skipped", reason=str(e)[:300]))
        print("ERROR",page,str(e)[:130],flush=True)
    time.sleep(.5)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("group",choices=["nobel","museum","country"])
    ap.add_argument("limit",type=int)
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    tasks=candidates(args.group)
    print("eligible",len(tasks),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download,tasks[args.start:args.limit]))
