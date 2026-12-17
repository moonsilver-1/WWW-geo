"""Collect further public HTML and images, preserving all attempted candidate outcomes locally."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import re
import threading
import time
from urllib.parse import urljoin, urlparse, unquote
import requests
from lxml import html
from more_sources import INDEX, MORE
from fetch_sources import BASE, CACHE, UA, SEED, digest, read, save

MORECACHE=MORE/"cache"
LOCAL=threading.local()
LOCK=threading.Lock()
PAUSE={}


def initial():
    return [json.loads(s) for s in (BASE/"frozen/pages.jsonl").read_text(encoding="utf8").splitlines()]


def get_candidates(group):
    excluded={x["page"] for x in initial()}
    result={}
    if group=="nobel":
        for r in read(INDEX/"nobel.json")["laureates"]:
            if not r.get("knownName",{}).get("en") or not re.fullmatch(r"\d{4}",r.get("birth",{}).get("year","")) or len(r.get("nobelPrizes",[]))!=1:
                continue
            links=[x["href"] for x in r["nobelPrizes"][0]["links"] if x["href"].endswith("/facts/")]
            if len(links)==1 and links[0].startswith("https://www.nobelprize.org/"):
                result["nobel_"+r["id"]]=(links[0],r)
    elif group=="museum":
        for path in sorted(INDEX.glob("cma_*.json")):
            for r in read(path)["data"]:
                if not r.get("images") or not r["images"].get("web") or r.get("share_license_status")!="CC0" or not r.get("description") or len(r.get("title")or "")>110:
                    continue
                creators=r.get("creators") or []
                unique=(len(creators)==1 and creators[0].get("name") and len(creators[0]["name"].split())>=2 and creators[0].get("role")=="artist" and not creators[0].get("qualifier"))
                if (not unique and not re.fullmatch(r"\d{4}",r.get("creation_date") or "")
                    and not (2<=len((r.get("technique") or "").split())<=5)):
                    continue
                if not r.get("culture") or not r.get("technique") or len(r["description"])<80 or r.get("type")=="Bound Volume":
                    continue
                if not r["images"]["web"]["url"].startswith("https://openaccess-cdn.clevelandart.org/"):
                    continue
                result["cma_"+str(r["id"])]=(r["url"].replace("https://clevelandart.org/","https://www.clevelandart.org/"),r)
    elif group=="animals":
        for name in ["uk_birds","asia_mammals","africa_mammals","us_mammals"]:
            doc=html.fromstring((INDEX/(name+".html")).read_bytes(),parser=html.HTMLParser(encoding="utf-8"))
            nodes=doc.xpath('//table[contains(@class,"wikitable")]//tr/td[1][i][a] | //li[i][a]')
            for node in nodes:
                a=node.xpath("./a[@title][@href]")
                if not a:continue
                a=a[0]
                url=urljoin("https://en.wikipedia.org/wiki/",a.get("href"))
                title=a.get("title")
                latin=" ".join(node.xpath("./i")[0].text_content().split())
                if re.fullmatch("[A-Z][a-z-]+ [a-z-]+",latin) and url.startswith("https://en.wikipedia.org/wiki/") and \
                        not any(v in url for v in ("#","?","File:","Help:","List_of_")) and \
                        title!=latin and len(title)<=65:
                    result["wild_"+digest(url.encode())[:15]]=(url,dict(title=title,latin=latin,listing=name))
    return sorted([(k,v) for k,v in result.items() if k not in excluded],
                  key=lambda x:digest(f"{SEED}/additional/{x[0]}".encode()))


def getfile(root,name,url):
    path=root/name
    metapath=root/(name+".meta.json")
    if path.exists() and metapath.exists():
        return path.read_bytes()
    parsed=urlparse(url)
    assert parsed.scheme=="https" and parsed.hostname in {"www.nobelprize.org","www.clevelandart.org","openaccess-cdn.clevelandart.org","en.wikipedia.org","thumb.wikimedia.org","upload.wikimedia.org"}
    if not hasattr(LOCAL,"session"):
        LOCAL.session=requests.Session()
        LOCAL.session.headers.update(UA)
    remaining=PAUSE.get(parsed.hostname,0)-time.monotonic()
    if remaining>0:time.sleep(remaining)
    r=LOCAL.session.get(url,timeout=(8,17))
    if r.status_code==429:
        PAUSE[parsed.hostname]=time.monotonic()+max(60,int(r.headers.get("Retry-After","60")))
    r.raise_for_status()
    data=r.content
    if name.endswith(".image") and not r.headers.get("Content-Type","").startswith("image/"):
        raise ValueError("invalid image MIME")
    path.write_bytes(data)
    save(metapath,dict(requested=url,resolved=r.url,sha256=digest(data),time_utc=datetime.now(timezone.utc).isoformat()))
    return data


def download(task):
    group,rank,(page,(url,r))=task
    root=MORECACHE/page
    root.mkdir(parents=True,exist_ok=True)
    entry=dict(time_utc=datetime.now(timezone.utc).isoformat(),page=page,group=group,rank=rank,url=url)
    try:
        raw=getfile(root,"source.html",url)
        doc=html.fromstring(raw,parser=html.HTMLParser(encoding="utf-8"))
        if group=="nobel":
            image=doc.xpath('//main//img[contains(@src,"-portrait-")]/@src')[0]
        elif group=="museum":
            image=r["images"]["web"]["url"]
        else:
            choices=doc.xpath('//table[contains(@class,"infobox")]//img[@src]/@src')
            image=next(x for x in choices if "/commons/" in x and re.search(r"\.jpe?g(\?|$)",x,re.I)
                       and not re.search("range|map_|distribution|status_iucn|status_tnc|commons-logo",x,re.I))
        image=urljoin(url,image)
        getfile(root,"original.image",image)
        entry.update(status="cached",image_url=image)
    except Exception as e:
        entry.update(status="skipped",reason=type(e).__name__+" "+str(e)[:250])
    with LOCK:
        with (MORE/(group+"_download.jsonl")).open("a",encoding="utf8") as f:
            f.write(json.dumps(entry,ensure_ascii=False)+"\n")
    time.sleep(.25)
    return entry["status"]=="cached"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=["nobel","museum","animals"])
    p.add_argument("limit",type=int)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--retry",action="store_true")
    args=p.parse_args()
    pool=get_candidates(args.group)
    tasks=[(args.group,j+1,obj) for j,obj in enumerate(pool) if args.start<=j<args.limit and not (MORECACHE/obj[0]/"original.image.meta.json").exists()]
    if not args.retry:
        tasks=[t for t in tasks if not (MORECACHE/t[2][0]).exists()]
    print("frame",len(pool),"new requests",len(tasks),flush=True)
    done=0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for i,ok in enumerate(executor.map(download,tasks),1):
            done+=ok
            if i%25==0:print(args.group,"new complete",done,"attempted",i,flush=True)
    print(args.group,"final",done,"of",len(tasks),flush=True)
