"""Build a frozen cohort solely from cached inputs. No model output is read."""
import argparse
from collections import Counter
import csv
import json
from io import BytesIO
import re
import unicodedata
from pathlib import Path
from html import unescape
from lxml import html
from PIL import Image

from fetch_sources import BASE, CACHE, PROBE, SEED, candidates, digest, read, save

ORDER = ["nobel", "museum", "country"]
TOPICS = {"country":"Wikipedia geography", "museum":"Cleveland Museum of Art", "nobel":"Nobel Prize"}
INVENTORY = BASE.parents[2] / "rebuttal_4535/cohorts/cohort_inventory.csv"


def check(test, message):
    if not test:
        raise ValueError(message)


def clean(text):
    t = " ".join(unescape(text).replace("\ufeff","").split())
    return re.sub(r"\s+([,.;!?)])", r"\1", t).replace("( ","(")


def text(node):
    return clean(" ".join(node.itertext()))


def excerpt(t, limit=365):
    if len(t) <= limit:
        return t
    stops = list(re.finditer(r"[.!?](?=\s)", t[:limit]))
    if stops and stops[-1].end() >= 65:
        return t[:stops[-1].end()]
    return t[:limit].rsplit(" ", 1)[0]


def aliases(answer):
    plain = "".join(c for c in unicodedata.normalize("NFKD",answer) if not unicodedata.combining(c))
    values = [answer, plain]
    if answer=="Washington, D.C.":
        values += ["Washington DC","Washington, DC","Washington D.C."]
    if answer=="Mexico City":
        values += ["Ciudad de México","Ciudad de Mexico"]
    if answer=="Kyiv":
        values.append("Kiev")
    if answer=="Paul Cezanne":
        values.append("Paul Cézanne")
    return [list(dict.fromkeys(values))]


def parse_nobel(doc,r):
    title=text(doc.xpath("//main//h1")[0])
    check(title == r["knownName"]["en"],"Nobel title differs from API")
    ps=[text(p) for p in doc.xpath("//main//p")]
    born=next(t for t in ps if t.startswith("Born:"))
    year=r["birth"]["year"]
    check(re.findall(r"\b\d{4}\b",born)==[year],"birth year mismatch")
    summary=ps[ps.index(born)-1]
    check(r["nobelPrizes"][0]["awardYear"] in summary,"award details missing")
    motive=next(p for p in ps if p.startswith("Prize motivation:"))
    detail=next((p for p in ps if p.startswith(("Affiliation","Residence at","Role:","Died:"))),None)
    detail=detail or next(p for p in ps if p.startswith("Prize share:"))
    question=f"In what year was {title} born?"
    statement=f"{title} was born in {year}."
    fields=[("source_heading",title),("birth",born),("award",summary),("background",detail),("motivation",motive)]
    return question,statement,year,fields


def parse_museum(doc,r):
    main=doc.xpath("//main")[0]
    source=text(main)
    title=text(main.xpath(".//h3")[0])
    check(title==clean(r["title"]),"CMA title differs from API")
    name=clean(r["creators"][0]["name"])
    check("Public Domain" in source and r["accession_number"] in source,"CMA number or status mismatch")
    i=source.index(name)
    check(i<500,"artist not in initial metadata")
    artist=source[i:source.index(" Culture ",i)]
    check(len(artist)<220,"CMA artist line too long")
    medium="Medium "+clean(r["technique"])
    culture="Culture "+clean(r["culture"][0])
    check(medium in source and culture in source,"CMA medium or culture mismatch")
    description=source.split(" Description ",1)[1]
    description=re.split(r" (?:Provenance|Inscriptions|Citations|Exhibition history|Explore Further|Related Content|Back to Artwork View|Download Print|See Also|Additional Resources|Artwork Details|Exhibition History|More About This Artwork|Videos) ",description)[0]
    check(len(description)>50,"CMA description too short")
    check(name.casefold() not in title.casefold(),"creator in artwork title")
    question=f"Which artist does the Cleveland Museum of Art list for “{title}”? Give the full name."
    statement=f"The museum lists {name} as the artist of “{title}”."
    fields=[("source_heading",title),("artist",artist),("medium",medium),("culture",culture),("description",description)]
    return question,statement,name,fields


def parse_country(doc,r):
    for n in doc.xpath("//sup|//style|//script"):
        n.drop_tree()
    title=text(doc.xpath("//h1")[0])
    check(title==r["title"].replace("_"," "),"Wikipedia title redirect")
    rows=doc.xpath('//table[contains(concat(" ",normalize-space(@class)," ")," infobox ")]//tr[th]')
    row=next(x for x in rows if text(x.xpath("./th")[0]).startswith("Capital"))
    header=text(row.xpath("./th")[0])
    check(header.lower() in ("capital","capital and largest city","capital and largest city of the country"),"nonstandard capital row")
    city=text(row.xpath("./td//a[@href]")[0])
    check(2<len(city)<40 and not re.search(r"[\d°]",city),"invalid city")
    check(city not in ("City","Capital","Largest city") and city.casefold()!=title.casefold(),"city title duplicate")
    rowtext=text(row)
    check(rowtext.startswith(header+" "+city),"capital label and city not adjacent")
    ps=doc.xpath('//div[contains(concat(" ",normalize-space(@class)," ")," mw-parser-output ")]/p | //div[contains(concat(" ",normalize-space(@class)," ")," mw-parser-output ")]/section/p')
    paragraphs=[t for t in (text(p) for p in ps) if len(t)>80]
    check(len(paragraphs)>=3,"insufficient Wikipedia paragraphs")
    question="What is the capital city of the country represented by the flag on this page?"
    country="the "+title if title in ("United Kingdom","United States","Philippines") else title
    statement=f"The capital of {country} is {city.rstrip('.')}."
    fields=[("source_heading",title),("capital",header+" "+city)]+[(f"paragraph_{i+1}",p) for i,p in enumerate(paragraphs[:3])]
    return question,statement,city,fields


PARSERS={"country":parse_country,"nobel":parse_nobel,"museum":parse_museum}


def extract(group,page,url,record):
    root=CACHE/page
    check((root/"original.image.meta.json").exists(),"source image unavailable")
    raw=(root/"original.image").read_bytes()
    source=(root/"source.html").read_bytes()
    image_meta=read(root/"original.image.meta.json")
    html_meta=read(root/"source.html.meta.json")
    check(digest(raw)==image_meta["sha256"] and digest(source)==html_meta["sha256"],"cache hash mismatch")
    check(html_meta["requested"]==url,"incorrect page")
    with Image.open(BytesIO(raw)) as image:
        image.load()
        check(image.format in ("JPEG","PNG") and min(image.size)>=80,"invalid image")
        suffix="jpg" if image.format=="JPEG" else "png"
        size=image.size
    image_path=f"images/{digest(raw)[:24]}.{suffix}"
    doc=html.fromstring(source,parser=html.HTMLParser(encoding="utf-8"))
    q,s,answer,fields=PARSERS[group](doc,record)
    check(len(fields)==5 and len({v for _,v in fields})==5,"repeated text")
    check(answer in fields[1][1] and answer in s,"absent canonical answer")
    check(not re.search(r"(?<!\w)"+re.escape(answer)+r"(?!\w)",q,flags=re.I),"answer in question")
    fields.append(("image",None))
    order=sorted(range(6),key=lambda i:digest(f"{SEED}/slot/{page}/{i}".encode()))
    blocks=[]
    roles=[]
    anchor_tags=[]
    for tag,i in enumerate(order,1):
        role,value=fields[i]
        roles.append(role)
        if role=="image":
            blocks.append(dict(type="I",tag=tag,caption=False,image=image_path))
        else:
            content=excerpt(value)
            check(len(content)>0,"empty block")
            blocks.append(dict(type="T",tag=tag,caption=False,text=content))
            if re.search(r"(?<!\w)"+re.escape(answer)+r"(?!\w)",content,re.I):
                anchor_tags.append(tag)
    check(order.index(1)+1 in anchor_tags,"canonical answer missing in displayed field")
    item=dict(page=page,url=url,group=TOPICS[group],question=q,statement=s,aliases=aliases(answer),blocks=blocks)
    provenance=dict(page=page,url=url,resolved_url=html_meta["resolved"],source_html_sha256=digest(source),
                    image_url=image_meta["requested"],image_sha256=digest(raw),image_size=size,
                    source_record_id=record.get("id",record.get("title")),role_by_tag=roles,
                    canonical_answer_tags=anchor_tags)
    return item,provenance,raw,image_path


def make(dest,n_per):
    with INVENTORY.open(encoding="utf8") as f:
        excluded=list(csv.DictReader(f))
    assert len(excluded)==42
    seen_urls={r["url"].rstrip("/") for r in excluded}
    seen_titles={r["url"].split("/")[-1].casefold() for r in excluded}
    selected,images,reasons=[],{},[]
    for group in ORDER:
        count=0
        for rank,(page,(url,record)) in enumerate(candidates(group),1):
            if count>=n_per:
                break
            if not (CACHE/page).exists():
                continue
            try:
                check(url.rstrip("/") not in seen_urls,"repeated URL")
                if group=="country":
                    check(record["title"].casefold() not in seen_titles,"repeated article")
                item,prov,raw,filename=extract(group,page,url,record)
                check(filename not in images,"duplicate image")
                images[filename]=raw
                prov["candidate_rank"]=rank
                selected.append((item,prov))
                count+=1
                seen_urls.add(url.rstrip("/"))
                status="retained"
            except (ValueError,IndexError,AttributeError,StopIteration,KeyError,OSError) as e:
                status="excluded: "+(str(e) or type(e).__name__)
            reasons.append(dict(group=group,rank=rank,page=page,url=url,status=status))
        print(group,count,flush=True)
    save(BASE/"candidate_review.json",reasons)
    print(Counter(r["status"]for r in reasons))
    if dest=="check":
        return
    check(len(selected)==n_per*len(ORDER),"not enough validated pages")
    dest=BASE/dest
    check(not dest.exists(),"destination already exists")
    (dest/"images").mkdir(parents=True)
    for filename,data in images.items():
        (dest/filename).write_bytes(data)
    # Keep every three-page prefix increment balanced, including small pilot runs.
    by_group=[[z for z in selected if z[0]["group"]==TOPICS[g]] for g in ORDER]
    selected=[p for triplet in zip(*by_group) for p in sorted(triplet,key=lambda z:digest(f"{SEED}/order/{z[0]['page']}".encode()))]
    def write(name,rows):
        data="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows)
        (dest/name).write_bytes(data.encode())
    write("pages.jsonl",(item for item,_ in selected))
    write("inputs.jsonl",({k:item[k] for k in ("page","url","group","question","blocks")} for item,_ in selected))
    write("gold.jsonl",({k:item[k] for k in ("page","statement","aliases")} for item,_ in selected))
    write("provenance.jsonl",(prov for _,prov in selected))
    save(dest/"sampling.json",reasons)
    save(dest/"manifest.json",dict(n_pages=len(selected),n_per_group=n_per,seed=SEED,
        excluded_inventory_sha256=digest(INVENTORY.read_bytes()),
        code_and_inputs={str(p.relative_to(BASE)):digest(p.read_bytes()) for p in [
            BASE/"build.py",BASE/"fetch_sources.py",PROBE/"nobel.json",*sorted(PROBE.glob("cma-list*.json"))]},
        files={p.relative_to(dest).as_posix():digest(p.read_bytes()) for p in sorted(dest.rglob("*")) if p.is_file()}))
    print("manifest",digest((dest/"manifest.json").read_bytes()))


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("dest",choices=["check","pilot","frozen"])
    arg.add_argument("--per-group",type=int,default=40)
    args=arg.parse_args()
    make(args.dest,args.per_group)
