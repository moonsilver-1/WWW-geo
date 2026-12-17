"""Freeze the decoding inputs separately from the fixed-statement support targets."""
import json,hashlib,tarfile,io
from pathlib import Path
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEST=ROOT/'results'/'rebuttal4535'
DEST.mkdir(exist_ok=True,parents=True)
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def sha(b):return hashlib.sha256(b).hexdigest()
def lines(records):
    return (''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in records)).encode()
def add(t,name,b):
    info=tarfile.TarInfo(name);info.size=len(b);info.mode=0o600
    t.addfile(info,io.BytesIO(b))
def original():
    labels=read(ROOT/'experiments/www/source_anchor_labels.json')['pages']
    data=ROOT/'data'
    wiki=data/'realweb_extension'
    for p,s in read(wiki/'manifest.json').items():
        d=wiki/p
        assert sha((d/'blocks.json').read_bytes())==labels[p]['blocks_sha256']
        yield dict(page=p,cohort='wiki12',group=s['domain'],url=s['url'],question=s['question'],
                statement=s['statement'],aliases=labels[p]['answer_groups'],blocks=read(d/'blocks.json')['units']),d
    official=data/'www_multisite_v1'
    for rec in read(official/'manifest.json')['pages']:
        p=rec['id'];d=official/p
        assert sha((d/'blocks.json').read_bytes())==rec['files']['blocks.json']
        o=read(d/'blocks.json')
        yield dict(page=p,cohort='official24',group=o['publisher'],url=o['url'],question=o['question'],
               statement=o['statement'],aliases=o['answer_alias_groups'],blocks=o['units']),d
def expanded():
    base=HERE/'expand/frozen964'
    for line in (base/'pages.jsonl').read_text(encoding='utf8').splitlines():
        yield dict(json.loads(line),cohort='new964'),base
def main():
    pages=[];pictures={};ids=set();urls=set()
    for p,d in list(original())+list(expanded()):
        assert p['page'] not in ids and p['url'] not in urls
        ids.add(p['page']);urls.add(p['url'])
        assert p['statement'] and p['aliases'] and p['question']
        assert [b['tag'] for b in p['blocks']]==list(range(1,7))
        assert sum(b['type']=='I' for b in p['blocks'])==1
        clean=[]
        for b in p['blocks']:
            v={k:b[k] for k in ['tag','type','caption','text'] if k in b}
            if b['type']=='I':
                path=(d/b['image']).resolve()
                assert path.is_relative_to(d.resolve())
                raw=path.read_bytes()
                with Image.open(io.BytesIO(raw)) as im:im.verify()
                name='images/'+sha(raw)+path.suffix.lower()
                pictures[name]=raw;v['image']=name
            else:assert b['type']=='T' and b['text']
            clean.append(v)
        p['blocks']=clean;pages.append(p)
    assert len(pages)==1000
    public=[{k:p[k] for k in ('page','cohort','group','question','blocks')} for p in pages]
    targets=[{k:p[k] for k in ('page','statement')} for p in pages if p['cohort']=='new964']
    files={'inputs.jsonl':lines(public),'targets.jsonl':lines(targets),**pictures}
    (DEST/'pages.jsonl').write_bytes(lines(pages))
    checks={k:sha(v) for k,v in files.items()}
    manifest=json.dumps(checks,sort_keys=True,indent=2).encode()
    (DEST/'inputs.sha256.json').write_bytes(manifest)
    path=DEST/'batch.tar'
    with tarfile.open(path,'w') as t:
        for k,v in files.items():add(t,k,v)
        add(t,'inputs.sha256.json',manifest)
    print(len(pages),'pages',len(pictures),'images',len(targets),'audit targets',path.stat().st_size,'bytes',sha(path.read_bytes()))
if __name__=='__main__':main()
