"""Accelerate the same pinned files with disjoint byte ranges, then verify before publication."""
import requests, os, time, concurrent.futures as cf, json, random
from pathlib import Path
from fetch_weights import verify,HOME
d=HOME/'weights/qwen3vl8b'
data=json.loads((d/'source_files.json').read_text())
files=data['items']
chunk=96*1024**2
def segment(item,start,end):
    name=item['rfilename']
    path=d/name
    if path.exists():return
    shard=d/'segments'/f'{name}.{start}'
    if shard.exists() and shard.stat().st_size==end-start:return
    link=f"https://huggingface.co/{data['repo']}/resolve/{data['revision']}/{name}"
    for i in range(10):
        if path.exists():return
        try:
            offset=shard.stat().st_size if shard.exists() else 0
            pos=start+offset
            with requests.get(link,params={'download':'true','x':str(pos)},headers={'Range':f'bytes={pos}-{end-1}'},timeout=(14,32),stream=True) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers['Content-Range']==f"bytes {pos}-{end-1}/{item['size']}",(r.status_code,r.headers.get('Content-Range'))
                with shard.open('ab') as out:
                    for x in r.iter_content(1024**2):out.write(x)
            assert shard.stat().st_size==end-start
            print('part',name,start,end)
            return
        except Exception as e:
            print('retry',name,start,type(e).__name__,getattr(getattr(e,'response',None),'status_code',None))
            time.sleep(1+random.random()*min(2**i,20))
    raise RuntimeError((name,start))
def fetch(item):
    name=item['rfilename']
    path=d/name
    if path.exists():return
    n=item['size']
    partial=path.with_suffix('.safetensors.part')
    base=partial.stat().st_size//chunk*chunk if partial.exists() else 0
    print('boost',name,base,n)
    tmp=d/(name+'.assembled')
    with tmp.open('wb') as f:
        if base:
            with partial.open('rb') as fp:
                for _ in range(base//chunk):
                    b=fp.read(chunk)
                    assert len(b)==chunk
                    f.write(b)
    starts=list(range(base,n,chunk))
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(segment,item,k,min(n,k+chunk)) for k in starts]
        for job in jobs:job.result()
    if path.exists():return
    with tmp.open('ab') as f:
        for start in starts:
            f.write((d/'segments'/f'{name}.{start}').read_bytes())
    assert verify(tmp,item)
    if not path.exists():tmp.replace(path)
    print('verified',name)
(d/'segments').mkdir(exist_ok=True)
with cf.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(fetch,[f for f in files if f['rfilename'].endswith('.safetensors')]))
assert all(verify(d/f['rfilename'],f) for f in files)
(d/'READY').write_text(data['revision'])
print('Qwen READY')
