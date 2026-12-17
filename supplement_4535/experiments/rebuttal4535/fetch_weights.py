"""Download publisher files over HTTPS, pin revisions and check SHA-256 for weights."""
import concurrent.futures as cf
import json, sys, hashlib, os, time, threading
from pathlib import Path
import requests
HOME = Path(__file__).resolve().parent.parent
REG = json.loads(Path(__file__).with_name('model_registry.json').read_text())
def get_meta(key):
    info=REG[key]
    repo, rev = info['repository'],info['revision']
    for i in range(5):
        try:
            r=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=20)
            r.raise_for_status()
            meta=r.json()
            assert meta['sha']==rev
            target=HOME/'weights'/key
            target.mkdir(exist_ok=True,parents=True)
            items=[f for f in meta['siblings'] if '/' not in f['rfilename'] and f['rfilename'].endswith(('.safetensors','.json','.txt','.model','.jinja'))]
            assert any(f.get('lfs') for f in items)
            (target/'source_files.json').write_text(json.dumps(dict(repo=repo,revision=rev,items=items),indent=2))
            return repo,rev,target,items
        except Exception as exc:
            print(key,'metadata',type(exc).__name__,flush=True)
            time.sleep(i*2+2)
    raise RuntimeError(key)
def verify(path,f):
    if not path.exists() or path.stat().st_size!=f['size']:return False
    h=hashlib.sha256() if 'lfs' in f else hashlib.sha1(f"blob {f['size']}\0".encode())
    with open(path,'rb') as fp:
        for x in iter(lambda:fp.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()==(f['lfs']['sha256'] if 'lfs' in f else f['blobId'])
def fetch(repo,rev,target,f):
    name=f['rfilename']
    p=target/name
    if verify(p,f):return
    part=p.with_suffix(p.suffix+'.part')
    for i in range(14):
        try:
            if part.exists() and part.stat().st_size==f['size']:
                if verify(part,f):
                    part.replace(p);return
                part.rename(part.with_name(part.name+'.invalid.'+str(time.time_ns())))
            start=part.stat().st_size if part.exists() else 0
            link=f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
            with requests.get(link,headers={'Range':f'bytes={start}-'} if start else {},timeout=(18,90),stream=True) as r:
                r.raise_for_status()
                if r.status_code==206:
                    assert r.headers['Content-Range'].startswith('bytes '+str(start)+'-')
                else:
                    assert r.status_code==200
                    start=0
                with open(part,'ab' if start else 'wb') as h:
                    for x in r.iter_content(2*1024*1024):
                        h.write(x)
            assert verify(part,f)
            part.replace(p)
            print('verified',repo,name,f['size'],flush=True)
            return
        except Exception as exc:
            print('retry',name,i,type(exc).__name__,getattr(getattr(exc,'response',None),'status_code',None),flush=True)
            time.sleep(min(i*3+1,30))
    raise RuntimeError(name)
def download(key):
    repo,rev,target,items=get_meta(key)
    with cf.ThreadPoolExecutor(max_workers=7) as pool:
        jobs=[pool.submit(fetch,repo,rev,target,f) for f in sorted(items,key=lambda x:-x['size'])]
        for job in jobs:job.result()
    (target/'READY').write_text(rev)
    print(key,'ready',flush=True)
if __name__=='__main__':
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download,sys.argv[1:]))
