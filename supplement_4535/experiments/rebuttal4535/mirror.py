from fetch_weights import *
d=HOME/'weights/qwen3vl8b'
info=json.loads((d/'source_files.json').read_text())
def get(f):
    p=d/f['rfilename']
    if p.exists():return
    link='https://modelscope.cn/models/'+info['repo']+'/resolve/master/'+p.name
    tmp=p.with_suffix('.mirror')
    for i in range(8):
        if p.exists():return
        start=tmp.stat().st_size if tmp.exists() else 0
        try:
            with requests.get(link,headers={'Range':f'bytes={start}-'},timeout=(15,50),stream=True) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers['Content-Range']==f"bytes {start}-{f['size']-1}/{f['size']}"
                with tmp.open('ab') as fp:
                    for x in r.iter_content(2**20):fp.write(x)
        except Exception as e:
            print(p.name,type(e).__name__,start);time.sleep(i+2);continue
        assert verify(tmp,f)
        if not p.exists():tmp.replace(p)
        print('ok',p.name);return
    raise RuntimeError(p)
with cf.ThreadPoolExecutor(4) as pool:list(pool.map(get,info['items']))
assert all(verify(d/f['rfilename'],f) for f in info['items'])
(d/'READY').write_text(info['revision'])
print('Qwen READY')
