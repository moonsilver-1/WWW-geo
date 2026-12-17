import requests,concurrent.futures as cf,re,hashlib,time,os,zipfile,subprocess,sys
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from packaging.requirements import Requirement
from pathlib import Path
from urllib.parse import urljoin,urldefrag
tags=set(sys_tags())
d=Path('wheels')
d.mkdir(exist_ok=True)
def download(pair):
    name,version=pair
    root='https://mirrors.aliyun.com/pypi/simple/'+name+'/'
    for trial in range(4):
        try:
            index=requests.get(root,timeout=20);index.raise_for_status()
            urls=re.findall('href="([^"]+\\.whl#sha256=[0-9a-f]+)"',index.text)
            for url in urls:
                link,frag=urldefrag(urljoin(root,url))
                filename=link.split('/')[-1]
                if '-'+version+'-' not in filename:continue
                if parse_wheel_filename(filename)[3]&tags:break
            else:raise ValueError((name,version,len(urls)))
            path=d/filename
            if path.exists():return path
            r=requests.get(link,headers={'Range':'bytes=0-0'},timeout=20,stream=True)
            size=int(r.headers['Content-Range'].split('/')[-1]);r.close()
            print('start',filename,size)
            tmp=path.with_suffix('.part')
            step=8*1024*1024
            with tmp.open('wb') as f:
                f.truncate(size)
                def part(i):
                    end=min(size,i+step)-1
                    for attempt in range(5):
                        try:
                            r=requests.get(link,headers={'Range':f'bytes={i}-{end}'},timeout=(10,25))
                            assert r.status_code==206 and len(r.content)==end-i+1 and r.headers['Content-Range']==f'bytes {i}-{end}/{size}'
                            assert os.pwrite(f.fileno(),r.content,i)==len(r.content)
                            return
                        except Exception:
                            if attempt==4:raise
                            time.sleep(2)
                with cf.ThreadPoolExecutor(4) as pool:list(pool.map(part,range(0,size,step)))
            h=hashlib.sha256()
            with tmp.open('rb') as f:
                for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
            assert h.hexdigest()==frag[7:]
            tmp.replace(path)
            print('verified',filename)
            return path
        except Exception as e:
            print('retry',name,repr(e))
            if trial==3:raise
            time.sleep(3)
wheel=download(('torch','2.9.1'))
with zipfile.ZipFile(wheel) as z:meta=z.read('torch-2.9.1.dist-info/METADATA').decode()
deps=[('torchvision','0.24.1')]
for line in meta.splitlines():
    if line.startswith('Requires-Dist: '):
        req=Requirement(line[15:])
        if req.name.startswith(('nvidia-','triton')) and (not req.marker or req.marker.evaluate()) and str(req.specifier).startswith('=='):
            deps.append((req.name,str(req.specifier)[2:]))
print(deps)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(download,deps))
print('wheel set complete')
