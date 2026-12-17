import requests,concurrent.futures as cf,time,json
from pathlib import Path
info=json.loads(Path('weights/qwen3vl8b/source_files.json').read_text())
def probe(link):
    start=time.time()
    try:
        with requests.get(link,headers={'Range':'bytes=2097152-10485759'},stream=True,timeout=15) as r:
            print(link.split('/')[2],r.status_code,r.headers.get('Content-Range'))
            if r.status_code==206:
                data=b''.join(r.iter_content(1024*1024))
                print(link.split('/')[2],len(data),time.time()-start)
    except Exception as e:print(link.split('/')[2],type(e).__name__)
with cf.ThreadPoolExecutor(4) as pool:
    list(pool.map(probe,[f'https://{host}/Qwen/Qwen3-VL-8B-Instruct/resolve/{rev}/model-00001-of-00004.safetensors' for host,rev in [('modelscope.cn/models','master'),('huggingface.co',info['revision']),('hf-mirror.com',info['revision'])]]))
