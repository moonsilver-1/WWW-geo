import requests, concurrent.futures
from pathlib import Path
from bs4 import BeautifulSoup
from urllib.parse import urljoin
UA = {"User-Agent":"EvidenceQASampling/1.0 (academic study of multimodal Web QA; noncommercial)"}
folder = Path(__file__).parent / "probe"
folder.mkdir(exist_ok=True)
def fetch(task):
    name, u = task
    try:
        r=requests.get(u,timeout=18,headers=UA)
        print(name,u,r.status_code,len(r.content),r.url,flush=True)
        if not r.ok: return
        (folder/name).write_bytes(r.content)
        if name=='met.json':
            fetch(('met.jpg',r.json()['primaryImageSmall']))
        if name=='cma.json':
            fetch(('cma.jpg',r.json()['data']['images']['web']['url']))
        if name.endswith('html'):
            soup=BeautifulSoup(r.content,'html.parser')
            og=soup.select_one("meta[property='og:image']")
            if og:fetch((name+'.jpg',urljoin(r.url,og['content'])))
    except Exception as e: print(name,str(e)[:180],flush=True)
if __name__=='__main__':
    tasks = {
        'nobel.html':'https://www.nobelprize.org/prizes/physics/1921/einstein/facts/',
        'nobel.json':'https://api.nobelprize.org/2.1/laureates?limit=300',
        'cma.json':'https://openaccess-api.clevelandart.org/api/artworks/109420',
        'cma.html':'https://www.clevelandart.org/art/1927.85',
        'met.json':'https://collectionapi.metmuseum.org/public/collection/v1/objects/436535',
        'apod.html':'https://apod.nasa.gov/apod/ap240111.html',
        'nasa.html':'https://science.nasa.gov/mission/apollo-11/',
        'wiki.html':'https://en.wikipedia.org/wiki/Alan_Turing',
        'wiki.json':'https://en.wikipedia.org/api/rest_v1/page/summary/Alan_Turing',
        'cma-list.json':'https://openaccess-api.clevelandart.org/api/artworks/?has_image=1&limit=100&cc0=1&select=id,accession_number,title,creators,creation_date,images,description,culture,technique,department,share_license_status,type',
        'met-list.json':'https://collectionapi.metmuseum.org/public/collection/v1/search?isHighlight=true&hasImages=true&q=painting',
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch,tasks.items()))
