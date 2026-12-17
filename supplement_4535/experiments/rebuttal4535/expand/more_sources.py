"""Fetch additional public candidate indexes into D: workspace. Never updates a frozen list."""
import requests, json, time, concurrent.futures
from pathlib import Path
from fetch_sources import UA, BASE, digest, save

MORE=BASE/"extension"
INDEX=MORE/"indexes"
def fetch(task):
    name,url=task
    for n in range(2):
        try:
            path=INDEX/name
            if path.exists(): return
            r=requests.get(url,headers=UA,timeout=(8,30))
            print(name,r.status_code,len(r.content),r.url,flush=True)
            if r.status_code in (403,429): return
            r.raise_for_status()
            if name.endswith('.json'):r.json()
            path.write_bytes(r.content)
            save(INDEX/(name+".meta"),dict(url=r.url,sha256=digest(r.content)))
            return
        except Exception as e:
            print(name,str(e)[:140],flush=True)
            time.sleep(1.5)

if __name__=="__main__":
    INDEX.mkdir(exist_ok=True,parents=True)
    tasks={
        "nobel.json":"https://api.nobelprize.org/2.1/laureates?limit=1200",
        "cma_100.json":"https://openaccess-api.clevelandart.org/api/artworks/?has_image=1&skip=100&limit=800&cc0=1&fields=id,accession_number,title,creators,creation_date,images,description,culture,technique,department,share_license_status,type,url,creditline",
        "american_birds.html":"https://en.wikipedia.org/wiki/List_of_birds_of_the_United_States",
        "uk_birds.html":"https://en.wikipedia.org/wiki/List_of_birds_of_Great_Britain",
        "africa_mammals.html":"https://en.wikipedia.org/wiki/List_of_mammals_of_South_Africa",
        "asia_mammals.html":"https://en.wikipedia.org/wiki/List_of_mammals_of_India",
        "us_mammals.html":"https://en.wikipedia.org/wiki/List_of_mammals_of_the_United_States",
        "parks.html":"https://en.wikipedia.org/wiki/List_of_national_parks_of_the_United_States",
        "gutenberg.html":"https://www.gutenberg.org/ebooks/345",
        "gutenberg.jpg":"https://www.gutenberg.org/cache/epub/345/pg345.cover.medium.jpg",
        "gutenberg_top.html":"https://www.gutenberg.org/browse/scores/top",
        "gutenberg.csv":"https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv",
        "bird.html":"https://en.wikipedia.org/wiki/Northern_cardinal",
        "shark.html":"https://en.wikipedia.org/wiki/List_of_sharks",
        "flower.html":"https://en.wikipedia.org/wiki/List_of_garden_plants_in_North_America",
        "cma_900.json":"https://openaccess-api.clevelandart.org/api/artworks/?has_image=1&skip=900&limit=750&cc0=1&fields=id,accession_number,title,creators,creation_date,images,description,culture,technique,department,share_license_status,type,url,creditline",
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch,tasks.items()))
