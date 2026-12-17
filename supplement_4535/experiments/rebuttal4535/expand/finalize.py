"""Freeze an extension without using any model outcomes."""
import build as b, json, csv, re, shutil
from collect_more import MORECACHE,get_candidates,initial
from collections import Counter
from build import BASE,clean,text,check,digest,read
def animal(doc,r):
    for el in doc.xpath('//sup|//style|//script'):el.drop_tree()
    title=text(doc.xpath('//h1')[0])
    check(title==r['title'],'title')
    name=r['latin']
    ps=[text(x) for x in doc.xpath('//p') if len(text(x))>75]
    check(name in ps[0][:220],'scientific name')
    check(len(ps)>=4,'paragraphs')
    return (f'What is the scientific binomial of the {title} according to this page?',f'The scientific name of the {title} is {name}.',name,[('heading',title)]+[(f'paragraph{i}',p) for i,p in enumerate(ps[:4])])
def hubble(doc,r):
    title=text(doc.xpath('//h1')[0])
    rows=[text(x) for x in doc.xpath('//tr[th and td]')]
    names=[text(x) for x in doc.xpath('//tr[th[contains(.,"Constellation")]]/td')]
    check(len(set(names))==1 and re.fullmatch(r'[\w -]{3,30}',names[0]),'constellation')
    name=names[0]
    desc=next(text(p) for p in doc.xpath('//p') if len(text(p))>70)
    meta=[x for x in rows if x.startswith(('Release date:','Type:','Size:','Name:','Distance:'))]
    anchor=next(x for x in rows if x.startswith('Constellation:'))
    check(len(meta)>=2,'metadata')
    return (f'Which constellation is listed for the Hubble image “{title}”?',f'The listed constellation is {name}.',name,[('heading',title),('constellation',anchor),('description',desc),('meta1',meta[0]),('meta2',meta[1])])
def museum(doc,r):
    cs=r['creators'] or []
    if len(cs)==1 and cs[0].get('role')=='artist' and not cs[0].get('qualifier') and len((cs[0].get('name') or '').split())>=2:
        return b.parse_museum(doc,r)
    main=doc.xpath('//main')[0]; source=text(main)
    title=text(main.xpath('.//h3')[0])
    check(title==clean(r['title']) and r['accession_number'] in source,'artwork')
    medium=clean(r['technique'])
    check(2<=len(medium.split())<=5 and 'Medium '+medium in source,'medium')
    culture='Culture '+clean(r['culture'][0])
    check(culture in source and r['creation_date'] and r['creation_date'] in source,'culture')
    desc=source.split(' Description ',1)[1]
    return (f'What medium does the museum list for “{title}”?',f'The listed medium is {medium}.',medium,[('heading',title),('medium','Medium '+medium),('culture',culture),('description',desc),('date',r['creation_date'])])
b.PARSERS.update(animals=animal,hubble=hubble,museum=museum)
b.TOPICS.update(animals='Wikipedia wildlife',hubble='ESA/Hubble')
dest=BASE/'frozen964'
dest.mkdir(exist_ok=True)
fixed=read(dest/'ids.json') if (dest/'ids.json').exists() else None
shutil.copytree(BASE/'frozen/images',dest/'images',dirs_exist_ok=True)
rows=initial()
prov=[json.loads(x) for x in (BASE/'frozen/provenance.jsonl').read_text(encoding='utf8').splitlines()]
urls={r['url'] for r in rows}|{x['url'] for x in csv.DictReader(b.INVENTORY.open(encoding='utf8'))}
hashes={r['image_sha256'] for r in prov}
questions={x['question'] for x in rows}
def candidates(group):
    if group=='hubble':
        b.CACHE=BASE/'fourth/cache'
        return [(p,('https://esahubble.org/images/'+p[7:]+'/',dict(id=p))) for p in read(BASE/'fourth/pool.json')[:320]]
    b.CACHE=MORECACHE
    return get_candidates(group)
def generate(g):
    counts=Counter()
    for p,(url,r) in candidates(g):
        if fixed and p not in fixed:continue
        b.CACHE=BASE/'fourth/cache' if g=='hubble' else MORECACHE
        if not (b.CACHE/p/'original.image.meta.json').exists():continue
        try:
            item,pr,raw,path=b.extract(g,p,url,r)
            if url in urls or pr['image_sha256'] in hashes or item['question'] in questions:continue
            urls.add(url);hashes.add(pr['image_sha256']);questions.add(item['question'])
            rows.append(item);prov.append(pr)
            (dest/path).write_bytes(raw)
            yield 1
        except Exception as e:counts[str(e)[:50]]+=1
    print(g,counts.most_common(5))
gens=[generate(g) for g in ('animals','museum','nobel','hubble')]
while len(rows)<964:
    old=len(rows)
    for gen in gens:
        next(gen,None)
        if len(rows)==964:break
    if old==len(rows):break
print(len(rows),Counter(x['group'] for x in rows),len(questions),len(hashes))
assert len(rows)==len(hashes)==964
if fixed:
    assert set(fixed)=={r['page'] for r in rows}
    for items in [rows,prov]:items.sort(key=lambda x:fixed.index(x['page']))
for name,items in [('pages',rows),('provenance',prov)]:
    (dest/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items),encoding='utf8')
