import hashlib,sys,tarfile,json,fcntl,math,tempfile,os
from pathlib import Path
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path('results/qa/internvl3_2b')
pages={sha(p['page'].encode()):p['page'] for p in map(json.loads,open('data964/inputs.jsonl'))}
assert len(pages)==1000
def verify(name,data):
    h=Path(name).stem
    assert str(root/(h+'.json'))==name
    r=json.loads(data)
    assert r['page']==pages[h] and r['revision']=='cb57a075cb75a2e6d1b668b128d48bb00ae321d2' and r['model']=='internvl3_2b'
    assert r['states']==[0,1,2,3,8,10,12,15,18,22,23,28,29,31,33,35,36,37,41,45,46,47,49,50,51,56,57,58,60,61,62,63]
    assert all(len(r[k])==32 and all(map(math.isfinite,r[k])) for k in ['whole','reference'])
    assert set(r['answers'])=={'full'}|{m+'_'+j for m in ['contextcite','additive','pairwise','kernelshap','random'] for j in '12'}
    assert all(isinstance(v,str) for v in r['answers'].values())
    return r
f=Path(sys.argv[1])
assert sha(f.read_bytes())==sys.argv[2]
pack={}
with tarfile.open(f) as t:
    for m in t:
        assert m.isfile() and m.name not in pack
        data=t.extractfile(m).read()
        pack[m.name]=(data,verify(m.name,data))
prior=list(root.glob('*.json'))
for p in prior:verify(str(p),p.read_bytes())
added=0; conflicts=[]
for name,(data,r) in pack.items():
    p=Path(name)
    with open('locks/internfull_'+p.stem,'a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if p.exists():
            old=verify(name,p.read_bytes())
            if any(old[k]!=r[k] for k in ['answers','draft','reference','whole','selection']):conflicts.append(name)
            continue
        with tempfile.NamedTemporaryFile(dir=root,delete=False,suffix='.sync') as tmp:
            tmp.write(data)
        os.replace(tmp.name,p)
        added+=1
print('prior incoming added conflicts total',len(prior),len(pack),added,conflicts,len(list(root.glob('*.json'))))
