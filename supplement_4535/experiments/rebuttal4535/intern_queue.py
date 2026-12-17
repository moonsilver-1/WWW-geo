import time,subprocess,sys,traceback,json,hashlib
from pathlib import Path
key='internvl3_2b'
folder=Path('results/qa')/key
expected={hashlib.sha256(json.loads(l)['page'].encode()).hexdigest() for l in open('data964/inputs.jsonl')}
assert len(expected)==1000
live={};cool={};failure=0
def tick():
    global failure
    done={f.stem for f in folder.glob('*.json')}
    assert done<=expected
    for i,(p,n) in list(live.items()):
        rc=p.poll()
        if rc is None:continue
        print(time.ctime(),'exit',i,rc,len(done))
        del live[i]
        cool[i]=time.time()+60
        if rc not in (0,75):failure+=1
    if expected==done or Path('locks/pause_intern').exists() or failure>=6:return True
    if len(live)>=min(3,1000-len(done)):return
    data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    for line in sorted(data.splitlines(),key=lambda l:-int(l.split(', ')[1])):
        i,m=line.split(', ')
        cap=min(7600,int(m)-5950)
        if i in live or cool.get(i,0)>time.time() or cap<6200 or Path('locks/stop_shared_'+i).exists():continue
        with open('logs/intern_full_'+i,'a') as log:
            p=subprocess.Popen([sys.executable,'-u','src/intern_guard.py',i,key,'qa',str(cap)],stdout=log,stderr=subprocess.STDOUT)
        live[i]=p,len(done)
        print(time.ctime(),'preflight',i,cap,p.pid,len(done))
        if len(live)>=min(3,1000-len(done)):break
while True:
    try:
        if tick():break
    except Exception:traceback.print_exc()
    time.sleep(12)
print('finished pass',failure,len(list(folder.glob('*.json'))))
