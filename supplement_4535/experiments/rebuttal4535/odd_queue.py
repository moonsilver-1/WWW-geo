"""Schedule one worker per idle card. Prefer Qwen then Smol, no preemption."""
from pathlib import Path
import os,subprocess,sys,time,fcntl,hashlib,traceback
from collections import Counter
root=Path('results/odd32_v1')
root.mkdir(exist_ok=True)
files=['odd_worker.py','odd_select.py','definition_form.py','qa_engine.py','vendor_inputs.py','selectors_qa.py']
signature=hashlib.sha256(''.join((Path('src')/f).read_text() for f in files).encode()).hexdigest()
path=root/'protocol.sha'
if not path.exists():path.write_text(signature)
assert path.read_text().strip()==signature
q='qwen3vl8b';s='smolvlm2_22b'
live={};fail=Counter()
def counts():
    return {m:len(list((root/m).glob('*.json'))) for m in [q,s]}
def try_launch(i,c):
    fd=open('locks/gpu'+i,'a')
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:fd.close();return
    query=lambda qry:subprocess.check_output(['nvidia-smi','-i',i,qry,'--format=csv,noheader,nounits'],text=True,timeout=12).strip()
    uuid,used,util=query('--query-gpu=uuid,memory.used,utilization.gpu').split(', ')
    if int(used)>512 or int(util)>3 or query('--query-compute-apps=pid'):fd.close();return
    running=Counter(m for p,lock,m in live.values())
    choices=[m for m in [q,s] if fail[m]<3 and c[m]+running[m]<1000 and (not running[m] or c[m]>0)]
    if not choices:fd.close();return
    model=max(choices,key=lambda m:(not running[m],(1000-c[m])/(1+running[m])))
    with open('logs/odd32_'+i,'a') as log:
        proc=subprocess.Popen([sys.executable,'-u','src/odd_worker.py',model,i],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),pass_fds=(fd.fileno(),),stdout=log,stderr=subprocess.STDOUT)
    live[i]=proc,fd,model
    print(time.ctime(),'START',i,model,proc.pid,flush=True)
for cycle in range(11520):
    try:
        c=counts()
        for i,(p,fd,m) in list(live.items()):
            if p.poll() is not None:
                fd.close();del live[i]
                if p.returncode:fail[m]+=1
                print(time.ctime(),'EXIT',i,p.returncode,c,flush=True)
        if cycle%8==0:print(time.ctime(),c,dict(fail),flush=True)
        if min(c.values())==1000 or Path('locks/pause_odd32').exists():break
        for i in '0132':
            if i not in live:try_launch(i,c)
    except Exception:traceback.print_exc()
    time.sleep(15)
print('END',counts())
