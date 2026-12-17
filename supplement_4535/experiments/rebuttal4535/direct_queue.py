"""Bounded GPU backfill for the shared direct-answer protocol. No preemption."""
from pathlib import Path
import os,sys,time,subprocess,fcntl,traceback
from collections import Counter
root=Path('results/direct_smol_v1')
jobs={}; tries=Counter(); launch={}
def counts():
    return {t:len(list((root/t).glob('*.json'))) for t in ['holdout','fresh','fixed']}
def smi(i,query):
    return subprocess.check_output(['nvidia-smi','-i',i,query,'--format=csv,noheader,nounits'],text=True,timeout=12).strip()
def is_direct(pid):
    try:
        proc=Path('/proc')/pid
        args=(proc/'cmdline').read_bytes().split(b'\0')
        return (proc/'cwd').resolve()==Path.cwd() and b'src/direct_qa.py' in args and b'smolvlm2_22b' in args
    except (OSError,ValueError):return False
def lock(file):
    fd=open('locks/'+file,'a')
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close();return None
    return fd
def schedule(i,c):
    if time.time()-launch.get(i,0)<28:return
    if c['holdout']+c['fresh']>=1100 and c['fixed']>=len(list(Path('results/qa/smolvlm2_22b').glob('*.json'))):return
    uuid,used,util=smi(i,'--query-gpu=uuid,memory.used,utilization.gpu').split(', ')
    apps=smi(i,'--query-compute-apps=pid').splitlines()
    if len(apps)>1 or int(used)>10500:return
    if apps:
        if not is_direct(apps[0]):return
        slot=('gpu' if 'side'+i in jobs else 'side')+i
    else:
        if int(used)>512 or int(util)>3:return
        if i!='3' and not all(len(list((Path('results')/t/'qwen3vl8b').glob('*.json')))>=n for t,n in [('qa',1000),('cubes',964)]):return
        if i!='3' and not any('extra_worker.py qwen3vl8b' in line for line in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','args='],text=True).splitlines()) and not all(len(list((Path('results')/t/'qwen3vl8b').glob('*.json')))>=n for t,n in [('drop',186),('short',150),('eight',100)]):return
        slot='gpu'+i
    if slot in jobs or tries[slot]>=3:return
    # Only one pending worker per unfinished page.
    if sum([100,1000,1000])-sum(c.values())<=len(jobs) and jobs:return
    fd=lock(slot)
    if not fd:return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CHECK_CACHE='1',VISION_CACHE='1')
    phases=['fresh100','holdout','fresh','fixed'] if apps else ['holdout','fresh100','fixed','fresh']
    if c['holdout']==100 and c['fresh']==1000:phases=['fixed']
    with open('logs/direct_'+slot,'a') as log:
        p=subprocess.Popen([sys.executable,'src/direct_qa.py','smolvlm2_22b',i,*phases],
            env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd.fileno(),))
    jobs[slot]=(p,fd,c);launch[i]=time.time()
    print(time.ctime(),'START',i,slot,p.pid,phases)
def tick():
    c=counts()
    for slot,(p,fd,prev) in list(jobs.items()):
        if p.poll() is not None:
            print(time.ctime(),'EXIT',slot,p.returncode,c)
            fd.close();del jobs[slot]
            if p.returncode or prev==c:tries[slot]+=1
    if c==dict(holdout=100,fresh=1000,fixed=1000) or Path('locks/pause_direct').exists():return True
    for i in '3102':schedule(i,c)
    return False
for cycle in range(5760):
    try:
        if cycle%12==0:print(time.ctime(),counts(),dict(tries))
        if tick():break
    except Exception:traceback.print_exc()
    time.sleep(15)
print(time.ctime(),'END',counts())
