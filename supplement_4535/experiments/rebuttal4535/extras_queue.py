"""Claim spare, unoccupied GPUs after prior jobs finish. No preemption."""
import time,subprocess,sys,os,fcntl
from pathlib import Path
q='qwen3vl8b'
s='smolvlm2_22b'
def total(key):
    return sum(len(list((Path('results')/t/key).glob('*.json'))) for t in ['drop','short','eight'])
def start(gpu):
    lock=open('locks/gpu'+gpu,'a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    query=['nvidia-smi','-i',gpu,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    uuid,used,util=subprocess.check_output(query,text=True).strip().split(', ')
    if int(used)>512 or int(util)>3:return
    for k in [q,s]:
        if total(k)>=436 or retry[gpu,k]>=3:continue
        if k==s and (Path('locks/extra1').exists()):
            with open('locks/extra1','a') as check:
                try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    if total(k)>425:continue
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CHECK_CACHE='1',VISION_CACHE='1' if not retry[gpu,k] else '0')
        print(time.ctime(),gpu,k,'starting',total(k))
        with open('logs/next'+gpu,'a') as fp:
            p=subprocess.Popen([sys.executable,'src/extra_worker.py',k,gpu,'extra'],stdout=fp,stderr=subprocess.STDOUT,env=env,pass_fds=(lock.fileno(),))
        return p,lock,k,total(k)
jobs={}
retry={(i,k):0 for i in '0123' for k in (q,s)}
end=time.time()+24*3600
while time.time()<end:
    if total(q)==total(s)==436:break
    for gpu in '2013':
        if gpu in jobs:
            p,lock,k,old=jobs[gpu]
            if p.poll() is None:continue
            print(time.ctime(),gpu,k,'exited',p.returncode,total(k))
            if p.returncode or total(k)==old:retry[gpu,k]+=1
            lock.close()
            del jobs[gpu]
        job=start(gpu)
        if job:jobs[gpu]=job
    time.sleep(25)
print('done',total(q),total(s))
