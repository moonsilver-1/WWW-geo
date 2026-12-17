"""A single bounded worker, with a separate watchdog for its own child."""
import os,sys,time,subprocess,fcntl,statistics,runpy
from pathlib import Path
if sys.argv[1]=='child':
    import torch
    os.nice(8)
    key,task,i,budget=sys.argv[2:]
    torch.cuda.set_per_process_memory_fraction(int(budget)*2**20/torch.cuda.get_device_properties(0).total_memory)
    script='src/odd_worker.py' if key=='smolvlm2_22b' else 'src/intern_tail.py'
    sys.argv=[script,key,i if key=='smolvlm2_22b' else task]
    runpy.run_path(script,run_name='__main__')
    sys.exit()
i,key,task,budget=sys.argv[1:]
cap=int(budget)
assert 6100<=cap<=10000
reserve=5500
assert task in ('odd32_v1','qa','cubes','drop','eight','short')
def sample():
    def query(q):
        return subprocess.check_output(['nvidia-smi','-i',i,q,'--format=csv,noheader,nounits'],text=True,timeout=5).strip()
    uuid,free,util=query('--query-gpu=uuid,memory.free,utilization.gpu').split(', ')
    pids={int(s) for s in query('--query-compute-apps=pid').splitlines() if s.strip()}
    return uuid,int(free),int(util),pids
assert key=='internvl3_2b' and i=='3' and task=='qa'
with open('locks/intern_tail_gpu'+i,'a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    samples=[]
    for _ in range(12):
        a=sample()
        samples.append(a)
        time.sleep(2)
    uuid,_,_,existing=samples[0]
    for pid in existing:
        path=Path('/proc')/str(pid)
        assert (path/'cwd').resolve()==Path.cwd() and b'odd_worker.py' in (path/'cmdline').read_bytes()
    print(time.ctime(),'preflight',samples)
    if any(uid!=uuid or free<cap+reserve+450 or pids!=existing for uid,free,util,pids in samples):sys.exit(75)
    if Path('locks/stop_shared_'+i).exists():sys.exit(75)
    if max(x[1] for x in samples)-min(x[1] for x in samples)>512:sys.exit(75)
    child=subprocess.Popen([sys.executable,'-u',__file__,'child',key,task,i,str(cap)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),pass_fds=(lock.fileno(),))
    try:
        print(time.ctime(),'bounded worker',child.pid,key,cap)
        while child.poll() is None:
            uid,free,util,pids=sample()
            if uid!=uuid or free<reserve or pids-existing-{child.pid} or Path('locks/stop_shared_'+i).exists():
                print(time.ctime(),'yield',free,pids)
                break
            time.sleep(1)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=20)
    sys.exit(75 if child.returncode<0 else child.returncode)
