"""Run within the project environment, independent of the SSH client.
Retry only missing, unlocked queues. Never stop workers or modify their outputs.
"""
from pathlib import Path
from collections import Counter
import fcntl,os,sys,shutil,time,subprocess,traceback,json

base=Path('/path/to/run4535')
assert Path.cwd().resolve()==base and base.stat().st_dev!=Path('/').stat().st_dev
assert os.environ.get('HOME')==str(base/'home')
models=['qwen3vl8b','smolvlm2_22b']
tasks={'qa':1000,'cubes':964,'drop':186,'short':150,'eight':100,'probe':100,'holdout':100,'repaired_masks':354}
tries=Counter()
stop=Path('locks/pause_hourly')
def free(name):
    with open('locks/'+name,'a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
    return True
def running():
    result=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid==os.getuid() and (p/'cwd').resolve()==base:
                result.append((p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))
        except (OSError,RuntimeError):pass
    return result
def start(name,args):
    if tries[name]>=3 or stop.exists():return
    tries[name]+=1
    with open('logs/recover_'+name,'a') as log:
        p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    print('recovery',name,p.pid,tries[name],flush=True)
def check():
    counts={t:[len(list((Path('results')/t/m).glob('*.json'))) for m in models] for t in tasks}
    done={t:ns==[tasks[t],259 if t=='repaired_masks' else tasks[t]] for t,ns in counts.items()}
    print(time.ctime(),json.dumps(counts),flush=True)
    if all(done.values()):return True
    if stop.exists() or not Path('data964/validated').exists() or shutil.disk_usage(base).free<10*2**30:
        print('paused or low disk');return False
    procs=running()
    def live(s):return any(s in cmd for cmd in procs)
    if not (done['qa'] and done['cubes']):
        for i in '013':
            if free('queue'+i) and free('gpu'+i) and not any(live('src/'+f+'.py '+i+' ') for f in ('queue','gpu_queue')):
                start('queue'+i,['flock','-n','locks/queue'+i,sys.executable,'src/gpu_queue.py',i])
    if not all(done[t] for t in ['drop','short','eight']) and free('extra_scheduler') and not live('src/extras_queue.py'):
        start('extra_scheduler',['flock','-n','locks/extra_scheduler',sys.executable,'src/extras_queue.py'])
    # Existing auxiliary scripts use an exclusive file lock and verify available GPU memory.
    # Keep them serial. Never preempt GPU 3 to recover a missed job.
    jobs=[('probe','probe.queue','qa_probe','probe_queue'),('holdout','holdout.queue','qa_holdout','holdout_queue'),
          ('repaired_masks','fill.queue','fill_masks','fill_queue')]
    if all(free(l) and not live('src/'+w+'.py') and not live('src/'+q+'.sh') for t,l,w,q in jobs):
        for task,lock,worker,script in jobs:
            if done[task]:continue
            if task=='probe':
                if free('gpu3') and not live('src/worker.py qwen3vl8b 3') and not live('src/worker.py smolvlm2_22b 3'):
                    start(script,['bash','src/probe_queue.sh'])
            else:start(script,['bash','src/'+script+'.sh'])
            break
    return False
if __name__=='__main__':
    for i in range(24):
        if stop.exists():break
        try:
            if check() or '--once' in sys.argv:break
        except Exception:traceback.print_exc()
        for _ in range(60):
            if stop.exists():sys.exit()
            time.sleep(60)
    print('guard stopped',time.ctime())
