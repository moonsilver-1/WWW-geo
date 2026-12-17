"""Only schedule workers on initially free devices while the run is incomplete."""
import fcntl, os,subprocess,time,sys,json,hashlib
from pathlib import Path
gpu=sys.argv[1]
assert gpu in ('0','1','3')
def info(field):
    return subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu='+field,'--format=csv,noheader,nounits'],text=True).strip()
os.environ['CUDA_VISIBLE_DEVICES']=info('uuid')
os.environ['VISION_CACHE']='1'
os.environ['CHECK_CACHE']='1'
sm='smolvlm2_22b'
qw='qwen3vl8b'
order=[sm,qw] if gpu=='1' else [qw,sm]
def count(k):
    return sum(len(list((Path('results')/t/k).glob('*.json'))) for t in ('qa','cubes'))
def ready(k):
    return (Path('weights')/k/'READY').exists()
start=time.time()
fail={sm:0,qw:0}
while time.time()-start<86400:
    if not Path('data964/validated').exists():time.sleep(5);continue
    if all(count(k)==1964 for k in order):break
    with open('locks/gpu'+gpu,'a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:time.sleep(5);continue
        if int(info('memory.used'))>512:time.sleep(10);continue
        keys=[k for k in order if ready(k) and count(k)<1964 and fail[k]<3]
        if not keys:
            if all(ready(k) for k in order):break
            time.sleep(30);continue
        k=keys[0]
        switch=Path('locks/switch'+gpu)
        if switch.exists():switch.rename('locks/used'+gpu)
        num=count(k)
        print(time.ctime(),gpu,k,num)
        proc=subprocess.Popen([sys.executable,'src/worker.py',k,gpu])
        while proc.poll() is None:
            if k==sm and order[0]==qw and ready(qw) and count(qw)<1960 and fail[qw]<3:
                switch.touch()
            time.sleep(5)
        if proc.returncode or count(k)==num:
            fail[k]+=1
            if k==sm:os.environ['VISION_CACHE']='0'
        print(time.ctime(),gpu,k,count(k),proc.returncode,fail)
print('Finished',count(sm),count(qw))
