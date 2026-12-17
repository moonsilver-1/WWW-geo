"""Fill missing decodes only on a free locked project GPU. Score complete splits only."""
from pathlib import Path
import os,subprocess,sys,time,json,csv,fcntl,hashlib
import numpy as np
from score_qa import paired_bootstrap,score_answer
from draft_anchor import root,out,digest
split=json.loads((out/'split.json').read_text())
assert split['code']==digest(Path('src/draft_anchor.py').read_text())
pages={r['page']:r for r in map(json.loads,open('offline/pages.jsonl'))}
def report(group,ids):
    path=root/('anchor_'+group+'.csv')
    if path.exists() or not all((out/(h+'.json')).exists() for h in ids):return
    data=[]
    for h in ids:
        a=json.loads((out/(h+'.json')).read_text())
        f=(root/'fresh'/(h+'.json')).read_text()
        assert digest(f)==a['source']
        r=json.loads(f);p=pages[a['page']]
        assert a['prompt_hash']==r['prompt_hash'] and a['page']==r['page']
        row={}
        for prefix,rec in [('anchor_',a),('',r)]:
            for m,answer in rec['answers'].items():
                row[prefix+m]=score_answer(answer,p['aliases'],p['statement'])['alias_hit']
        data.append(row)
    rows=[]
    for k in '12':
        for i,j in [('anchor_retainRef','anchor_contextciteRef'),('anchor_retainRef','retainRef'),('anchor_retainRef','contextciteRef'),('retainRef','contextciteRef'),('retain','contextcite')]:
            m=i+'_'+k;b=j+'_'+k
            x,y=np.array([(d[m],d[b]) for d in data],int).T
            z=x-y;lo,hi=paired_bootstrap(z)
            rows.append(dict(method=m,control=b,n=len(ids),hits=x.sum(),baseline=y.sum(),wins=sum(z>0),losses=sum(z<0),delta_pp=100*z.mean(),lo_pp=100*lo,hi_pp=100*hi))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)
def gpu_run():
    for i in '310':
        with open('locks/gpu'+i,'a') as fd:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            uuid,mem,util=subprocess.check_output(['nvidia-smi','-i',i,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
            if int(mem)>512 or int(util)>3:continue
            print(time.ctime(),'GPU',i,flush=True)
            return subprocess.call([sys.executable,'src/draft_anchor.py','smolvlm2_22b',i],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),pass_fds=(fd.fileno(),))
fail=0
for step in range(8640):
    try:
        done={f.stem for f in out.glob('*.json') if f.stem!='split'}
        report('dev',split['dev']);report('test',split['test'])
        if len(done)==1000:
            report('all',sorted(done));break
        missing=len(list((root/'fresh').glob('*.json')))-len(done)
        if step%20==0:print(time.ctime(),len(done),missing,flush=True)
        if missing>0 and (missing>=5 or len(done)+missing==1000 or not (root/'anchor_dev.csv').exists()):
            if gpu_run():fail+=1
    except Exception:
        import traceback
        traceback.print_exc();fail+=1
    if fail>=3:raise RuntimeError('inspect anchor watcher')
    time.sleep(10)
