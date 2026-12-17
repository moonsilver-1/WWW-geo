"""Use only a free, locked GPU. Evaluate on complete paired sets."""
from definition_run import *
import fcntl,subprocess,csv,numpy as np,traceback
from score_qa import score_answer,paired_bootstrap,TAGS
def fill():
    for i in '103':
        with open('locks/gpu'+i,'a') as fd:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            uuid,mem,util=subprocess.check_output(['nvidia-smi','-i',i,'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
            if int(mem)>512 or int(util)>3:continue
            print(time.ctime(),'GPU',i,flush=True)
            with open('logs/definition_gpu','a') as log:
                subprocess.run([sys.executable,'src/definition_run.py','smolvlm2_22b',i],env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),pass_fds=(fd.fileno(),),stdout=log,stderr=subprocess.STDOUT,check=True)
            break
def report(name,ids):
    path=dest/(name+'.csv')
    if path.exists():return
    labels={p['page']:p for p in map(json.loads,open('offline/pages.jsonl'))}
    scores=[];changed=0
    for h in ids:
        r=json.loads((dest/'ready'/(h+'.json')).read_text())
        raw=(root/'fresh'/(h+'.json')).read_text()
        assert digest(raw)==r['source']
        orig=json.loads(raw);p=labels[r['page']]
        assert r['prompt']==orig['prompt_hash'] and orig['page']==p['page']
        assert r['masks']==choose(pages[h],orig)[0]
        changed+=int(any(r['form']))
        ans={**orig['answers'],**r['answers']}
        row={}
        for m,a in ans.items():
            row[m]=score_answer(a,p['aliases'],p['statement'])
            row[m]['invalid']=int(not TAGS.sub(' ',a).strip())
        scores.append(row)
    records=[]
    for k in ['_2','_1']:
        for left,right in [('form_pair','contextciteRef'),('form_pair','form_linear'),('form_pair','retainRef'),('form_pair','contextcite'),('form_pair','full'),('form_linear','contextciteRef')]:
            a=left+k;b=right+k if right!='full' else right
            x,y=np.array([(s[a]['alias_hit'],s[b]['alias_hit']) for s in scores],int).T
            diff=x-y;lo,hi=paired_bootstrap(diff)
            row=dict(method=a,control=b,n=len(ids),form_present=changed,hits=x.sum(),baseline=y.sum(),wins=sum(diff>0),losses=sum(diff<0),gain_pp=round(diff.mean()*100,3),lo=round(lo*100,3),hi=round(hi*100,3))
            for metric in ['em','abstain','invalid']:
                for prefix,m in [('',a),('control_',b)]:row[prefix+metric]=sum(s[m][metric] for s in scores)
            records.append(row)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    tmp.replace(path);print(time.ctime(),name,records[0],flush=True)
check()
fail=0
for step in range(8640):
    try:
        if step%6==0:plan()
        done={f.stem for f in (dest/'ready').glob('*.json')}
        for group,ids in [('development',dev),('test',split['test']),('new964',[h for h,p in pages.items() if p['cohort']=='new964']),('all',sorted(pages))]:
            if set(ids)<=done:report(group,ids)
        if len(done)==1000:break
        n=len(remaining())
        if step%30==0:print(time.ctime(),len(done),'ready',n,'need GPU',flush=True)
        if n and (n>=8 or n+len(done)==1000 or not set(dev)<=done):fill()
    except Exception:
        traceback.print_exc();fail+=1
        if fail>=3:raise
    time.sleep(5)
