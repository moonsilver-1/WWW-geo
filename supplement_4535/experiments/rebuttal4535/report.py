import sys,json,subprocess,time,statistics
from pathlib import Path
def export(root):
    for task,num in [('qa',1000),('cubes',964)]:
        rows=[]
        for k in ['smolvlm2_22b','qwen3vl8b']:
            files=sorted((Path('results')/task/k).glob('*.json'))
            data=[json.loads(f.read_text()) for f in files]
            if data:print(time.ctime(),task,k,len(data),round(statistics.mean(x['seconds'] for x in data[-100:]),2))
            assert len({x['page'] for x in data})==len(data)
            rows+=data
        (root/(task+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in rows))
def run(root):
    export(root)
    for task,script in [('qa','score_qa'),('cubes','aggregate_cubes')]:
        inp=root/(task+'.jsonl')
        if inp.stat().st_size:
            args=['--pages','offline/pages.jsonl'] if task=='qa' else ['--workers','4']
            subprocess.run([sys.executable,'src/'+script+'.py','--runs',str(inp),'--out',str(root/task),*args],check=True)
if __name__=='__main__':
    root=Path('results')/sys.argv[1]
    root.mkdir(exist_ok=True)
    if len(sys.argv)>2:
        for _ in range(1440):
            if all(len(list((Path('results')/task).glob('*/*.json')))==num for task,num in [('qa',2000),('cubes',1928)]):break
            time.sleep(60)
    run(root)
    print('Report generated')
