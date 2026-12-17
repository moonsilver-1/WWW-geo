from pathlib import Path
import json,time,statistics
print(time.ctime())
for model in ['smolvlm2_22b','qwen3vl8b']:
    total=0
    for t,n in [('qa',1000),('cubes',964)]:
        files=sorted((Path('results')/t/model).glob('*.json'),key=lambda f:f.stat().st_mtime)
        if not files:continue
        rows=[json.loads(f.read_text()) for f in files[-60:]]
        seconds=[r['seconds'] for r in rows]
        avg=statistics.mean(seconds)
        total+=(n-len(files))*avg
        print(model,t,len(files),n,'median',round(statistics.median(seconds),1),'mean',round(avg,1),'last',time.ctime(files[-1].stat().st_mtime))
    if total:print(model,'remaining GPU hours',round(total/3600,2))
