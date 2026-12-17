"""Render 100 blinded tasks, then compare two exported files to saved model effects."""
from pathlib import Path
import json,sys,hashlib,base64,tarfile,random
import numpy as np
root=Path(__file__).resolve().parents[2]/'results/rebuttal4535'
out=root/'annotation'
out.mkdir(exist_ok=True)
def tasks():
    plan=json.loads((root/'plan.json').read_text())
    with tarfile.open(root/'batch.tar') as t:
        for r in map(json.loads,t.extractfile('inputs.jsonl')):
            if 'eight' not in plan.get(r['page'],[]):continue
            h=hashlib.sha256(('blind4535'+r['page']).encode()).hexdigest()
            gen=random.Random(h)
            active=sorted(gen.sample(range(6),3+int(h[:8],16)%4))
            mask=sum(1<<(5-j) for j in active)
            blocks=[]
            for j in active:
                b=r['blocks'][j]
                if b['type']=='I':
                    raw=t.extractfile(b['image']).read()
                    fmt='png' if raw[:4]==b'\x89PNG' else 'jpeg'
                    value='data:image/'+fmt+';base64,'+base64.b64encode(raw).decode()
                else:value=b['text']
                blocks.append([j,b['type'],value])
            yield h,dict(id=h[:16],question=r['question'],blocks=blocks),dict(page=r['page'],state=mask,active=active)
def build():
    items=sorted(tasks());assert len(items)==100
    (out/'key.json').write_text(json.dumps({d['id']:k for _,d,k in items},indent=1))
    payload=json.dumps([d for _,d,_ in items],ensure_ascii=False).replace('<',r'\u003c')
    page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>网页证据独立标注</title>
<style>body{max-width:900px;margin:30px auto;padding:0 18px;font:16px/1.5 system-ui;color:#153348;background:#f2f5f7}header{position:sticky;top:0;background:#f2f5f7;padding:10px 0}button,select{font:inherit;padding:6px 13px;background:white;border:1px solid #7798aa;border-radius:5px;margin:4px}button{cursor:pointer}button.primary{background:#135e64;color:white}label{display:block;padding:15px;margin:9px 0;background:white;border:2px solid transparent;border-radius:8px;cursor:pointer}label:has(:checked){border-color:#147870;background:#ebfffa}img{display:block;max-height:330px;max-width:95%;margin:auto}input{width:18px;height:18px;vertical-align:middle}b{margin:0 10px}small{color:#426375}</style>
<h2>哪些证据对作答必不可少？</h2>
仅依据当前页面展示的材料，独立判断问题是否可答。若可答，请勾选所有移除后会让答案无法确定的块。多块重复支持同一答案时，可能没有任何一个块单独必不可少。请勿查询外部资料或与另一位标注者讨论。
<header><select id="jump"></select><span id="count"></span> <button id="save">导出进度</button><br><small>每题都需按“保存并继续”。刷新或关闭前请导出，返回时可载入本人的文件。</small><input type=file id="file" style="width:200px;height:auto"></header>
<h3 id="query"></h3><main></main><button id="prev">上一题</button><button class="primary" id="next">保存并继续</button><p id="msg"></p>
<script>
const data=PAYLOAD, el=id=>document.getElementById(id);let answers={},i=0;
data.forEach((t,j)=>el('jump').add(new Option('第 '+(j+1)+' 题',j)));
function draw(){
let r=data[i],m=document.querySelector('main');m.replaceChildren();el('jump').value=i;el('query').textContent=r.question;el('count').textContent='已保存 '+Object.keys(answers).length+' / 100';el('msg').textContent='';
for(let [id,type,v] of [...r.blocks,[-1,'T','现有证据不足以确定答案'],[-2,'T','可以回答，但没有单独必不可少的块']]){
let l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.value=id;c.checked=answers[r.id]?.includes(id)||false;l.append(c);
if(id>=0){let b=document.createElement('b');b.textContent='EV-'+(id+1);l.append(b)}
if(type=='I'){let a=new Image();a.src=v;l.append(a)}else l.append(document.createTextNode(v));
c.onchange=()=>{if(c.checked)m.querySelectorAll('input').forEach(k=>{if(c!=k&&(id<0||+k.value<0))k.checked=false})};m.append(l)}
window.scrollTo(0,0)}
el('jump').onchange=e=>{i=+e.target.value;draw()};el('prev').onclick=()=>{i=Math.max(i-1,0);draw()};
el('next').onclick=()=>{let a=[...document.querySelectorAll('main input:checked')].map(x=>+x.value);if(!a.length){el('msg').textContent='请先作出判断';return}
answers[data[i].id]=a;i=data.findIndex((x,j)=>j>i&&!answers[x.id]);if(i<0)i=data.findIndex(x=>!answers[x.id]);if(i<0){i=99;draw();el('msg').textContent='全部保存，请导出结果。'}else draw()};
el('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(answers)],{type:'application/json'}));a.download='labels.json';a.click()};
el('file').onchange=async e=>{let d=JSON.parse(await e.target.files[0].text());if(!Object.keys(d).every(k=>data.some(r=>r.id===k)))return;answers=d;draw()};draw()
</script>"""
    (out/'blind100.html').write_text(page.replace('PAYLOAD',payload),encoding='utf8')
def rank(y):
    y=np.array(y)
    return (y[None,:]<y[:,None]).sum(1)+.5*(y[None,:]==y[:,None]).sum(1)
def analyze(a,b,*runs):
    key=json.loads((out/'key.json').read_text())
    labs=[json.loads(Path(p).read_text()) for p in (a,b)]
    assert all(set(d)==set(key) for d in labs)
    for h,x in key.items():
        for d in labs:
            v=d[h];assert v in ([-1],[-2]) or (v and set(v)<=set(x['active']))
    # An annotator saw a worked answer in chat. Preserve the exports unchanged.
    exposed=json.loads((out/'disclosed_items.json').read_text('utf8'))
    assert set(exposed)<=set(key)
    key={h:x for h,x in key.items() if h not in exposed}
    print('Excluded prior discussion',len(exposed))
    print('Exact agreement',sum(set(labs[0][h])==set(labs[1][h]) for h in key),len(key))
    print('Both sufficient',sum(all(-1 not in d[h] for d in labs) for h in key))
    for f in runs:
        rows=list(map(json.loads,Path(f).read_text().splitlines()))
        for model in set(r['model'] for r in rows):
            cubes={r['page']:r for r in rows if r['model']==model}
            for span in ['whole','reference']:
                scores=[]
                for h,x in key.items():
                    if any(-1 in d[h] for d in labs):continue
                    y=cubes[x['page']][span];s=x['state']
                    effects=[y[s]-y[s^(1<<(5-i))] for i in x['active']]
                    votes=[sum(i in d[h] for d in labs) for i in x['active']]
                    if np.ptp(votes) and np.ptp(effects):
                        scores.append(np.corrcoef(rank(votes),rank(effects))[0,1])
                print(model,span,'mean within-page Spearman',len(scores),np.mean(scores) if scores else None)
if __name__=='__main__':
    if len(sys.argv)==1:build()
    else:analyze(*sys.argv[1:])
