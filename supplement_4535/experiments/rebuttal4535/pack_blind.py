"""Package the fixed blind set without page keys or model scores."""
from pathlib import Path
import json,base64,io,zipfile
from PIL import Image
root=Path(__file__).resolve().parents[2]/'results/rebuttal4535/annotation'
src=(root/'blind100.html').read_text('utf8')
items=json.loads(src.split('const data=',1)[1].split(', el=id=>',1)[0])
key=json.loads((root/'key.json').read_text('utf8'))
assert len(items)==len(key)==100 and {r['id'] for r in items}==set(key)
images=0
for r in items:
    assert set(r)=={'id','question','blocks'} and r['question'].strip()
    assert [b[0] for b in r['blocks']]==key[r['id']]['active']
    for _,kind,val in r['blocks']:
        if kind=='I':
            with Image.open(io.BytesIO(base64.b64decode(val.split(',',1)[1],validate=True))) as im:im.load()
            images+=1
intro="""先看题目，只根据本题显示的材料判断，不用把答案打出来。<ol><li>材料本来就无法确定答案，选“现有证据不足以确定答案”。</li><li>能作答时，假设每次只移除一块，其他块保持原样。去掉哪一块就无法确定答案，就勾选哪一块。可多选。</li><li>若去掉任意单块仍能作答，选“可以回答，但没有单独必不可少的块”。</li></ol>不要查外部资料、用 AI 或与其他标注者讨论。"""
instructions="""网页证据标注 · 100 题

解压后用 Chrome 或 Edge 打开 HTML。无需联网，每人使用自己的文件，互不查看答案。
只看当前显示的证据，不查外部资料，不使用 AI。无需写出问题答案。

先判断所有显示的材料合在一起够不够回答。若不够，选择“现有证据不足以确定答案”。
若够，每次只假设去掉一块，然后再还原。去掉就无法确定答案的块都要勾选。
如果删掉任意单块仍可答，选择“可以回答，但没有单独必不可少的块”。

示例：问题问展览开幕日。如果两块分别写出相同的完整日期，任意一块都可以删。
若一块只写年份、另一块只写月日，并且问题需要完整日期，两块都必不可少。

每题点“保存并继续”。离开前点“导出进度”，下次可载入自己的 JSON。浏览器自动暂存不能替代导出。
完成 100/100 后点击“导出最终结果”，回传下载的 JSON 文件即可。请勿共享浏览器中的标注进度。
"""
for role in 'AB':
    page=src[:src.index('仅依据当前页面')]+intro+src[src.index('<header>'):]
    page=page.replace('<h2>','<h2>标注 '+role+' · ').replace('刷新或关闭前请导出，返回时可载入本人的文件。','离开前请导出，返回时可载入自己的 JSON。')
    page=page.replace('function draw(){',"""const storageKey='www4535blind_ROLE_v1';
function validate(d){
 if(!d||typeof d!=='object'||Array.isArray(d))throw Error();
 for(const [id,v] of Object.entries(d)){
 const row=data.find(x=>x.id===id);
 if(!row||!Array.isArray(v)||!v.length||new Set(v).size!==v.length||
 !(v.length===1&&[-1,-2].includes(v[0])||v.every(x=>row.blocks.some(b=>b[0]===x))))throw Error();
 }return d}
function stash(){try{localStorage.setItem(storageKey,JSON.stringify(answers))}catch{}}
function resume(){i=data.findIndex(x=>!answers[x.id]);if(i<0)i=data.length-1}
try{answers=validate(JSON.parse(localStorage.getItem(storageKey)||'{}'));resume()}catch{}
function draw(){
el('save').textContent=Object.keys(answers).length===100?'导出最终结果':'导出进度';""".replace('ROLE',role))
    page=page.replace('answers[data[i].id]=a;i=', 'answers[data[i].id]=a;stash();i=')
    page=page.replace("a.download='labels.json'","a.download='labels_"+role+"_'+Object.keys(answers).length+'.json'")
    page=page[:page.index("el('file').onchange")]+"""el('file').onchange=async e=>{
 const f=e.target.files[0];if(!f)return;
 try{if(/^labels_[AB]_/.test(f.name)&&!f.name.startsWith('labels_ROLE_'))throw Error();
 const d=validate(JSON.parse(await f.text()));
 if(Object.keys(answers).length&&!confirm('用导入文件替换当前进度？'))return;
 answers=d;stash();resume();draw()}catch{alert('请选择本人导出的有效文件。')}finally{e.target.value=''}};
draw()</script>""".replace('ROLE',role)
    file=root/f'blind_{role}.html'
    file.write_text(page,encoding='utf8')
    with zipfile.ZipFile(root/f'blind_{role}.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(file,file.name)
        z.writestr('说明.txt',instructions.encode('utf-8-sig'))
print('verified',len(items),images)
