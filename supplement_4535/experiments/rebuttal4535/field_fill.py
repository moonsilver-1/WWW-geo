import json,torch,types,sys
from pathlib import Path
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration,AutoProcessor
from engines import blocks_to_messages
from vendor_inputs import prepare_messages
key='qwen3vl8b'
base=Path('weights/qwen3vl8b')
proc=AutoProcessor.from_pretrained(base,local_files_only=True)
proc.tokenizer.padding_side='left'
proc.image_processor.min_pixels=256*28*28
proc.image_processor.max_pixels=768*28*28
torch.backends.cuda.enable_cudnn_sdp(False)
for i,cap in enumerate([13300,7000,4800]):
    free,total=torch.cuda.mem_get_info(i)
    assert free/2**20>cap+600,(i,free)
    torch.cuda.set_per_process_memory_fraction(cap*2**20/total,i)
mapping={'model.visual':0,'model.language_model.embed_tokens':0,'model.language_model.rotary_emb':0,'model.language_model.norm':2,'lm_head':2}
for i in range(36):mapping[f'model.language_model.layers.{i}']=0 if i<21 else 1 if i<31 else 2
model=Qwen3VLForConditionalGeneration.from_pretrained(base,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,device_map=mapping).eval()
print(model.hf_device_map,flush=True)
eng=types.SimpleNamespace()
src=Path('src/odd_worker.py').read_text()
exec(src[src.index('SYSTEM='):src.index("data=Path")])
blocks_to_messages=direct
src=Path('src/qa_engine.py').read_text()
smol=False
exec(src[src.index('def encode('):src.index('def score(')])
data=Path('data964')
todo=json.loads(Path('tmp/field_todo.json').read_text())
dest=Path('tmp/field_fill.jsonl')
answers={v['page']:v for v in map(json.loads,dest.read_text().splitlines())} if dest.exists() else {}
with torch.inference_mode():
    for p in map(json.loads,(data/'inputs.jsonl').read_text().splitlines()):
        k=p['page']
        if k not in todo or k in answers:continue
        ref=todo[k]
        assert ref['revision']==(base/'READY').read_text()
        blocks=p['blocks'];q=p['question']
        idx=next(i for i,b in enumerate(blocks) if b['type']=='I')
        with Image.open(data/blocks[idx]['image']) as f:im=f.convert('RGB')
        answers[k]=dict(page=k,masks=ref['masks'],answers=[generate(z) for z in ref['masks']])
        with dest.open('a') as h:h.write(json.dumps(answers[k])+'\n')
        print(len(answers),flush=True)
assert set(answers)==set(todo)
