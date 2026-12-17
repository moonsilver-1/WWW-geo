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
for i,cap in enumerate([7500,7200,5200]):
    free,total=torch.cuda.mem_get_info(i)
    assert free/2**20>cap+600,(i,free)
    torch.cuda.set_per_process_memory_fraction(cap*2**20/total,i)
model=Qwen3VLForConditionalGeneration.from_pretrained(base,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,device_map='auto',max_memory={0:'6200MiB',1:'6100MiB',2:'4300MiB','cpu':'20GiB'}).eval()
print(model.hf_device_map,flush=True)
eng=types.SimpleNamespace()
src=Path('src/odd_worker.py').read_text()
exec(src[src.index('SYSTEM='):src.index("data=Path")])
blocks_to_messages=direct
src=Path('src/qa_engine.py').read_text()
smol=False
exec(src[src.index('def encode('):src.index('def score(')])
data=Path('data964')
todo=json.loads(Path('tmp/guard_todo.json').read_text())
answers={}
with torch.inference_mode():
    for p in map(json.loads,(data/'inputs.jsonl').read_text().splitlines()):
        k=p['page']
        if k not in todo:continue
        ref=todo[k]
        assert ref['revision']==(base/'READY').read_text()
        blocks=p['blocks'];q=p['question']
        idx=next(i for i,b in enumerate(blocks) if b['type']=='I')
        with Image.open(data/blocks[idx]['image']) as f:im=f.convert('RGB')
        answers[k]=dict(mask=ref['mask'],answer=generate(ref['mask']),check=generate(ref['check']))
        print(len(answers),flush=True)
assert len(answers)==len(todo)
Path('tmp/guard_answers.json').write_text(json.dumps(answers))
