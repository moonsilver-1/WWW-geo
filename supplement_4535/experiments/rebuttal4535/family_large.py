import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, BatchFeature
from vendor_inputs import phi_prompt,prepare_messages,tokenizer_options
from family_small import SmallReader

class LargeReader(SmallReader):
    def __init__(self,key,base,check=False):
        self.key=key
        self.phi=key=='phi4vision15b'
        self.processor=AutoProcessor.from_pretrained(str(base),local_files_only=True,trust_remote_code=True,**tokenizer_options(key))
        self.tokenizer=self.processor.tokenizer
        if check:return
        limits={0:19456,1:19456}
        layout='balanced'
        cls=AutoModelForImageTextToText
        if self.phi:
            from phi_sharding import checkpoint_sizes, device_map, validate_loaded_weights
            layout,sizes=device_map(checkpoint_sizes(str(base)),limits)
            cls=AutoModelForCausalLM
        self.model=cls.from_pretrained(str(base),device_map=layout,max_memory={i:s*2**20 for i,s in limits.items()},torch_dtype=torch.bfloat16,attn_implementation='sdpa',trust_remote_code=True,local_files_only=True).eval()
        assert not set(map(str,self.model.hf_device_map.values())) & {'cpu','disk'}
        if self.phi:print(validate_loaded_weights(self.model,str(base)))
        print('loaded',key,self.model.hf_device_map)

    def encode(self,messages,images,prompt):
        assert len(messages)==1
        text=phi_prompt(messages[0],prompt) if self.phi else self.processor.apply_chat_template(prepare_messages(self.key,messages[0]),tokenize=False,add_generation_prompt=prompt,enable_thinking=False)
        enc=self.processor(text=[text],images=images or None,return_tensors='pt')
        return BatchFeature({k:v.bfloat16() if torch.is_tensor(v) and v.is_floating_point() else v for k,v in enc.items()})

    def logits(self,enc,n):
        enc=enc.to('cuda:0')
        if self.phi and enc.get('pixel_values') is not None:
            labels=torch.full_like(enc.input_ids,-100)
            labels[:,-n:]=enc.input_ids[:,-n:]
            images=BatchFeature({k:enc[k] for k in ('pixel_values','pixel_attention_mask','spatial_shapes') if k in enc})
            ids,pos,mask,past,emb,target=self.model.prepare_inputs_labels_for_multimodal(enc.input_ids.clone(),None,enc.attention_mask,None,labels,images)
            assert torch.equal(target[:,-n:],labels[:,-n:]) and (target!=-100).sum()==n
            enc=dict(input_ids=ids,position_ids=pos,attention_mask=mask,past_key_values=past,inputs_embeds=emb)
        logits=self.model(**enc,use_cache=False,logits_to_keep=n+1).logits
        assert logits.size(1)>=n+1
        return logits[:,-n-1:-1].float()
