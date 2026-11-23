"""One approved offline model, loaded once; only safetensors and reviewed APIs."""
import os,json,hashlib,time,re
from pathlib import Path
_MODELS={}
BASE_REPO='Qwen/Qwen3-0.6B'
BASE_REVISION='c1899de289a04d12100db370d81485cdf75e47ca'
EXPECTED_CONFIG_SHA='660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd'
EXPECTED_WEIGHTS_SHA='f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def quantize_cpu_linears(model,skip_lm_head=False,per_channel_head=False):
    """Quantize CPU base linears in memory; keep LoRA A/B unmerged float32."""
    import torch
    if 'qnnpack' not in torch.backends.quantized.supported_engines:
        raise RuntimeError('The CPU build needs QNNPACK for the declared INT8 runtime')
    torch.backends.quantized.engine='qnnpack'
    converted=0
    def visit(parent):
        nonlocal converted
        for name,child in list(parent.named_children()):
            if name in ('lora_A','lora_B','lora_embedding_A','lora_embedding_B'):continue
            if skip_lm_head and name=='lm_head':continue
            if isinstance(child,torch.nn.Linear):
                seq=torch.nn.Sequential(child)
                qconfig={torch.nn.Linear:torch.ao.quantization.per_channel_dynamic_qconfig} if name=='lm_head' and per_channel_head else {torch.nn.Linear}
                quant=torch.ao.quantization.quantize_dynamic(seq,qconfig,dtype=torch.qint8,inplace=False)[0]
                setattr(parent,name,quant);converted+=1
            else:visit(child)
    visit(model)
    return converted

def get_model():
    if os.environ.get('MP3_MODEL_FLAVOR')=='public_qwen35':
        from public_model import get_public_model
        return get_public_model()
    key=(os.environ.get('MP3_BASE_MODEL'),os.environ.get('MP3_ADAPTER_DIR'),os.environ.get('MP3_DEVICE','cpu'),os.environ.get('MP3_DYNAMIC_INT8','0'))
    if key in _MODELS:return _MODELS[key]
    if not key[0]:raise ValueError('MP3_BASE_MODEL must be an already provisioned local Qwen3-0.6B directory')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(4);device=key[2]
    if device not in ('cpu','mps'):raise ValueError('This implementation supports CPU reproduction and local MPS development only')
    if file_sha(Path(key[0])/'config.json')!=EXPECTED_CONFIG_SHA or file_sha(Path(key[0])/'model.safetensors')!=EXPECTED_WEIGHTS_SHA:
        raise ValueError('The supplied base files do not match the approved immutable revision')
    tokenizer=AutoTokenizer.from_pretrained(key[0],local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(key[0],local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32,attn_implementation='sdpa')
    base_count=sum(p.numel() for p in model.parameters());adapter_sha=None
    if key[1]:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,key[1],is_trainable=False,local_files_only=True)
        adapter_sha=file_sha(Path(key[1])/'adapter_model.safetensors')
    count=sum(p.numel() for p in model.parameters());assert count<=1_000_000_000
    converted=0
    if key[3]=='1':
        if device!='cpu':raise ValueError('Dynamic INT8 is a CPU-only runtime choice')
        converted=quantize_cpu_linears(model)
    model.to(device);model.eval()
    tied_head_copy=model.config.vocab_size*model.config.hidden_size if converted and model.config.tie_word_embeddings else 0
    assert count+tied_head_copy<=1_000_000_000
    identity={'repo':BASE_REPO,'revision':BASE_REVISION,'base_parameters':base_count,'total_actual_parameters':count,'conservative_parameters_including_quantized_tied_head_copy':count+tied_head_copy,'adapter_sha256':adapter_sha,'device':device,'runtime_quantization':'dynamic INT8 base Linear layers only; LoRA unmerged FP32' if converted else 'none','quantized_linear_count':converted}
    _MODELS[key]=(model,tokenizer,identity);return _MODELS[key]


def propose(observation,schema,hints,config):
    import torch
    from model_prompt import SYSTEM,user_prompt
    model,tokenizer,identity=get_model();device=identity['device']
    feedback=observation['history'][0]['observation']
    prompt=user_prompt(observation['task']['question'],schema,observation['issue_sql'],observation['example'],hints,feedback)
    if config.get('retrieve_before_model'):
        retrieved=next((e['observation'] for e in observation['history'] if e['tool']=='retrieve'),[])
        examples=[{'question':r['question'],'correct_sql':r['gold_sql']} for r in retrieved[:2]]
        extra='\nSolved training examples from different databases (use only the current schema for your answer):\n'+json.dumps(examples,ensure_ascii=False)
        prompt=prompt.replace('\nSchema (SQL only uses these tables and columns):',extra+'\nSchema (SQL only uses these tables and columns):')
    if config.get('include_tool_history') and sum(e['tool']=='check' for e in observation['history'])>1:
        recent=[{'sql':e['sql'],'feedback':e['observation']} for e in observation['history'] if e['tool']=='check'][-3:]
        extra='\nRecent real checks: '+json.dumps(recent,ensure_ascii=False)[:1800]
        prompt=prompt.replace('\nSchema (SQL only uses these tables and columns):',extra+'\nSchema (SQL only uses these tables and columns):')
    ids=tokenizer.encode(prompt,add_special_tokens=False);max_prompt=config.get('model_prompt_tokens',1280)
    if len(ids)>max_prompt-100:prompt=tokenizer.decode(ids[:max_prompt-100])+'\n[Schema truncated.]'
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}]
    inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors='pt',return_dict=False).to(device)
    max_new=min(int(config.get('model_max_new_tokens',384)),2048);started=time.perf_counter()
    with torch.inference_mode():
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='mps'):
            output=model.generate(inputs,attention_mask=torch.ones_like(inputs),max_new_tokens=max_new,do_sample=False,pad_token_id=tokenizer.eos_token_id)
    tokens=output[0,inputs.shape[-1]:];generated=tokenizer.decode(tokens,skip_special_tokens=True)
    entry={'task_id':observation['task']['id'],'completion_index':int(config.get('completion_index',1)),'prompt':messages,'generated_text':generated,'input_tokens':int(inputs.shape[-1]),'generated_tokens':len(tokens),'max_new_tokens':max_new,'seconds':time.perf_counter()-started,'model':identity}
    path=os.environ.get('MP3_MODEL_LOG')
    if not path:raise ValueError('MP3_MODEL_LOG is required to record model prompts, generations and identity')
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    return extract_sql(generated)

def extract_sql(generated):
    sql=generated.strip()
    if '```' in sql:
        match=re.search(r'```(?:sql|sqlite)?\s*(.*?)```',sql,re.S|re.I)
        if match:sql=match.group(1).strip()
    if '</think>' in sql:sql=sql.split('</think>',1)[1].strip()
    from repair import parse
    tree=parse(sql)
    if tree is None:return None
    sql=tree.sql(dialect='sqlite')
    return sql if len(sql.encode())<=16000 else None


def select_query(observation,schema,choices,config):
    """Select only among queries that obtained real public check success."""
    import torch
    from selection import SELECTOR_SYSTEM,selector_prompt,trim_selector_schema
    model,tokenizer,identity=get_model();device=identity['device']
    prompt=selector_prompt(observation['task']['question'],schema,observation['example'],choices)
    maximum=int(config.get('selector_prompt_tokens',1792))
    prompt=trim_selector_schema(prompt,tokenizer,maximum)
    if prompt is None:return choices[0]
    messages=[{'role':'system','content':SELECTOR_SYSTEM},{'role':'user','content':prompt}]
    inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors='pt',return_dict=False).to(device)
    if not 2 <= len(choices) <= 6:raise ValueError('Selector requires 2-6 complete candidates')
    completion_index=int(config.get('completion_index',1))
    if not 1 <= completion_index <= 6:raise ValueError('Six total model completions permitted')
    restricted=bool(config.get('selector_restricted_digits'))
    digit_ids=[tokenizer.encode(str(i+1),add_special_tokens=False) for i in range(len(choices))]
    if restricted and not all(len(ids)==1 for ids in digit_ids):raise ValueError('Candidate indices must be single tokens')
    maximum_new=1 if restricted else 16
    kwargs={'prefix_allowed_tokens_fn':lambda batch_id,sequence:[ids[0] for ids in digit_ids],
            'return_dict_in_generate':True,'output_scores':True} if restricted else {}
    start=time.perf_counter()
    with torch.inference_mode():
        output=model.generate(inputs,attention_mask=torch.ones_like(inputs),max_new_tokens=maximum_new,do_sample=False,pad_token_id=tokenizer.eos_token_id,**kwargs)
    sequences=output.sequences if restricted else output
    generated_tokens=sequences[0,inputs.shape[-1]:];generated=tokenizer.decode(generated_tokens,skip_special_tokens=True)
    diagnostics={}
    if restricted:
        # Reuse scores from this same completion; these are conditional class
        # probabilities after generation processors, not calibrated confidence.
        scores=output.scores[0][0,[ids[0] for ids in digit_ids]].float()
        probabilities=scores.softmax(-1);ordered=probabilities.sort(descending=True).values
        diagnostics={'candidate_sql':choices,'allowed_digit_generation_scores':scores.cpu().tolist(),
                     'conditional_class_probabilities':probabilities.cpu().tolist(),
                     'class_probability_margin':float((ordered[0]-ordered[1]).cpu())}
    entry={'task_id':observation['task']['id'],'role':'candidate_selector','completion_index':int(config.get('completion_index',1)),'prompt':messages,'generated_text':generated,'input_tokens':int(inputs.shape[-1]),'generated_tokens':len(generated_tokens),'max_new_tokens':maximum_new,'seconds':time.perf_counter()-start,'model':identity,**diagnostics}
    path=os.environ.get('MP3_MODEL_LOG')
    if not path:raise ValueError('MP3_MODEL_LOG is required')
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    match=re.match(r'^\s*(?:[Cc]andidate\s*)?([1-6])(?:\b|[.)])',generated)
    if match and int(match.group(1))<=len(choices):return choices[int(match.group(1))-1]
    return choices[0]
