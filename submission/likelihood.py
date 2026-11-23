"""Transparent teacher-forced SQL scoring with the single declared offline LLM.

Only queries that already passed real public checks can reach this selector.
Candidate evaluations and any earlier generations share a six-call ceiling.
Each evaluation is logged conservatively as a numbered model call and generates
zero new tokens. No reference or database is read here.
"""
import json,os,time
from pathlib import Path


def score_queries(observation,schema,hints,queries,config,priors=None):
    import torch
    from live_model import get_model
    from model_prompt import SYSTEM,user_prompt
    model,tokenizer,identity=get_model();device=identity['device']
    prompt=user_prompt(observation['task']['question'],schema,observation['issue_sql'],
                       observation['example'],hints,observation['history'][0]['observation'])
    maximum=int(config.get('likelihood_prompt_tokens',1280))
    ids=tokenizer.encode(prompt,add_special_tokens=False)
    if len(ids)>maximum-100:prompt=tokenizer.decode(ids[:maximum-100])+'\n[Schema truncated.]'
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}]
    prefix=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
             enable_thinking=False,return_dict=False,return_tensors='pt')[0].tolist()
    path=os.environ.get('MP3_MODEL_LOG')
    if not path:raise ValueError('MP3_MODEL_LOG is required')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    scores=[];priors=priors or [0]*len(queries)
    offset=int(config.get('completion_index_offset',0))
    if offset<0 or offset+len(queries)>6:raise ValueError('At most six total model operations are permitted')
    call_count=0
    for index,sql in enumerate(queries):
        answer=tokenizer.encode(sql+'<|im_end|>',add_special_tokens=False)
        if len(answer)>min(int(config.get('likelihood_max_tokens',512)),2048):
            scores.append(float('-inf'));continue
        tensor=torch.tensor([prefix+answer],dtype=torch.long,device=device)
        call_count+=1
        start=time.perf_counter()
        with torch.inference_mode():
            logits=model(input_ids=tensor[:,:-1],attention_mask=torch.ones_like(tensor[:,:-1]),
                         logits_to_keep=len(answer),use_cache=False).logits
            loss=torch.nn.functional.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),
                         tensor[:,len(prefix):].reshape(-1),reduction='sum')
        total=-float(loss);mean=total/len(answer)
        value=total/(len(answer)**float(config.get('likelihood_length_alpha',1.0)))
        value+=float(config.get('likelihood_prior_weight',0))*priors[index]
        entry={'task_id':observation['task']['id'],'role':'candidate_likelihood',
               'completion_index':offset+call_count,'prompt':messages,'forced_text':sql,
               'generated_text':'','generated_tokens':0,'max_new_tokens':0,
               'input_tokens':len(prefix),'forced_tokens':len(answer),
               'sum_log_probability':total,'mean_log_probability':mean,
               'selection_score':value,'prior':priors[index],
               'seconds':time.perf_counter()-start,'model':identity}
        with path.open('a') as log:log.write(json.dumps(entry,ensure_ascii=False)+'\n')
        scores.append(value)
    best=max(range(len(queries)),key=lambda i:scores[i])
    return queries[best]
