"""Inference only: unchanged official Qwen3.5-0.8B, no adapter and no remote code."""
import os,json
from pathlib import Path
_MODELS={}

def get_public_model():
    from live_model import file_sha,quantize_cpu_linears
    import torch
    from transformers import AutoTokenizer,AutoModelForImageTextToText
    if os.environ.get('MP3_ADAPTER_DIR'):raise ValueError('No adapter is permitted for this unchanged public model route')
    base=Path(os.environ['MP3_BASE_MODEL']);device=os.environ.get('MP3_DEVICE','cpu');quant=os.environ.get('MP3_DYNAMIC_INT8','1')
    shared=os.environ.get('MP3_TIED_INT8','0')=='1'
    key=(str(base),device,quant,shared)
    if key in _MODELS:return _MODELS[key]
    if device!='cpu':raise ValueError('This public model loader declares CPU reproduction only')
    identity=json.loads(Path(__file__).with_name('public_model_identity.json').read_text())
    assert identity['safetensors']['total']<=1_000_000_000
    for name,meta in identity['unchanged_original_files'].items():
        if name.endswith('.safetensors') or name in ('config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'):
            if file_sha(base/name)!=meta['sha256']:raise ValueError('Public base file hash mismatch: '+name)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1';os.environ['TOKENIZERS_PARALLELISM']='false';torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    model=AutoModelForImageTextToText.from_pretrained(base,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32,attn_implementation='eager')
    actual=sum(p.numel() for p in model.parameters());assert actual<=1_000_000_000
    if shared:
        if quant!='1':raise ValueError('Packed tied embedding requires dynamic INT8')
        if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
            raise ValueError('Original input/output embedding must be tied')
    converted=quantize_cpu_linears(model,skip_lm_head=not shared,per_channel_head=shared) if quant=='1' else 0
    if shared:
        from quantized_tied import PackedTiedEmbedding
        model.set_input_embeddings(PackedTiedEmbedding(model.get_output_embeddings()))
        assert not any(n.endswith('embed_tokens.weight') for n,_ in model.named_parameters())
    model.eval();model.requires_grad_(False)
    record={'repo':identity['repo'],'revision':identity['revision'],'base_parameters':actual,'total_actual_parameters':actual,'checkpoint_total_parameters':identity['safetensors']['total'],'adapter_sha256':None,'device':'cpu','runtime_quantization':('dynamic INT8 Linear layers; per-row INT8 lm_head shared with input embeddings' if shared else 'dynamic INT8 Linear layers except shared lm_head') if converted else 'none','quantized_linear_count':converted,'shared_packed_embedding':shared,'additional_persistent_embedding_weights':0,'no_training_or_adapter':True}
    _MODELS[key]=(model,tokenizer,record);return _MODELS[key]
