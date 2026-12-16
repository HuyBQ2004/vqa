import sys,json,numpy as np
sys.path.insert(0,'libs')
import gguf
w=gguf.GGUFWriter('medical.gguf','clip')
w.add_clip_has_vision_encoder(True)
w.add_clip_projector_type('mlp')
w.add_clip_vision_projector_type('mlp')
w.add_vision_image_size(336)
w.add_vision_patch_size(14)
w.add_vision_projection_dim(4096)
w.add_vision_embedding_length(1024)
w.add_vision_feed_forward_length(4096)
w.add_vision_block_count(23)
w.add_vision_head_count(16)
w.add_vision_attention_layernorm_eps(1e-5)
w.add_vision_image_mean([0.48145466,0.4578275,0.40821073])
w.add_vision_image_std([0.26862954,0.26130258,0.27577711])
w.add_vision_use_gelu(False)
buf=np.memmap('vision.bin',dtype='<u2',mode='r')
for key,a in json.load(open('vision.json')).items():
    if '.layers.23.' in key or 'post_layernorm' in key:continue
    k=key.replace('model.mm_projector.','mm.').replace('model.vision_tower.vision_tower.vision_model.','v.')
    for x,y in [('embeddings.class_embedding','class_embd'),('embeddings.patch_embedding','patch_embd'),('embeddings.position_embedding','position_embd'),('encoder.layers','blk'),('layer_norm','ln'),('pre_layrnorm','pre_ln'),('mlp.fc1','ffn_up'),('mlp.fc2','ffn_down'),('self_attn.','attn_'),('_proj.','.')]:k=k.replace(x,y)
    i,j=a['data_offsets']
    assert a['dtype']=='BF16'
    t=(buf[i//2:j//2].astype(np.uint32)<<16).view(np.float32).reshape(a['shape'])
    w.add_tensor(k,t.astype(np.float16) if t.ndim>1 else t)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
