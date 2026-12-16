from parts import *
import json
url='https://huggingface.co/microsoft/llava-med-v1.5-mistral-7b/resolve/91bb16c122001ddc9cf1fd36ce1dae09448943a2/model-00003-of-00004.safetensors'
raw=get(url,0,262143)
offset=int.from_bytes(raw[:8],'little')+8
data=json.loads(raw[8:offset])
v={k:a for k,a in data.items() if 'vision_tower' in k or 'mm_projector' in k}
lo=min(a['data_offsets'][0] for a in v.values())
hi=max(a['data_offsets'][1] for a in v.values())
print(len(v),lo,hi,list(v.items())[:3],flush=True)
for a in v.values():a['data_offsets']=[x-lo for x in a['data_offsets']]
json.dump(v,open('vision.json','w'))
assert hi-lo<900000000
download(url,'vision.bin',lo+offset,hi+offset)
