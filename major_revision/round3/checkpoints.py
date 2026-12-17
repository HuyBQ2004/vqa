from pathlib import Path
import hashlib,os
base=Path(os.getenv('VQA_MODELS',Path(os.environ['TEMP'])/'vqa_pilot'))
expected={
'cpumedgemma-1.5-4b-it-Q4_K_M.gguf':'b31becdf4f39561800505514cce67681604fe449d04dd35c8c92fd7848c6d7bd',
'cpummproj-F16.gguf':'f45f0f750587494e8f976d952cb396dfaa3158662120e2f9c224fc11f3882c83',
'llava.gguf':'ed1f58aadc73d9ddf664079265fc5f7ef9689b2fb6582f695f33c219ff73572f',
'medical.gguf':'29078900ff3c50d963bb54aa25f4d3f7fd18a1ba3e3b4962b60062132cc6526c'}
for name,digest in expected.items():
    with open(base/name,'rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=digest:raise ValueError((name,actual,digest))
    print(name,actual,flush=True)
