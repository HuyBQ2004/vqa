from pathlib import Path
import os,urllib.request as u,hashlib,concurrent.futures as cf,time
base=Path(os.environ['TEMP'])/'vqa5'
bert=base/'distilbert'
bert.mkdir(exist_ok=True,parents=True)
qwen=base/'qwen2.5-0.5b-instruct-q4_k_m.gguf'
db='https://huggingface.co/distilbert/distilbert-base-uncased/resolve/12040accade4e8a0f71eabdb258fecc2e7e948be/'
qw='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/'
def download(url,file,n,digest):
 if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest()==digest:return
 B=4*1024**2
 def part(i):
    end=min(n,i+B)-1
    p=base/(file.name+str(i)+'.part')
    if p.exists() and p.stat().st_size==end-i+1:return p
    for attempt in range(5):
        try:
            req=u.Request(url+file.name,headers={'Range':f'bytes={i}-{end}'})
            with u.urlopen(req,timeout=50) as f:
                assert f.headers.get('Content-Range','').startswith(f'bytes {i}-{end}/'),f.headers.get('Content-Range')
                b=f.read()
                assert len(b)==end-i+1
                p.write_bytes(b)
                return p
        except Exception:
            if attempt==4:raise
            time.sleep(2)
 with cf.ThreadPoolExecutor(6) as pool,file.open('wb') as out:
    for p in pool.map(part,range(0,n,B)):out.write(p.read_bytes())
 assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
 print(file.name,'verified',flush=True)
if __name__=='__main__':
 for file in ['config.json','vocab.txt','tokenizer_config.json','tokenizer.json']:u.urlretrieve(db+file,bert/file)
 download(db,bert/'model.safetensors',267954768,'5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063')
 download(qw,qwen,491400032,'74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db')
