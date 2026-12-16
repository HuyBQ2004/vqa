import concurrent.futures as cf,urllib.request as u,hashlib,os,time
from pathlib import Path
B=8*1024**2
def get(url,i,end):
    for j in range(7):
        try:
            req=u.Request(url,headers={'Range':f'bytes={i}-{end}'})
            with u.urlopen(req,timeout=65) as f:
                assert f.headers.get('Content-Range','').startswith(f'bytes {i}-{end}/')
                buf=f.read()
                assert len(buf)==end-i+1
            return buf
        except Exception as e:
            if j==6: raise
            time.sleep(2)
def download(url,path,start,stop):
    parts=Path(path+'.parts')
    parts.mkdir(exist_ok=True)
    def part(i):
        end=min(stop,i+B)-1
        p=parts/str(i)
        if not p.exists() or p.stat().st_size!=end-i+1:p.write_bytes(get(url,i,end))
        return p
    with cf.ThreadPoolExecutor(9) as ex,open(path,'wb') as out:
        for p in ex.map(part,range(start,stop,B)):out.write(p.read_bytes())
if __name__=='__main__':
    download('https://huggingface.co/mradermacher/llava-med-v1.5-mistral-7b-GGUF/resolve/9aaaa6a4d956f1e74ccfd6913b259b87752213a3/llava-med-v1.5-mistral-7b.Q4_K_M.gguf','llava.gguf',0,4368805120)
    assert hashlib.file_digest(open('llava.gguf','rb'),'sha256').hexdigest()=='ed1f58aadc73d9ddf664079265fc5f7ef9689b2fb6582f695f33c219ff73572f'
