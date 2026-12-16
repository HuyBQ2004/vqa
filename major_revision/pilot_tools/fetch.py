import concurrent.futures as cf,urllib.request as u,hashlib,os,time
B=8*1024**2
for name,size,sha in [('medgemma-1.5-4b-it-Q4_K_M.gguf',2489894976,'b31becdf4f39561800505514cce67681604fe449d04dd35c8c92fd7848c6d7bd'),('mmproj-F16.gguf',851252224,'f45f0f750587494e8f976d952cb396dfaa3158662120e2f9c224fc11f3882c83')]:
 def fetch(i):
    end=min(i+B,size)-1
    for j in range(4):
        try:
            req=u.Request('https://huggingface.co/unsloth/medgemma-1.5-4b-it-GGUF/resolve/main/'+name,headers={'Range':f'bytes={i}-{end}'})
            with u.urlopen(req,timeout=45) as f:
                assert f.headers.get('Content-Range')==f'bytes {i}-{end}/{size}',f.headers.get('Content-Range')
                buf=f.read()
                assert len(buf)==end-i+1
            return buf
        except Exception as e:
            if j==3: raise
            time.sleep(1)
 h=hashlib.sha256()
 with cf.ThreadPoolExecutor(8) as ex,open('cpu'+name,'wb') as out:
    for buf in ex.map(fetch,range(0,size,B)):
        h.update(buf)
        out.write(buf)
 assert h.hexdigest()==sha
 print(name,'verified')
