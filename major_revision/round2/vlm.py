# Windows x64 ABI for llama.cpp b13361. Run inside this directory.
import ctypes as c,os,sys,json,csv,time
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
tmp=Path(os.environ['TEMP'])
cache=tmp/'vqa_round2'
base=Path(os.getenv('VQA_MODELS',tmp/'vqa_pilot'))
lib=base/'llama'
dllpath=os.add_dll_directory(str(lib))
L,M,G=[c.CDLL(str(lib/(n+'.dll'))) for n in ['llama','mtmd','ggml']]
P,I,S,B,Z=c.c_void_p,c.c_int,c.c_char_p,c.c_bool,c.c_size_t
class Params(c.Structure):
    _fields_=[('values',I*128)]
class Text(c.Structure):
    _fields_=[('s',S),('n',Z),('add',B),('parse',B)]
class Batch(c.Structure):
    _fields_=[('n',I)]+[(k,P) for k in ['tok','emb','pos','seqn','seq','logits']]
def fun(name,r,*args):
    obj=M if name.startswith('mtmd') else G if name.startswith('ggml') else L
    f=getattr(obj,name)
    f.restype=r
    f.argtypes=args
    return f
fun('ggml_backend_load_all_from_path',None,S)(str(lib).encode())
fun('llama_backend_init',None)()
name=sys.argv[1]
med=name=='medgemma'
model,proj=('cpumedgemma-1.5-4b-it-Q4_K_M.gguf','cpummproj-F16.gguf') if med else ('llava.gguf','medical.gguf')
mp=fun('llama_model_default_params',Params)()
mp.values[4]=0
net=fun('llama_model_load_from_file',P,S,Params)(str(base/model).encode(),mp)
assert net
vocab=fun('llama_model_get_vocab',P,P)(net)
N=fun('llama_vocab_n_tokens',I,P)(vocab)
cp=fun('llama_context_default_params',Params)()
cp.values[0]=2048
cp.values[7]=cp.values[8]=4
ctx=fun('llama_init_from_model',P,P,Params)(net,cp)
assert ctx
mem=fun('llama_get_memory',P,P)(ctx)
tp=fun('mtmd_context_params_default',Params)()
tp.values[0]=0
tp.values[5]=4
tp.values[11]=0
vis=fun('mtmd_init_from_file',P,S,P,Params)(str(base/proj).encode(),net,tp)
assert vis
def tokenize(s):
    b=s.encode()
    ids=(I*1024)()
    n=fun('llama_tokenize',I,P,S,I,P,I,B,B)(vocab,b,len(b),ids,1024,False,True)
    assert n>0
    return ids[:n]
def piece(i):
    buf=c.create_string_buffer(1024)
    n=fun('llama_token_to_piece',I,P,I,P,I,I,B)(vocab,i,buf,1024,0,False)
    assert n>=0
    return buf.raw[:n]
def prefill(im):
    fun('llama_memory_clear',None,P,B)(mem,True)
    pix=im.tobytes()
    bmp=P(fun('mtmd_bitmap_init',P,I,I,S)(*im.size,pix))
    chunks=fun('mtmd_input_chunks_init',P)()
    marker=fun('mtmd_default_marker',S)().decode()
    prompt=(('<start_of_turn>user\n' if med else ' [INST] ')+marker+'\nAnswer with the shortest correct phrase. For yes/no questions respond only yes or no.\nQuestion:').encode()
    t=Text(prompt,len(prompt),True,True)
    assert fun('mtmd_tokenize',I,P,P,P,P,Z)(vis,chunks,c.byref(t),c.byref(bmp),1)==0
    pos=I()
    assert fun('mtmd_helper_eval_chunks',I,P,P,P,I,I,I,B,P)(vis,ctx,chunks,0,0,512,False,c.byref(pos))==0
    fun('mtmd_input_chunks_free',None,P)(chunks)
    fun('mtmd_bitmap_free',None,P)(bmp)
    assert pos.value>100
    return pos.value
def run(seq,pos,outputs):
    n=len(seq)
    ids=(I*n)(*seq)
    ps=(I*n)(*range(pos,pos+n))
    mask=(c.c_int8*n)(*([0]*(n-outputs)+[1]*outputs))
    bt=Batch(n,c.addressof(ids),None,c.addressof(ps),None,None,c.addressof(mask))
    assert fun('llama_decode',I,P,Batch)(ctx,bt)==0
    ptr=fun('llama_get_logits',c.POINTER(c.c_float),P)(ctx)
    a=np.ctypeslib.as_array(ptr,(outputs,N)).copy()
    assert np.isfinite(a).all()
    return a
def generate(q,pos,forced=None):
    assert fun('llama_memory_seq_rm',B,P,I,I,I)(mem,0,pos,-1)
    prompt=tokenize(' '+q+'?'+('<end_of_turn>\n<start_of_turn>model\n' if med else ' [/INST]'))
    if forced is not None:return run(prompt+forced[:-1],pos,len(forced))
    seq=prompt
    z=[];ans=[];tokens=[]
    for _ in range(12):
        a=run(seq,pos,1)
        z.append(a[0]);pos+=len(seq)
        i=int(a.argmax());tokens.append(i)
        if fun('llama_vocab_is_eog',B,P,I)(vocab,i):break
        ans.append(piece(i));seq=[i]
    return b''.join(ans).decode(errors='replace').strip(),tokens,np.stack(z)
def logp(a):
    z=a.astype(float)
    z-=z.max(1,keepdims=True)
    return z-np.log(np.exp(z).sum(1,keepdims=True))
def main():
    with open(D/'cohort.csv',encoding='utf8') as f:rows=list(csv.DictReader(f))
    for k in dict.fromkeys(r['img_name'] for r in rows):
        img=Image.open(cache/(k+'.png')).convert('RGB')
        w,h=img.size
        rect=[(x,y,x+w//2,y+h//2) for y in [0,h-h//2] for x in [0,w-w//2]]
        gr=np.hypot(*np.gradient(np.array(img.convert('L'),float)))
        tile=int(np.argmax([gr[y:b,x:a].mean() for x,y,a,b in rect]))
        color=tuple(np.array(img).mean((0,1)).round().astype(int))
        for view,idx in [('original',None),('target',tile),('control',3-tile)]:
            file=D/f'{name}_{k[:8]}_{view}.json'
            if file.exists():continue
            print(time.ctime(),name,k[:8],view,flush=True)
            im=img.copy()
            if idx is not None:im.paste(color,rect[idx])
            pos=prefill(im)
            print('prefix',pos,flush=True)
            rec=[]
            for j,row in enumerate(rows):
                if row['img_name']!=k:continue
                path=cache/f'{name}_{j}.npz'
                if idx is None:
                    answer,ids,z=generate(row['question'],pos)
                    np.savez(path,z=z,ids=ids)
                    lp=logp(z)
                    p=np.exp(lp[0]);top=np.sort(p)[-2:]
                    rec.append(dict(j=j,answer=answer,tile=tile,tokens=ids,confidence=top[-1],neg_entropy=p@lp[0],prob_margin=top[-1]-top[-2],seq_logp=lp[np.arange(len(ids)),ids].mean()))
                else:
                    f=np.load(path)
                    lp=logp(f['z'])
                    edit=logp(generate(row['question'],pos,f['ids'].tolist()))
                    rec.append(dict(j=j,kl=float((np.exp(lp)*(lp-edit)).sum(1).mean())))
                print(j,rec[-1].get('answer',rec[-1].get('kl')),flush=True)
            file.write_text(json.dumps(rec,indent=1),encoding='utf8')
    # Labels enter only after inference for first-token temperature fitting.
    import pandas as pd
    raw=pd.read_csv(D.parent/'pathvqa_manifest.csv',keep_default_na=False)
    refs=pd.concat([raw[raw.img_name==k] for k in dict.fromkeys(r['img_name'] for r in rows)])
    assert refs.question.tolist()==[r['question'] for r in rows]
    np.savez_compressed(D/(name+'_first.npz'),z=np.array([np.load(cache/f'{name}_{j}.npz')['z'][0] for j in range(len(rows))]),labels=[tokenize(s)[0] for s in refs.answer])
if __name__=='__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
