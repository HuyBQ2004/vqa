import pandas as pd,hashlib
from data_rad import folder
from pathlib import Path
src=(Path(__file__).resolve().parent.parent/'round2/vlm.py').read_text(encoding='utf-8-sig').split('def main():')[0]
assert 'range(12)' in src
exec(src.replace("q+'?'+","q+").replace('range(12)','range(16)'))
assert name in ('llava','medgemma')
n=int(sys.argv[2])
assert n in (12,59)
a=pd.read_csv('inputs.csv',keep_default_na=False).query('order<@n')
out=D/('rad'+str(n))/name
out.mkdir(exist_ok=True,parents=True)
for i in range(n):
    g=a[a.order==i]
    key=g.image_id.iloc[0]
    f=out/(str(i)+'.json')
    if f.exists():continue
    im=Image.open(folder/'rgb'/(key+'.png')).convert('RGB')
    assert hashlib.sha256(im.tobytes()).hexdigest()==key
    print(time.ctime(),i,len(g),flush=True)
    pos=prefill(im)
    data=[]
    for j in [i,(i+1)%n]:
        for r in a[a.order==j].itertuples():
            if i==j:
                txt,ids,z=generate(r.question,pos)
                lp=logp(z)
                data.append(dict(row=r.row,answer=txt,ids=ids,seq_lp=lp[np.arange(len(ids)),ids].mean(),maxprob=np.exp(lp[0].max()),first=int(z[0].argmax())))
            else:
                z=generate(r.question,pos,[0])
                data.append(dict(row=r.row,first=int(z[0].argmax())))
            np.save(out/(str(r.row)+('_orig' if i==j else '_donor')+'.npy'),z[0])
    f.with_suffix('.tmp').write_text(json.dumps(data,indent=1),encoding='utf8')
    f.with_suffix('.tmp').replace(f)
print('completed',name,flush=True)
os._exit(0)
