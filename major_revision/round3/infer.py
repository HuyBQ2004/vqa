from pathlib import Path
import sys,os,hashlib,json
from plan import D
import pandas as pd
import numpy as np
from PIL import Image
name=sys.argv[1]
assert name in ('llava','medgemma')
mode=sys.argv[2]
assert mode in ('pilot','full')
# Bind to the pinned Windows b13361 inference routine with an explicit prompt and limit.
src=(D.parent/'round2/vlm.py').read_text(encoding='utf-8-sig').split('def main():')[0]
assert 'range(12)' in src and 'Answer with the shortest correct phrase.' in src
src=src.replace('range(12)','range(32)').replace('Answer with the shortest correct phrase. For yes/no questions respond only yes or no.', 'Give only the final answer. For a binary question write exactly Yes or No. Otherwise write one medical term or a short noun phrase. Do not explain.')
src=src.replace("prompt=tokenize(' '+q+'?'", "prompt=tokenize(' '+q+'?'")
exec(src)
cache=Path(os.environ['TEMP'])/'vqa_round3'
path=D/'runs'/name
path.mkdir(parents=True,exist_ok=True)
rows=pd.read_csv(D/'questions.csv',keep_default_na=False)
if mode=='pilot':rows=rows[rows.pilot]
def write(p,d):
    partial=p.with_suffix('.tmp')
    partial.write_text(json.dumps(d,ensure_ascii=False,indent=1),encoding='utf8')
    partial.replace(p)
for key,g in rows.groupby('img_name',sort=False):
    final=path/(key+'.json')
    if final.exists():continue
    im=Image.open(cache/(key+'.png')).convert('RGB')
    assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==key
    w,h=im.size
    rect=[(x,y,x+w//2,y+h//2) for y in [0,h-h//2] for x in [0,w-w//2]]
    color=tuple(np.asarray(im).mean((0,1)).round().astype(int))
    a=int(g.tile.iloc[0])
    rec={}
    for tile in [None,a,3-a]:
        print(time.ctime(),key[:8],tile,flush=True)
        view=im.copy()
        if tile is not None:view.paste(color,rect[tile])
        pos=prefill(view)
        for row in g.itertuples():
            j=row.row
            if tile is None:
                text,ids,z=generate(row.question,pos)
                lp=logp(z);p=np.exp(lp[0]);top=np.sort(p)[-2:]
                rec[j]=dict(row=j,answer=text,tokens=ids,confidence=top[-1],neg_entropy=p@lp[0],prob_margin=top[-1]-top[-2],seq_logp=lp[np.arange(len(ids)),ids].mean(),tile=row.tile)
                np.save(cache/f'{name}_{j}.npy',z)
            else:
                lp=logp(np.load(cache/f'{name}_{j}.npy'))
                edit=logp(generate(row.question,pos,rec[j]['tokens']))
                rec[j]['target' if tile==row.tile else 'control']=float((np.exp(lp)*(lp-edit)).sum(1).mean())
    np.savez_compressed(path/(key+'.npz'),first=np.stack([np.load(cache/f'{name}_{j}.npy')[0] for j in rec]))
    write(final,list(rec.values()))
    for j in rec:(cache/f'{name}_{j}.npy').unlink()
# Only calibration answers enter temperature fitting.
raw=pd.read_csv(D.parent/'pathvqa_predictions.csv',keep_default_na=False)
write(path/(mode+'_labels.json'),{str(j):tokenize(raw.answer[j])[0] for j in rows.loc[rows.split=='validation','row']})
print('Complete',name,mode,flush=True)
os._exit(0)

