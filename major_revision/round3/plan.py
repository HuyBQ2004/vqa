from pathlib import Path
import hashlib,os,json,io,sys
from PIL import Image
import pandas as pd
D=Path(__file__).resolve().parent
tmp=Path(os.environ['TEMP'])/'vqa_round3'
tmp.mkdir(exist_ok=True)
def h(x):return hashlib.sha256(('20261217-R3|'+x).encode()).hexdigest()
def create():
    data=pd.read_csv(D.parent/'pathvqa_predictions.csv',usecols=['img_name','split','question','target_tile'],keep_default_na=False)
    exclude=set(pd.read_csv(D.parent/'round2/cohort.csv').img_name)
    out=[]
    for split,n in [('validation',40),('test',100)]:
        part=data[data.split==split]
        names=sorted(set(part.img_name)-exclude,key=h)[:n]
        for i,k in enumerate(names):
            g=part[part.img_name==k]
            assert g.groupby('question').target_tile.nunique().max()==1
            j=min(g.index,key=lambda j:h(k+'|'+g.question[j]))
            out.append(dict(order=i,split=split,img_name=k,row=j,question=g.question[j],tile=int(g.target_tile[j]),unique_tiles=g.target_tile.nunique(),questions=g.question.nunique()))
    d=pd.DataFrame(out)
    assert d.img_name.nunique()==140
    d.to_csv(D/'plan.csv',index=False)
    print(d.groupby('split').agg(images=('img_name','size'),varied=('unique_tiles',lambda s:(s>1).sum())))
    return d
def extract(d):
    folder=Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))
    need=set(d.img_name)
    seen=set()
    for f in pd.read_csv(D.parent/'pathvqa_files.csv').itertuples():
        if f.filename.startswith('train'):continue
        path=folder/f.filename
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper()==f.Hash
        for obj in pd.read_parquet(path,columns=['image']).image:
            b=obj['bytes']; enc=hashlib.sha256(b).digest()
            if enc in seen:continue
            seen.add(enc)
            im=Image.open(io.BytesIO(b)).convert('RGB')
            key=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            if key in need:
                im.save(tmp/(key+'.png'))
                need.remove(key)
    assert not need,need
if __name__=='__main__':extract(create())
