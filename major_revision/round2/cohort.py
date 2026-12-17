from pathlib import Path
import os,io,hashlib,json
import numpy as np,pandas as pd
from PIL import Image
D=Path(__file__).resolve().parent
data=Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))
cache=Path(os.environ['TEMP'])/'vqa_round2'
cache.mkdir(exist_ok=True)
rows=pd.read_csv(D.parent/'pathvqa_manifest.csv',keep_default_na=False)
sel=[]
for split in ['validation','test']:
    g=rows[rows.split==split]
    n=g.img_name.value_counts()
    keys=sorted(n[n>=10].index,key=lambda k:hashlib.sha256(('20261217'+k).encode()).digest())[:2]
    for k in keys:
        sel.append(g[g.img_name==k][['split','img_name','question']])
m=pd.concat(sel)
assert m.img_name.nunique()==4
m.to_csv(D/'cohort.csv',index=False)
print(m.groupby('img_name').size())
missing=set(m.img_name)
for f in pd.read_csv(D.parent/'pathvqa_files.csv').itertuples():
    if f.filename.startswith('train'):continue
    path=data/f.filename
    assert hashlib.sha256(path.read_bytes()).hexdigest().upper()==f.Hash
    for obj in pd.read_parquet(path,columns=['image']).image:
        im=Image.open(io.BytesIO(obj['bytes'])).convert('RGB')
        k=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        if k in missing:
            im.save(cache/(k+'.png'))
            missing.remove(k)
assert not missing
