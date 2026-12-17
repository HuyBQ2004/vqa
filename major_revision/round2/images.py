import io,json,zipfile,os
import numpy as np,pandas as pd
from PIL import Image
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
z=zipfile.ZipFile(os.getenv('SLAKE_ZIP',ROOT.parents[1]/'Slake.zip'))
meta=pd.DataFrame(json.loads(z.read('Slake1.0/test.json')))
a=pd.read_csv(ROOT/'extended_results/biomedclip_qa.csv').query("split=='test' and cohort=='identification'").copy()
def load(n,kind='source.jpg'):
    return Image.open(io.BytesIO(z.read('Slake1.0/imgs/'+n.replace('source.jpg',kind)))).convert('RGB')
def seg(n):
    m=np.asarray(load(n,'mask.png'))
    if np.all(m==m[:,:,:1]) and set(np.unique(m))<=codes.keys()|{0}:return m[:,:,0]
codes={int(s.split(':')[0]):s.split(':')[1].strip().lower() for s in z.read('Slake1.0/mask.txt').decode().splitlines()}
if __name__=='__main__':
    print(meta.groupby('modality').img_name.nunique())
    print(meta.content_type.value_counts())
    for row in a.itertuples():
        m=seg(row.img_name)
        print(row.sample_idx,row.img_name.split('/')[0],row.reference, None if m is None else np.unique(m))
