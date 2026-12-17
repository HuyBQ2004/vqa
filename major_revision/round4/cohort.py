from data_rad import *
import pandas as pd,numpy as np,io
from PIL import Image
def rgb(a):return Image.open(io.BytesIO(a["bytes"])).convert("RGB")
def data():
 d=pd.concat([pd.read_parquet(folder/n).assign(source=n.split('-')[0]) for n in F],ignore_index=True)
 d['image_id']=d.image.map(lambda x:hashlib.sha256(rgb(x).tobytes()).hexdigest())
 s=pd.read_csv(p/'extended_results/vqarad_split.csv')
 d['split']=d.image_id.map(s.set_index("image_id").split.to_dict())
 return d
if __name__=="__main__":
 d=data()
 print(d.groupby(['source','split']).image_id.nunique(),d.image_id.nunique())
 print(d.query("split=='test'").groupby('image_id').size().describe())
 print(d[d.source=='test'].image_id.nunique())
 print(d.head(3)[['question','answer']])
