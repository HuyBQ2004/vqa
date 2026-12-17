from pathlib import Path
import sys,os
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent/'round4'),str(D.parents[1])]
from cohort import *
from extended_audit import get_encoder,image_tensor
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from torch import nn
from torch.nn import functional as fn
fetch()
torch.set_num_threads(3)
d=data()
train=pd.read_csv(p/'extended_results/vqarad_split.csv',keep_default_na=False).query("split=='train'").reset_index(drop=True)
names=lambda s:sorted(set(d.image_id[d.split==s]),key=lambda k:hashlib.sha256(('RAD4|'+k).encode()).digest())
keys=names('validation')[:6]+names('test')[12:26]
assert len(set(keys))==20 and not set(keys)&set(train.image_id)
q=d[d.image_id.isin(keys)].copy()
q['row']=q.index
q['order']=q.image_id.map(keys.index)
q=q.sort_values(['order','row']).reset_index(drop=True)
cache=folder/'rgb'
cache.mkdir(exist_ok=True)
enc,side,mean,std=get_encoder('resnet18',Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))/'resnet.pth','cpu')
enc.eval().requires_grad_(False)
vec=TfidfVectorizer(ngram_range=(1,2),min_df=2)
Q=torch.tensor(vec.fit_transform(train.question).toarray(),dtype=torch.float32)
Y=torch.tensor((train.answer=='yes').to_numpy().astype(int))
ims=d.drop_duplicates('image_id').set_index('image_id').image
def encode(im):return image_tensor(im,side,mean,std)
def batch(t):return fn.normalize(enc(torch.stack(t)),dim=-1)
x={k:batch([encode(rgb(ims[k]))])[0] for k in train.image_id.unique()}
X=torch.cat([torch.stack([x[k] for k in train.image_id]),Q],1)
torch.manual_seed(2026)
head=nn.Sequential(nn.Linear(X.shape[1],128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,2))
opt=torch.optim.AdamW(head.parameters(),lr=.001)
for _ in range(20):
    for ix in torch.randperm(len(X)).split(64):
        opt.zero_grad();fn.cross_entropy(head(X[ix]),Y[ix]).backward();opt.step()
head.eval().requires_grad_(False)
for k,g in q.groupby('image_id'):
    im=rgb(ims[k]);im.save(cache/(k+'.png'))
    w,h=im.size
    rc=[(x,y,x+w//2,y+h//2) for y in [0,h-h//2] for x in [0,w-w//2]]
    grad=np.hypot(*np.gradient(np.asarray(im.convert('L'),float)))
    a=int(np.argmax([grad[y:b,x:r].mean() for x,y,r,b in rc]))
    views=[encode(im)]
    for tile in (a,3-a):
        v=im.copy();v.paste(tuple(np.asarray(im).mean((0,1)).round().astype(int)),rc[tile]);views.append(encode(v))
    z=batch(views)
    for j,qq in zip(g.index,torch.tensor(vec.transform(g.question).toarray(),dtype=torch.float32)):
        pr=head(torch.cat([z,qq.expand(3,-1)],1)).softmax(1)
        v=pr[:,pr[0].argmax()]
        q.loc[j,'tile']=a if v[1]<=v[2] else 3-a
q['tile']=q.tile.astype(int)
q[['image_id','row','order','split','source','tile']].to_csv('manifest.csv',index=False)
q[['image_id','row','order','split','question','tile']].to_csv('rad_inputs.csv',index=False)
q[['row','answer']].to_csv('rad_labels.csv',index=False)
print(q.groupby('split').size())
