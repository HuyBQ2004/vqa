import numpy as np,pandas as pd
from itertools import product
d=pd.read_csv('oof_kl.csv',keep_default_na=False)
q=pd.read_csv('liver_qc.csv')
print('QC',len(q),sum(q.box_coverage>=.9),sum(q.visible>0),q.generic.sum(),q.outline_pixels.count(),q.square_pixels.count())
print(d.groupby(['operator','kind']).size())
print(pd.read_csv('eligibility.csv',keep_default_na=False).groupby('answer').box.sum())
rng=np.random.default_rng(2026)
def view(op,kind):
    a=d[(d.operator==op)&(d.kind==kind)].set_index('img_name')
    assert a.index.is_unique
    return a
def test(y):
    n=len(y)
    means=y[rng.integers(n,size=(5000,n))].mean(1)
    if n<=16:
        p=(abs(np.array(list(product([-1,1],repeat=n)))@y)>=abs(y.sum())-1e-12).mean()
    else:
        k=sum((abs(rng.choice([-1,1],size=(1000,n))@y)>=abs(y.sum())-1e-12).sum() for _ in range(100))
        p=(k+1)/100001
    l,h=np.quantile(means,[.025,.975])
    return dict(n=n,mean=y.mean(),median=np.median(y),positive=int((y>0).sum()),low=l,high=h,p=p)
rows=[]
for kind in ['modality','main','strict']:
    a=view('box','focus').join(view('box',kind),rsuffix='_c',how='inner')
    if a.empty:continue
    assert (a.area==a.area_c).all()
    a['dc']=a.confidence-a.confidence_c
    a['dh']=a.entropy-a.entropy_c
    y=(a.delta-a.delta_c).to_numpy()
    x=np.c_[np.ones(len(y)),a.dc,a.dh]
    def adj(i):return np.linalg.lstsq(x[i],y[i],rcond=None)[0][0]
    l,h=np.quantile([adj(i) for i in rng.integers(len(y),size=(5000,len(y)))],[.025,.975])
    rows.append(dict(kind=kind,**test(y),focus=a.delta.mean(),other=a.delta_c.mean(),abs_dc=a.dc.abs().mean(),abs_dh=a.dh.abs().mean(),adjusted=adj(slice(None)),adj_low=l,adj_high=h,without_largest=np.delete(y,abs(y).argmax()).mean()))
    a.assign(interaction=y).to_csv('pairs_'+kind+'.csv')
    print(kind,a.category_c.value_counts().to_dict())
a=view('outline','focus')
b=view('square','focus')
ids=a.index.intersection(b.index)
for kind,t in [('outline',a),('square',b),('outline_common',a.loc[ids]),('square_common',b.loc[ids])]:
    if t.empty:continue
    k=kind.split('_')[0]
    m=q.set_index('img_name').loc[t.index]
    rows.append(dict(kind=kind,**test(t.delta.to_numpy()),target=t.target.mean(),control=t.control.mean(),pixels=t.area.median(),small=t.area.min(),large=t.area.max(),distance=m[k+'_distance'].mean(),random_distance=m[k+'_avg_distance'].mean()))
if len(ids):rows.append(dict(kind='outline_minus_square',**test((a.loc[ids].delta-b.loc[ids].delta).to_numpy())))
r=pd.DataFrame(rows)
r.to_csv('interaction.csv',index=False)
print(r.round(6).to_string(index=False))
