from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from scipy.stats import rankdata
def auc(y,s):
    p=y.sum()
    if p==0 or p==len(y):return np.nan
    return (rankdata(s)[y==1].sum()-p*(p+1)/2)/p/(len(y)-p)
def check(y,s,r,name):
    assert np.isclose(auc(y,s),getattr(r,'auc_'+name),equal_nan=True)
    order=sorted(range(len(s)),key=lambda i:-s[i])
    a=np.cumsum(1-y[order])/np.arange(1,len(s)+1)
    assert np.isclose(a.mean(),getattr(r,'aurc_'+name))
    for p in [25,50,75]:assert np.isclose(a[int(np.ceil(len(y)*p/100))-1],getattr(r,'risk%d_'%p+name))
    for p in [20,30]:assert np.isclose(max([0]+[i+1 for i,v in enumerate(a) if v<=p/100])/len(y),getattr(r,'coverage%d_'%p+name))
manifest=Path('SHA256SUMS.txt')
if manifest.exists():
 for l in manifest.read_text().splitlines():
    assert hashlib.sha256(Path(l[66:]).read_bytes()).hexdigest()==l[:64],l
 print('Manifest',len(manifest.read_text().splitlines()))
a=pd.read_csv('path_labels.csv')
d=pd.read_csv('../audit_test.csv',keep_default_na=False)
assert a.img_name.equals(d.img_name) and (a[['M1','M2_mean','correct']]==d[['M1','M2_mean','correct']]).all().all()
assert a.label_exact.equals(d.correct) and a.label_mesh.equals(d.correct)
assert len(a)==6109 and a.img_name.nunique()==858
e=pd.read_csv('encounters.csv')
assert e.groupby('encounter').split.nunique().max()==1 and e.groupby('encounter').size().eq(3).all() and len(e)==279
assert len(set(e.encounter[e.split=='heldout']))==31
for r in pd.read_csv('path_metrics.csv').itertuples():
    g=a if r.group=='pooled' else a[a.format=='open']
    y=g['label_'+r.method].to_numpy()
    assert y.sum()==r.positive and len(y)==r.n and (y>=g.correct).all()
    assert (a.loc[a.format=='binary','label_'+r.method]==a.loc[a.format=='binary','correct']).all()
    check(y,g.M1.to_numpy(),r,'M1')
    check(y,g.M2_mean.to_numpy(),r,'M2')
print('PathVQA labels, fixed scores, AUROCs and selective metrics verified.')
if Path('rad_vlm_metrics.csv').exists():
 for r in pd.read_csv('rad_vlm_metrics.csv').itertuples():
    t=pd.read_csv('rad_'+r.model+'_'+r.scoring+'.csv',keep_default_na=False)
    assert len(t)==149 and t.img_name.nunique()==20 and t.groupby('img_name').split.nunique().max()==1
    assert np.allclose(t.delta_kl,t.target-t.control)
    assert not set(t.img_name)&set(pd.read_csv('../round4/rad12/medgemma_scores.csv').image_id)
    g=t[t.split=='test']
    if r.group!='all':g=g[g.format==r.group]
    assert len(g)==r.n and g.correct.sum()==r.hits
    for name in ['M1','M2']:
        if g[name].eq('').any():assert pd.isna(getattr(r,'auc_'+name))
        else:check(g.correct.to_numpy(),g[name].to_numpy(float),r,name)
 print('VQA-RAD split, scores and descriptive metrics verified.')

