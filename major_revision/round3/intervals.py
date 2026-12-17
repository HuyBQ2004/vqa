"""Exploratory paired full-run intervals, conditional on validation fitting."""
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
out=[]
for model in ['medgemma','llava']:
    d=pd.read_csv('full_'+model+'_exact.csv',keep_default_na=False).query("split=='test'")
    assert d.img_name.nunique()==100
    for group,v in [('all',d),*d.groupby('format')]:
        ids,names=pd.factorize(v.img_name)
        y=v.correct.to_numpy()
        a,b=[pd.to_numeric(v[k],errors='coerce').to_numpy() for k in ['M1','M2']]
        est=[]
        if np.isfinite(a+b).all() and len(set(y))==2:
            rng=np.random.default_rng(2026)
            for counts in rng.multinomial(len(names),np.ones(len(names))/len(names),5000):
                w=counts[ids]
                if len(set(y[w>0]))==2:
                    est.append(roc_auc_score(y,b,sample_weight=w)-roc_auc_score(y,a,sample_weight=w))
        lo,hi=np.quantile(est,[.025,.975]) if est else (np.nan,np.nan)
        out.append(dict(model=model,group=group,n=len(v),images=len(names),valid=len(est),low=lo,high=hi))
pd.DataFrame(out).to_csv('full_intervals.csv',index=False)
