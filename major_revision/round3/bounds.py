"""Sharp fixed-ranking bounds, not estimates of human correctness."""
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
d=pd.read_csv('../audit_test.csv',keep_default_na=False)
rows=[]
for g in ['open','pooled']:
    b=(d if g=='pooled' else d[d.format=='open']).reset_index(drop=True)
    dif=b.M2_mean.rank()-b.M1.rank()
    y=b.correct.to_numpy()
    pos=int(y.sum())
    who=b[(b.format=='open')&(b.correct==0)].index
    ix=dif.loc[who].sort_values().index
    sums=np.r_[0,dif.loc[ix].cumsum().to_numpy()]
    baseline=dif[y==1].sum()
    for k in [0,1,5,10,25,50,100,250]:
        n=pos+k
        den=n*(len(y)-n)
        lo=(baseline+sums[k])/den
        hi=(baseline+sums[-1]-sums[len(ix)-k])/den
        for idx,bound in [(ix[:k],lo),(ix[len(ix)-k:],hi)]:
            v=y.copy()
            v[idx]=1
            actual=roc_auc_score(v,b.M2_mean)-roc_auc_score(v,b.M1)
            assert np.isclose(actual,bound,atol=1e-12)
        rows.append(dict(cohort=g,rescued=k,min_gain=lo,max_gain=hi))
a=pd.DataFrame(rows)
a.to_csv('label_bounds.csv',index=False)
print(a.round(7).to_string(index=False))
