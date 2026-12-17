"""External metric check on the public MORQA English WoundcareVQA test release."""
from data_rad import folder
import hashlib,urllib.request,json,re
from collections import Counter
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,cohen_kappa_score
f=folder/'morqa.json'
if not f.exists():urllib.request.urlretrieve('https://osf.io/download/6993cb3c4713ec888cc364dc/',f)
assert hashlib.sha256(f.read_bytes()).hexdigest()=='997f3186f78162789d9e3401531d71b127484b77a29f89b4ea01f4e75e8db01d'
a=pd.DataFrame(json.loads(f.read_bytes()))
assert set(a.lang)=={'en'} and set(a.dataset)=={'woundcare'}
keys=['encounter_id','author_id']
m=a[a.author_metric.isin(['A1','A2'])]
assert m.groupby(keys).system_input.nunique().eq(1).all()
g=m.drop_duplicates(keys).set_index(keys)
assert len(g)==279 and g.index.get_level_values(0).nunique()==93
refs=a[(a.metric=='overall')&a.author_id.isin(['annotator1','annotator2','annotator3'])].groupby('encounter_id').system_input.agg(list)
assert len(refs)==93 and refs.map(len).eq(3).all()
def tokens(t):return re.findall('[a-z0-9]+',t.lower())
def overlap(x,y):
    return 2*sum((Counter(x)&Counter(y)).values())/(len(x)+len(y))
x=pd.DataFrame(index=g.index)
for idx,t in g.system_input.items():
    u=tokens(t)
    vs=[tokens(r) for r in refs[idx[0]]]
    x.loc[idx,'exact']=int(u in vs)
    x.loc[idx,'best_f1']=max(overlap(u,v) for v in vs)
out=[]
for metric in ['overall','factual-accuracy','completeness','relevance']:
    b=m[m.metric==metric].pivot(index=keys,columns='author_metric',values='value').loc[x.index]
    assert b.shape==(279,2) and b.isna().sum().sum()==0
    ratings=(2*b).astype(int)
    assert np.array_equal(ratings,2*b)
    c,d=ratings.A1,ratings.A2
    z=pd.crosstab(c,d).reindex(index=range(3),columns=range(3),fill_value=0)
    yes=(c==2)&(d==2)
    out.append(dict(metric=metric,n=len(c),agree=int(sum(c==d)),agreement=(c==d).mean(),kappa=cohen_kappa_score(c,d,labels=[0,1,2]),linear_kappa=cohen_kappa_score(c,d,labels=[0,1,2],weights='linear'),both_full=int(yes.sum()),single_A=int(sum(c==2)),single_B=int(sum(d==2)),exact=int(x.exact.sum()),exact_with_full=int(x.loc[yes,'exact'].sum()),auc_f1=roc_auc_score(yes,x.best_f1),auc_exact=roc_auc_score(yes,x.exact),**{f'c{i}{j}':int(z.loc[i,j]) for i in range(3) for j in range(3)}))
pd.DataFrame(out).to_csv('morqa_summary.csv',index=False)
print(pd.DataFrame(out).round(4).to_string(index=False))
