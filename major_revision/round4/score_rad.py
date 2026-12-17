import numpy as np,pandas as pd,sys,json,re
from pathlib import Path
from scipy.special import log_softmax
from sklearn.metrics import roc_auc_score
n=int(sys.argv[1]) if len(sys.argv)>1 else 12
path=Path('rad'+str(n))
a=pd.read_csv('inputs.csv',keep_default_na=False).query('order<@n').merge(pd.read_csv('references.csv',keep_default_na=False),on='row',validate='1:1')
a=a.rename(columns={'answer':'gold'}).set_index('row')
assert a.image_id.nunique()==n
def norm(s):return ' '.join(re.findall('[a-z0-9]+',s.lower()))
a['gold_norm']=a.gold.map(norm)
a['group']=np.where(a.gold_norm.isin(['yes','no']),'binary','open')
metrics=[]
for model in ['medgemma','llava']:
    root=path/model
    rec={};don={}
    for i in range(n):
        for v in json.loads((root/(str(i)+'.json')).read_text()):
            j=v['row']
            if 'ids' in v:
                assert a.loc[j,'order']==i and j not in rec
                rec[j]=v
            else:
                assert a.loc[j,'order']==(i+1)%n and j not in don
                don[j]=v['first']
    assert set(rec)==set(don)==set(a.index)
    b=a.join(pd.DataFrame.from_dict(rec,orient='index').drop(columns='row'))
    for j in b.index:
        x,y=[log_softmax(np.load(root/(str(j)+'_'+k+'.npy')).astype(float)) for k in ['orig','donor']]
        assert x.argmax()==rec[j]['first']==rec[j]['ids'][0] and y.argmax()==don[j]
        assert abs(np.exp(x.max())-rec[j]['maxprob'])<1e-7
        b.loc[j,'kl']=np.exp(x)@(x-y)
    b['flip']=b['first']!=pd.Series(don).reindex(b.index)
    b['pred']=b.answer.map(norm)
    b['lead']=b.pred.map(lambda s:s.split()[0] if s.split()[:1] in (['yes'],['no']) else s)
    b['exact']=b.pred==b.gold_norm
    b['leading']=b.lead==b.gold_norm
    b['cap']=b.ids.map(len)==16
    assert b.kl.min()>-1e-7
    b.drop(columns=['gold','gold_norm','question']).to_csv(path/(model+'_scores.csv'))
    for group,c in [('all',b),*b.groupby('group')]:
        r=dict(model=model,group=group,n=len(c),images=c.image_id.nunique(),hits=int(c.exact.sum()),leading_hits=int(c.leading.sum()),macro=c.groupby('image_id').exact.mean().mean(),ref_yes=int(sum(c.gold_norm=='yes')),ref_no=int(sum(c.gold_norm=='no')),start_yes=int(sum(c.lead=='yes')),start_no=int(sum(c.lead=='no')),cap=int(c.cap.sum()),flip=int(c.flip.sum()),mean_kl=c.kl.mean(),median_kl=c.kl.median())
        for k in ['maxprob','kl']:
            if c.exact.nunique()==2:r['auc_'+k]=roc_auc_score(c.exact,c[k])
        metrics.append(r)
summary=pd.DataFrame(metrics)
summary.to_csv(path/'metrics.csv',index=False)
print(summary.round(5).to_string(index=False))

