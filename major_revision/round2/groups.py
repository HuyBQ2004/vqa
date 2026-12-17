from images import *
import re
from sklearn.metrics import roc_auc_score
meta=pd.concat([pd.DataFrame(json.loads(z.read('Slake1.0/'+k+'.json'))) for k in ['train','validate','test']])
meta=meta[meta.q_lang=='en'].copy()
s=pd.read_csv('modality.csv')
def norm(x):return ' '.join(re.findall(r'[a-z0-9]+',x.lower()))
for df in [s,meta]:df['q']=df.question.map(norm)
keys=['img_name','q']
counts=meta.groupby(keys).content_type.nunique()
meta=meta[keys+['content_type']].drop_duplicates().set_index(keys)
meta=meta.loc[counts[counts==1].index].reset_index()
s=s.merge(meta,how='left',on=keys,validate='many_to_one')
s['type']=s.content_type.fillna('unresolved')
s.loc[s.q.str.startswith('does the picture contain '),'type']='Presence'
assert len(s)==1028
s.to_csv('semantic_groups.csv',index=False)
def metrics(g):
    return dict(n=len(g),images=g.img_name.nunique(),accuracy=g.correct_ce_only.mean(),swapped=g.within.mean(),loss=g.loss.mean())
rows=[dict(group=key,**metrics(g)) for key,g in s.groupby('type')]
print(pd.DataFrame(rows).round(5).to_string(index=False))
pd.DataFrame(rows).to_csv('group_shuffling.csv',index=False)
p=pd.read_csv(ROOT/'extended_results/test_calibrated_predictions.csv').query("selector=='predicted_logit' and sigma==5").copy()
assert (p.img_name.to_numpy()==s.img_name.to_numpy()[p.sample_idx]).all()
p['group']=s.type.to_numpy()[p.sample_idx]
rows=[]
for label,g in p.groupby('group'):
    f=lambda k:roc_auc_score(g.correct,g[k]) if g.correct.nunique()==2 else np.nan
    rows.append(dict(group=label,n=len(g),images=g.img_name.nunique(),hits=g.correct.sum(),base=f('p_base'),extended=f('p_extended')))
print(pd.DataFrame(rows).round(5).to_string(index=False))
pd.DataFrame(rows).to_csv('group_detection.csv',index=False)
import sys
sys.path.insert(0,str(ROOT/'major_revision'))
from nested import auc_statistic
for row in rows:
    g=p[p.group==row['group']]
    ids=pd.factorize(g.img_name,sort=True)[0]
    n=ids.max()+1
    rng=np.random.default_rng(2026)
    m1,m2=[auc_statistic(g.correct.to_numpy(),g[k].to_numpy()) for k in ['p_base','p_extended']]
    deltas=[]
    for _ in range(5000):
        w=np.bincount(rng.integers(n,size=n),minlength=n)[ids]
        deltas.append(m2(w)-m1(w))
    row['lower'],row['upper']=np.nanpercentile(deltas,[2.5,97.5])
    row['valid']=int(np.isfinite(deltas).sum())
pd.DataFrame(rows).to_csv('group_detection.csv',index=False)
