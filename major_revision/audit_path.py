from nested import *
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
d=pd.read_csv(OUT/'pathvqa_predictions.csv',keep_default_na=False)
m=pd.read_csv(OUT/'pathvqa_manifest.csv',keep_default_na=False)
assert m.groupby('img_name').split.nunique().max()==1
assert m[m.split!='train'].reset_index(drop=True).equals(d[m.columns])
assert ((d.answer==d.generated)==d.correct).all()
cal=d.split=='validation'
t=d[~cal].copy()
base=['confidence','neg_entropy','prob_margin','scaled_confidence','seq_logp']
def fit(X,Y):
    return LogisticRegression(C=1,max_iter=2000).fit(X,d.correct[cal]).predict_proba(Y)[:,1]
v=TfidfVectorizer(ngram_range=(1,2),min_df=2)
t['Q']=fit(v.fit_transform(d.question[cal]),v.transform(t.question))
d['starter']=d.question.str.split().str[0]
t['starter']=d.starter[~cal]
t['format']=np.where(t.answer.isin(['yes','no']),'binary','open')
t['group']=np.where(t.format=='binary','binary',np.where(t.starter.isin(['where','how','what']),t.starter,'other'))
t['prefix']=t.starter.map(d[cal].groupby('starter').correct.mean()).fillna(d.correct[cal].mean())
features={'joint':base,'joint+S':base+['s_mean'],'S':['s_mean']}
for f in base:
    features['drop_'+f]=[x for x in base if x!=f]
    features['drop_'+f+'+S']=features['drop_'+f]+['s_mean']
for name,cols in features.items():
    sc=StandardScaler()
    t[name]=fit(sc.fit_transform(d.loc[cal,cols]),sc.transform(t[cols]))
for k in ['M0','M1','M2_mean','M2_blur2','M2_blur5']:t[k]=t[k].astype(float)
print('max deviation',abs(t.M1-t.joint).max(),abs(t.M2_mean-t['joint+S']).max())
def auc(g,k):return roc_auc_score(g.correct,g[k]) if g.correct.nunique()>1 else np.nan
out=[]
for label,g in [('all',t),('open',t[t.format=='open']),*t.groupby('group')]:
    rec=dict(group=label,n=len(g),images=g.img_name.nunique(),correct=g.correct.sum())
    rec.update({k:auc(g,k) for k in ['Q','prefix','M0','M1','M2_mean','M2_blur2','M2_blur5',*features]})
    if g.correct.nunique()>1:
        a,b=[auc_statistic(g.correct.to_numpy(),g[k].to_numpy()) for k in ['M1','M2_mean']]
        rng=np.random.default_rng(2026)
        ix=pd.factorize(g.img_name,sort=True)[0]
        n=ix.max()+1
        diff=[]
        for _ in range(5000):
            w=np.bincount(rng.integers(n,size=n),minlength=n)[ix]
            diff.append(b(w)-a(w))
        rec['lo'],rec['hi']=np.nanpercentile(diff,[2.5,97.5])
        rec['valid']=np.isfinite(diff).sum()
    out.append(rec)
r=pd.DataFrame(out)
print(r.round(6).to_string(index=False))
r.to_csv(OUT/'strata.csv',index=False)
t.to_csv(OUT/'audit_test.csv',index=False)
t[base+['s_mean','s_blur2','s_blur5','correct','M1','M2_mean']].corr(method='spearman').to_csv(OUT/'rho.csv')
for label,g in [('all',t),*t.groupby('format')]:
    print(label,g[base+['s_mean','correct','M1']].corr(method='spearman').s_mean)
for k in ['M1','M2_mean']:
    g=t.sort_values(k,ascending=False,kind='stable')
    risk=(1-g.correct.to_numpy()).cumsum()/np.arange(1,len(g)+1)
    print(k,[risk[int(np.ceil(len(g)*c))-1] for c in [.25,.5,.75]],[(np.where(risk<=c)[0].max(initial=-1)+1)/len(g) for c in [.1,.2,.3]],risk.mean())
    for x in ['binary','open']:
        for y in ['binary','open']:
            h=t[((t.format==x)&(t.correct==1))|((t.format==y)&(t.correct==0))]
            print(x,y,len(h[h.correct==1])*len(h[h.correct==0])/(2392*3717),auc(h,k))
train=set(' '.join(m.answer[m.split=='train']).split())
op=t[t.format=='open']
print('unreachable',sum(not set(a.split())<=train for a in op.answer))
print('delta ranks',abs(t.M1.rank()-t.M2_mean.rank()).describe())
