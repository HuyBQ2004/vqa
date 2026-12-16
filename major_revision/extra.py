import pandas as pd,numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack
D=Path(__file__).resolve().parent
d=pd.read_csv(D/'pathvqa_predictions.csv',keep_default_na=False)
c=d.split=='validation'
t=pd.read_csv(D/'audit_test.csv',keep_default_na=False)
v=TfidfVectorizer(ngram_range=(1,2),min_df=2).fit(d.question[c])
X=v.transform(d.question)
for k in [0,1]:
    cols=['confidence','neg_entropy','prob_margin','scaled_confidence','seq_logp']+['s_mean']*k
    Z=hstack([X,StandardScaler().fit(d.loc[c,cols]).transform(d[cols])]).tocsr()
    p=LogisticRegression(max_iter=2000).fit(Z[c.to_numpy()],d.correct[c]).predict_proba(Z[(~c).to_numpy()])[:,1]
    t['text_joint'+str(k)]=p
    for label,g in [('all',t),*t.groupby('format')]:print(k,label,roc_auc_score(g.correct,g['text_joint'+str(k)]))
t[['img_name','question','text_joint0','text_joint1']].to_csv(D/'text_joint.csv',index=False)
alias={'red blood cells':'erythrocytes','white blood cells':'leukocytes','red blood cell':'erythrocyte','white blood cell':'leukocyte','oedema':'edema','tumour':'tumor','haemorrhage':'hemorrhage','oesophagus':'esophagus','large bowel':'large intestine','small bowel':'small intestine'}
o=t[t.format=='open'].copy()
def norm(x):return x.str.replace('^(the|a|an) ','',regex=True).replace(alias)
o['normalized']=(norm(o.answer)==norm(o.generated)).astype(int)
print(o.normalized.sum(),o.answer.isin(alias).sum(),o.generated.isin(alias).sum())
o[['img_name','question','answer','generated','correct','normalized']].to_csv(D/'semantic_check.csv',index=False)
sample=pd.concat([g.sample(min(25,len(g)),random_state=2026) for _,g in o.groupby(['group','correct'])]).sample(frac=1,random_state=2026)
review=sample[['img_name','question','answer','generated']].copy()
review['judgment']=''
review['reason']=''
review.to_csv(D/'expert_form.csv',index=False)
print(len(sample))
m=pd.read_csv(D/'pathvqa_manifest.csv',keep_default_na=False)
vocab=set(' '.join(m.answer[m.split=='train']).split())
g=o[o.answer.map(lambda s:set(s.split())<=vocab)]
print('reachable',len(g),g.correct.sum(),[roc_auc_score(g.correct,g[k]) for k in ['M1','M2_mean']])
for col in ['M1','M2_mean']:
    a=t.sort_values(col,ascending=False,kind='stable')
    risk=(1-a.correct.to_numpy()).cumsum()/np.arange(1,len(a)+1)
    print(col,'ties',len(a)-a[col].nunique(),[risk[int(np.ceil(len(a)*c))-1] for c in [.25,.5,.75]])
    pd.DataFrame(dict(coverage=np.arange(1,len(a)+1)/len(a),risk=risk,score=a[col].to_numpy())).to_csv(D/(col+'_coverage.csv'),index=False)
for name,group in [('all',t),*t.groupby('format')]:
    seen=group.question.isin(d.question[c])
    print(name,'overlap',seen.sum(),len(group))
    for flag,g in group.groupby(seen):
        print(flag,len(g),g.correct.sum(),[round(roc_auc_score(g.correct,g[k]),6) for k in ['Q','M1','M2_mean','text_joint0','text_joint1']])
    scores=[]
    for question,g in group.groupby('question'):
        if g.correct.nunique()<2:continue
        a,b=g[g.correct==1],g[g.correct==0]
        costs=[len(a)*len(b)]
        for k in ['Q','M1','M2_mean','text_joint0','text_joint1']:
            diff=a[k].to_numpy()[:,None]-b[k].to_numpy()
            costs.append((diff>0).sum()+.5*(diff==0).sum())
        scores.append(costs)
    vals=np.sum(scores,axis=0)
    print('same question',len(scores),vals[0],vals[1:]/vals[0])
# Conditional concordance among identical questions on distinct images.
t['ix']=pd.factorize(t.img_name,sort=True)[0]
pairs=[]
for _,g in t.groupby('question'):
    if g.correct.nunique()<2:continue
    a,b=g[g.correct==1],g[g.correct==0]
    i,j=np.where(a.ix.to_numpy()[:,None]!=b.ix.to_numpy())
    pairs.append(pd.DataFrame({'a':a.index.to_numpy()[i],'b':b.index.to_numpy()[j]}))
pairs=pd.concat(pairs,ignore_index=True)
A=t.loc[pairs.a].reset_index(drop=True)
B=t.loc[pairs.b].reset_index(drop=True)
assert (A.question==B.question).all()
for k in ['Q','M1','M2_mean','text_joint0','text_joint1']:
    pairs[k]=(A[k]>B[k])*1.+(A[k]==B[k])*.5
print('distinct images',len(pairs),A.question.nunique(),pairs.mean(),A.question.value_counts().iloc[0])
rng=np.random.default_rng(2026)
diff=(pairs.M2_mean-pairs.M1).to_numpy()
ids=A.ix.to_numpy()
jds=B.ix.to_numpy()
N=t.ix.nunique()
draws=[]
for _ in range(5000):
    w=np.bincount(rng.integers(N,size=N),minlength=N)
    ww=w[ids]*w[jds]
    if ww.sum():draws.append((ww*diff).sum()/ww.sum())
print(len(draws),np.percentile(draws,[2.5,97.5]))
pairs.to_csv(D/'identical_questions.csv',index=False)
