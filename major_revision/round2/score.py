import pandas as pd,numpy as np,re,sys,json
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
def lead(t):return t.split()[0] if t.split()[:1] in (['yes'],['no']) else t
d=pd.read_csv('cohort.csv',keep_default_na=False)
keys=d.img_name.drop_duplicates().tolist()
raw=pd.read_csv('../pathvqa_predictions.csv',keep_default_na=False)
g=pd.concat([raw[raw.img_name==k] for k in keys],ignore_index=True)
assert d.equals(g[d.columns]) and set(g.img_name[g.split=='validation']).isdisjoint(g.img_name[g.split=='test'])
d['reference']=g.answer
d['format']=np.where(d.reference.isin(['yes','no']),'binary','open')
cal=d.split=='validation'
base=['confidence','neg_entropy','prob_margin','scaled_confidence','seq_logp']
summary=[];curves=[]
def evaluate(rows,name,rule):
    test=rows[~cal]
    for group,v in [('all',test),*test.groupby('format')]:
        y=v.correct.to_numpy()
        line=dict(model=name,scoring=rule,group=group,n=len(y),images=v.img_name.nunique(),hits=int(y.sum()),accuracy=y.mean(),cal_hits=int(rows.correct[cal].sum()),cal_n=int(cal.sum()),delta_kl=v.delta_kl.mean())
        for key in ['M1','M2']:
            scores=pd.to_numeric(v[key]).to_numpy()
            if not np.isfinite(scores).all():continue
            if len(set(y))>1:line['auc_'+key]=roc_auc_score(y,scores)
            risk=np.cumsum(1-y[np.argsort(-scores,kind='stable')])/np.arange(1,len(y)+1)
            line['aurc_'+key]=risk.mean()
            for p in [25,50,75]:line['risk%d_'%p+key]=risk[int(np.ceil(len(y)*p/100))-1]
            for p in [20,30]:line['coverage%d_'%p+key]=(np.where(risk<=p/100)[0].max(initial=-1)+1)/len(y)
            for i,r in enumerate(risk):curves.append([name,rule,group,key,(i+1)/len(y),r])
        if 'auc_M1' in line:line['gain']=line['auc_M2']-line['auc_M1']
        summary.append(line)
evaluate(d.assign(correct=g.correct,M1=g.M1,M2=g.M2_mean,delta_kl=g['mean']),'GRU archived','exact')
for name in sys.argv[1:] or ['matched','llava','medgemma']:
    f=np.load(name+'_first.npz')
    z=f['z'].astype('float64')
    label=f['labels']
    known=cal.to_numpy() & ((label!=1) if name=="matched" else True)
    def loss(t):
        a=z[known]/np.exp(t)
        return (logsumexp(a,axis=1)-a[np.arange(len(a)),label[known]]).mean()
    temp=np.exp(minimize_scalar(loss,bounds=(-4,4),method='bounded').x)
    def read(view):
        a=pd.DataFrame([r for k in keys for r in json.loads(Path(f'{name}_{k[:8]}_{view}.json').read_text(encoding='utf8'))])
        assert a.j.tolist()==list(range(len(d)))
        return a
    t=d.join(read('original'))
    t['target']=read('target').kl
    t['control']=read('control').kl
    t['delta_kl']=t.target-t.control
    t['S']=np.sign(t.delta_kl)*np.log1p(1000*t.delta_kl.abs())
    t['temperature']=temp
    t['scaled_confidence']=np.exp(z.max(1)/temp-logsumexp(z/temp,axis=1))
    assert np.allclose(t.confidence,np.exp(z.max(1)-logsumexp(z,axis=1)))
    assert (t.target>=-1e-7).all() and (t.control>=-1e-7).all()
    for rule in ['exact','leading']:
        y=t.answer.map(norm)
        if rule=='leading':y=y.map(lead)
        t['correct']=(y==t.reference).astype(int)
        for key,cols in [('M1',base),('M2',base+['S'])]:
            t[key]=np.nan
            if t.correct[cal].nunique()>1:
                fit=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
                fit.fit(t.loc[cal,cols],t.correct[cal])
                t.loc[~cal,key]=fit.predict_proba(t.loc[~cal,cols])[:,1]
        evaluate(t,name,rule)
        t.to_csv(name+'_'+rule+'.csv',index=False)
s=pd.DataFrame(summary)
s.to_csv('vlm_metrics.csv',index=False)
pd.DataFrame(curves,columns=['model','scoring','group','score','coverage','risk']).to_csv('vlm_curves.csv',index=False)
print(s[['model','scoring','group','hits','n','cal_hits','auc_M1','auc_M2','gain','aurc_M1','aurc_M2','risk50_M2','coverage20_M2']].round(5).to_string(index=False))
