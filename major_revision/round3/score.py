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

mode=sys.argv[1] if len(sys.argv)>1 else 'pilot'
assert mode in ('pilot','full')
d=pd.read_csv('questions.csv',keep_default_na=False)
if mode=='pilot':d=d[d.pilot].reset_index(drop=True)
g=pd.read_csv('../pathvqa_predictions.csv',keep_default_na=False).iloc[d.row].reset_index(drop=True)
for col in ['img_name','question','split']:assert d[col].equals(g[col])
assert (d.tile==g.target_tile).all()
assert d.groupby('img_name').split.nunique().max()==1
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

checks=[]
for name in ['llava','medgemma']:
    path=Path('runs')/name
    def read(k):return json.loads((path/(k+'.json')).read_text(encoding='utf8'))
    labels=read(mode+'_labels')
    res=[];logits=[]
    for k,part in d.groupby('img_name',sort=False):
        r=read(k)
        assert [a['row'] for a in r]==part.row.tolist()
        assert [a['tile'] for a in r]==part.tile.tolist()
        res.extend(r)
        with np.load(path/(k+'.npz')) as f:z=f['first'].astype(float)
        assert len(z)==len(part)
        assert np.allclose(np.exp(z.max(1)-logsumexp(z,axis=1)),[a['confidence'] for a in r])
        if part.split.iloc[0]=='validation':logits.append(z)
    z=np.vstack(logits)
    label=np.array([labels[str(i)] for i in d.row[cal]])
    def loss(t):
        a=z/np.exp(t)
        return (logsumexp(a,axis=1)-a[np.arange(len(a)),label]).mean()
    temp=np.exp(minimize_scalar(loss,bounds=(-4,4),method='bounded').x)
    del z,logits
    scaled=[]
    for k in d.img_name.unique():
        with np.load(path/(k+'.npz')) as f:z=f['first'].astype(float)/temp
        scaled.extend(np.exp(z.max(1)-logsumexp(z,axis=1)))
    t=d.join(pd.DataFrame(res).drop(columns=['row','tile']))
    t['scaled_confidence']=scaled
    for group,a in t[~cal].groupby('format'):
        words=a.answer.map(norm)
        checks.append(dict(model=name,group=group,n=len(a),reference_yes=sum(a.reference=='yes'),yes=sum(words=='yes'),no=sum(words=='no'),starts_binary=words.map(lead).isin(['yes','no']).sum(),empty=sum(words==''),at_cap=sum(a.tokens.map(len)==32),max_length=a.tokens.map(len).max(),median_length=a.tokens.map(len).median(),temperature=temp))
    t['delta_kl']=t.target-t.control
    t['S']=np.sign(t.delta_kl)*np.log1p(1000*t.delta_kl.abs())
    t['temperature']=temp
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
        t.to_csv(mode+'_'+name+'_'+rule+'.csv',index=False)
s=pd.DataFrame(summary)
s.to_csv(mode+'_vlm_metrics.csv',index=False)
pd.DataFrame(curves,columns=['model','scoring','group','score','coverage','risk']).to_csv(mode+'_vlm_curves.csv',index=False)
pd.DataFrame(checks).to_csv(mode+"_diagnostics.csv",index=False)
print(s.reindex(columns=['model','scoring','group','hits','n','cal_hits','auc_M1','auc_M2','gain','aurc_M1','aurc_M2','risk50_M2','coverage20_M2']).round(5).to_string(index=False))
