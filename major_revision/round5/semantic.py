from pairs import *
from sklearn.metrics import roc_auc_score,cohen_kappa_score,balanced_accuracy_score,roc_curve
methods=['exact','token','mesh','bert','llm']
continuous=['token','bert','llm']
z=pd.concat([pd.read_csv(f+'.csv',float_precision='round_trip').set_index('key') for f in ['lex','bert','judge']],axis=1)
assert set(z.index)==set(pairs) and not z.isna().any().any()
z.loc[[k for k,v in pairs.items() if not all(t.strip() for t in v)],'llm']=0.
scores=links.join(z[methods],on='key')
table=scores.groupby(['dataset','row'],sort=False)[methods].max()
m=cohort.join(table.loc['morqa'])
assert m.groupby('encounter').split.nunique().max()==1
train=m[m.split=='development']
held=m[m.split=='heldout']
assert len(train)==186 and len(held)==93 and not set(train.encounter)&set(held.encounter)
cuts={'exact':1.,'mesh':1.}
for k in continuous:
    fpr,tpr,t=roc_curve(train.overall,train[k],drop_intermediate=False)
    cuts[k]=float(t[np.flatnonzero(np.isclose(tpr-fpr,(tpr-fpr).max(),rtol=0,atol=1e-12))[0]])
selected=max(continuous,key=lambda k:roc_auc_score(train.overall,train[k]))
Path('selection.json').write_text(json.dumps(dict(cuts=cuts,selected=selected),indent=2),encoding='utf8')
rng=np.random.default_rng(2026)
ids=held.encounter.unique()
draws=rng.integers(len(ids),size=(2000,len(ids)))
idx=held.groupby('encounter',sort=False).indices
take=np.array([idx[v] for v in ids])[draws].reshape(len(draws),-1)
def interval(y,x):
    # Paired positive-negative counts, including half for tied scores.
    pair=np.where(x[:,None]>x,1.,np.where(x[:,None]==x,.5,0.))
    w=np.stack([np.bincount(v,minlength=len(x)) for v in take])
    a=w*y;b=w*(1-y)
    den=a.sum(1)*b.sum(1)
    valid=den>0
    return np.quantile(((a@pair*b).sum(1)[valid]/den[valid]),[.025,.975])
rows=[]
single=held.drop(columns=methods).join(scores[scores.dataset=='morqa'].drop_duplicates('row').set_index('row')[methods])
for cohort_name,d in [('development',train),('heldout',held),('first_ref',single)]:
 for endpoint in ['overall','factual']:
    y=d[endpoint].to_numpy(int)
    for k in methods:
        v=d[k].to_numpy()
        pred=v>=cuts[k]
        lo,hi=interval(y,v) if cohort_name=='heldout' else (np.nan,np.nan)
        rows.append(dict(split=cohort_name,endpoint=endpoint,method=k,n=len(y),cases=d.encounter.nunique(),positives=y.sum(),cut=cuts[k],auroc=roc_auc_score(y,v),low=lo,high=hi,accuracy=(y==pred).mean(),balanced=balanced_accuracy_score(y,pred),kappa=cohen_kappa_score(y,pred),sensitivity=pred[y==1].mean(),specificity=1-pred[y==0].mean(),accepted=pred.sum()))
val=pd.DataFrame(rows)
val.to_csv('validation.csv',index=False)
print('selected',selected)
print(val.query("endpoint=='overall'")[['split','method','cut','auroc','low','high','balanced','kappa','accepted']].round(5).to_string(index=False))
m.drop(columns=['author_id','encounter_id','overall','factual']).to_csv('morqa_scores.csv',index=False)
q=path.join(table.loc['path'].add_prefix('score_'))
ix=q.format=='open'
assert np.array_equal(q.loc[ix,'score_exact'],q.loc[ix,'correct'])
out=q[['img_name','format','correct','M1','M2_mean']+[f'score_{k}' for k in methods]].copy()
curves=[];metrics=[]
for k in methods:
    lab=(q.correct.eq(1)|(ix & q['score_'+k].ge(cuts[k]))).astype(int)
    assert np.array_equal(lab[~ix],q.correct[~ix])
    out['label_'+k]=lab
    for grp,sel in [('pooled',np.ones(len(q),bool)),('open',ix)]:
        y=lab[sel].to_numpy()
        rec=dict(method=k,group=grp,selected=k==selected,n=len(y),positive=int(y.sum()),added=int(y.sum()-q.correct[sel].sum()),accuracy=y.mean())
        for tag,col in [('M1','M1'),('M2','M2_mean')]:
            s=q.loc[sel,col].to_numpy()
            rec['auc_'+tag]=roc_auc_score(y,s) if len(set(y))==2 else np.nan
            order=np.argsort(-s,kind='stable')
            risk=(1-y[order]).cumsum()/np.arange(1,len(s)+1)
            rec['aurc_'+tag]=risk.mean()
            for percent in [25,50,75]:rec['risk'+str(percent)+'_'+tag]=risk[int(np.ceil(len(s)*percent/100))-1]
            for percent in [20,30]:rec['coverage'+str(percent)+'_'+tag]=(np.where(risk<=percent/100)[0].max(initial=-1)+1)/len(s)
            curves.append(pd.DataFrame(dict(group=grp,method=k,model=tag,coverage=np.arange(1,len(y)+1)/len(y),risk=risk)))
        rec['delta']=rec['auc_M2']-rec['auc_M1']
        rec['delta_aurc']=rec['aurc_M2']-rec['aurc_M1']
        metrics.append(rec)
out.to_csv('path_labels.csv',index_label='row')
r=pd.DataFrame(metrics)
r.to_csv('path_metrics.csv',index=False)
pd.concat(curves).to_csv('path_curves.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(r[['method','group','positive','added','accuracy','auc_M1','auc_M2','delta','aurc_M1','aurc_M2']].round(7).to_string(index=False))

