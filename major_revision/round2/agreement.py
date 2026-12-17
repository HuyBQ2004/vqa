from pathlib import Path
import pandas as pd,numpy as np,json,sys
from sklearn.metrics import roc_auc_score,cohen_kappa_score
levels=['equivalent','partial','incorrect','indeterminate']
def evaluate(folder):
    d=pd.read_csv(Path(__file__).with_name('review_key.csv'),index_col='case_id',keep_default_na=False)
    for reviewer in 'AB':
        val=json.loads((folder/f'ratings_{reviewer}.json').read_text(encoding='utf-8-sig'))
        if val['reviewer']!=reviewer or set(val['ratings'])!=set(d.index):raise ValueError('Missing, extra or mismatched reviewer records')
        d[reviewer]=[val['ratings'][k]['judgment'] for k in d.index]
        if not d[reviewer].isin(levels).all():raise ValueError('Incomplete judgments')
    out={'n':len(d),'agreement':float((d.A==d.B).mean()),'unweighted_kappa':float(cohen_kappa_score(d.A,d.B,labels=levels)) if len(set(d.A)|set(d.B))>1 else None}
    pd.crosstab(d.A,d.B).to_csv(folder/'agreement_table.csv')
    conflict=d.A!=d.B
    d['final']=d.A
    p=folder/'adjudicate.csv'
    if conflict.any():
        if not p.exists():
            d.loc[conflict,['img_name','question','answer','generated']].assign(final='',reason='').to_csv(p)
            print('Third review required',int(conflict.sum()),'rows in',p)
            return out
        decisions=pd.read_csv(p,index_col='case_id',keep_default_na=False)
        if not decisions.index.is_unique or set(decisions.index)!=set(d.index[conflict]) or not decisions.final.isin(levels).all():raise ValueError('Check adjudications')
        d.loc[conflict,'final']=decisions.final
    out['indeterminate']=int((d.final=='indeterminate').sum())
    t=d[d.final!='indeterminate'].copy()
    t['semantic']=(t.final=='equivalent').astype(int)
    for endpoint in ['correct','semantic']:
        out[endpoint]={'accuracy':float(np.average(t[endpoint],weights=t.weight)) if len(t) else None}
        for k in ['M1','M2_mean']:
            out[endpoint][k]=float(roc_auc_score(t[endpoint],t[k],sample_weight=t.weight)) if t[endpoint].nunique()==2 else None
        if t[endpoint].nunique()==2:out[endpoint]['gain']=out[endpoint]['M2_mean']-out[endpoint]['M1']
    return out
if __name__=='__main__':
    folder=Path(sys.argv[1])
    out=evaluate(folder)
    (folder/'expert_metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out)
