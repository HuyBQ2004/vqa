"""Replay the public Round 3 study in a dedicated clean checkout on the published software stack."""
from pathlib import Path
import subprocess as sp,sys,json,hashlib
import numpy as np,pandas as pd
root=Path(sys.argv[1]).resolve()
d=root/'major_revision'/'round3'
def git(*args):return sp.check_output(['git',*args],cwd=root,text=True).strip()
sha='bfb40989e49161d6296d778cdf4de2fee24b48bf'
assert git('rev-parse','HEAD')==sha and not git('status','--porcelain')
def run(*args):return sp.check_output([sys.executable,'-W','ignore',*args],cwd=d,text=True).strip()
report={'commit':sha,'before':run('verify.py'),'primary':run('../verify_primary.py')}
for script in ['score.py','robustness.py','bounds.py','terminology.py']:
    run(script)
report['after']=run('verify.py')
assert report['before']==report['after']
def pair_auc(y,x):
    t=x[y==1,None]-x[y==0]
    return float(((t>0)+.5*(t==0)).mean())
def row_check(r):
    df=pd.read_csv(d/('pilot_'+r.model+'_'+r.scoring+'.csv'),keep_default_na=False).query("split=='test'")
    if r.group!='all':df=df[df.format==r.group]
    assert r.n==len(df) and r.hits==df.correct.sum()
    for k in ['M1','M2']:
        if df.correct.nunique()<2 or (df[k]=='').any():assert pd.isna(getattr(r,'auc_'+k))
        else:assert np.isclose(pair_auc(df.correct.to_numpy(),df[k].to_numpy(float)),getattr(r,'auc_'+k))
q=pd.read_csv(d/'pilot_vlm_metrics.csv')
for r in q[q.model!='GRU archived'].itertuples():row_check(r)
report['checked_vlm_rows']=int(sum(q.model!='GRU archived'))
report['tracked_differences']=git('status','--porcelain')
assert not report['tracked_differences']
Path('audit3.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(report)
