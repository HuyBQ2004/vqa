"""Run in Kaggle after the original experiments; NEVER uses test data.

Input:
 /kaggle/working/medvqa/evidence_guided_poe/train_evidence_incremental_oof_v1.csv
Output:
 train_reliability_selective_v3.csv, train_reliability_risk_coverage_v3.png

The input contains only image-group-fold-held-out *meta-model* probabilities;
CE visual encoder was trained on these images. These results are exploratory.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
import matplotlib.pyplot as plt

ROOT = Path('/kaggle/working/medvqa/evidence_guided_poe')
INPUT = ROOT/'train_evidence_incremental_oof_v1.csv'
df = pd.read_csv(INPUT)
REQUIRED = {'img_name','correct','p_correct_base','p_correct_evidence'}
assert REQUIRED.issubset(df.columns), f'Missing columns: {REQUIRED-set(df.columns)}'
assert len(df)==265 and df.img_name.nunique()==222
assert df[['p_correct_base','p_correct_evidence']].notna().all().all()
y=df.correct.to_numpy(dtype=int)
p0=df.p_correct_base.to_numpy(dtype=float)
p1=df.p_correct_evidence.to_numpy(dtype=float)
assert np.isin(y,[0,1]).all()
assert (p0>=0).all() and (p0<=1).all() and (p1>=0).all() and (p1<=1).all()

def aurc(yy, score):
    # Mean error across all acceptance coverages k / N (k=1..N).
    order=np.argsort(-score,kind='stable')
    errors=1-yy[order]
    risks=np.cumsum(errors)/np.arange(1,len(yy)+1)
    return risks.mean(), risks

def measure(yy,b,e):
    a0,_=aurc(yy,b); a1,_=aurc(yy,e)
    return {
      'AUC_base':roc_auc_score(yy,b), 'AUC_evidence':roc_auc_score(yy,e),
      'delta_AUC':roc_auc_score(yy,e)-roc_auc_score(yy,b),
      'LogLoss_base':log_loss(yy,b,labels=[0,1]),
      'LogLoss_evidence':log_loss(yy,e,labels=[0,1]),
      'delta_LogLoss':log_loss(yy,e,labels=[0,1])-log_loss(yy,b,labels=[0,1]),
      'Brier_base':np.mean((b-yy)**2),'Brier_evidence':np.mean((e-yy)**2),
      'delta_Brier':np.mean((e-yy)**2)-np.mean((b-yy)**2),
      'AURC_base':a0,'AURC_evidence':a1,'delta_AURC':a1-a0
    }

point=measure(y,p0,p1)
print('=== TRAIN-ONLY EXPLORATORY SELECTIVE PREDICTION ===')
for k,v in point.items(): print(f'{k:19s}: {v:+.7f}')

# Resample whole images with all associated QA (paired cluster bootstrap).
rng=np.random.default_rng(2026)
index_groups=[g.index.to_numpy() for _,g in df.groupby('img_name',sort=True)]
boot=[]
for _ in range(5000):
    choice=rng.integers(len(index_groups),size=len(index_groups))
    indices=np.concatenate([index_groups[j] for j in choice])
    if len(np.unique(y[indices]))<2: continue
    v=measure(y[indices],p0[indices],p1[indices])
    boot.append([v['delta_AUC'],v['delta_LogLoss'],v['delta_Brier'],v['delta_AURC']])
boot=np.asarray(boot)
print('\n=== PAIRED IMAGE-CLUSTER 95% BOOTSTRAP ===')
for i,key in enumerate(['delta_AUC','delta_LogLoss','delta_Brier','delta_AURC']):
    lo,hi=np.quantile(boot[:,i],[.025,.975])
    print(f'{key:19s}: [{lo:+.7f}, {hi:+.7f}]')

_,r0=aurc(y,p0); _,r1=aurc(y,p1)
x=np.arange(1,len(df)+1)/len(df)
fig,ax=plt.subplots(figsize=(7,4.5))
ax.plot(x,r0,label='Confidence baseline (OOF meta-model)')
ax.plot(x,r1,label='Confidence + ΔKL (OOF meta-model)')
ax.set(xlabel='Accepted coverage',ylabel='Error among accepted QA',title='Training-subset diagnostic risk–coverage')
ax.legend(fontsize=8); ax.grid(alpha=.25)
fig.tight_layout()
outplot=ROOT/'train_reliability_risk_coverage_v3.png'
fig.savefig(outplot,dpi=170);plt.close(fig)

rows=[{'metric':k,'point_estimate':point[k], 'ci_lower':lo,'ci_upper':hi}
      for i,k in enumerate(['delta_AUC','delta_LogLoss','delta_Brier','delta_AURC'])
      for lo,hi in [np.quantile(boot[:,i],[.025,.975])]]
pd.DataFrame(rows).to_csv(ROOT/'train_reliability_selective_v3.csv',index=False)
print('\nSaved:',outplot,ROOT/'train_reliability_selective_v3.csv')
print('IMPORTANT: These are not independent CE-model held-out results.')
