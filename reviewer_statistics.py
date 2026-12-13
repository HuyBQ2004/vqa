"""Grouped descriptive analyses and paired image-cluster intervals for the reliability audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
import matplotlib.pyplot as plt
from extended_audit import make_views


def cluster_draws(g):
    img,idx=np.unique(g.img_name,return_inverse=True)
    rng=np.random.default_rng(2026)
    weights=rng.multinomial(len(img),np.full(len(img),1/len(img)),size=5000)
    return weights[:,idx]


def avg(w,x):
    return (w@np.asarray(x,float))/w.sum(axis=1).clip(1)


def auc(w,y,p):
    # Pairwise concordance, with half weight for tied scores.
    a=np.asarray(p)[y==1,None]
    b=np.asarray(p)[y==0][None,:]
    n=w[:,y==1].sum(1)*w[:,y==0].sum(1)
    return np.divide(((w[:,y==1]@((a>b)+.5*(a==b)))*w[:,y==0]).sum(1),n,
                     out=np.full(len(w),np.nan),where=n>0)


def run(root,images,out):
    base=root/'evidence_localization/bbox_grounding'
    g=pd.read_csv(base/'val_bbox_strict_v1.csv').merge(pd.read_csv(base/'val_coverage_weighted_grounding.csv'),
        on=['sample_idx','img_name','answer'],validate='1:1')
    held=pd.read_csv(root/'evidence_localization/heldout_reliability_v1/heldout_reliability_results.csv')
    g=g.merge(held.drop(columns='question_type'),on=['sample_idx','img_name'],validate='1:1').query('true_id>=0').reset_index(drop=True)
    for i,row in g.iterrows():
        with Image.open(images/row.img_name) as im:
            m=Image.new('L',im.size)
        pen=ImageDraw.Draw(m)
        for b in json.loads(row.bounding_boxes):
            pen.rectangle((b['x'],b['y'],b['x']+b['width'],b['y']+b['height']),fill=255)
        grid=np.asarray(make_views(m,True,224)).reshape(7,32,7,32).mean((1,3))/255.
        g.loc[i,'center1']=grid[3,3]
        g.loc[i,'center5']=grid[3,3]+grid[2,3]+grid[4,3]+grid[3,2]+grid[3,4]
    w=cluster_draws(g)
    y=g.correct.to_numpy()
    res=[]
    def record(name,x,draws):
        lo,hi=np.nanquantile(draws,[.025,.975])
        res.append(dict(contrast=name,estimate=x,low=lo,high=hi))
    for k in [1,5]:
        col='coverage_top'+str(k)
        x=g[col].to_numpy()
        diff=avg(w[:,y==1],x[y==1])-avg(w[:,y==0],x[y==0])
        record(col+'_correct_minus_wrong',x[y==1].mean()-x[y==0].mean(),diff)
        for prior in ['center'+str(k),'random_coverage'+str(k)]:
            dx=x-g[prior].to_numpy()
            record(col+'_minus_'+prior,dx.mean(),avg(w,dx))
    g.to_csv(out/'grounding_by_correctness.csv',index=False)
    tr=pd.read_csv(root/'evidence_guided_poe/train_evidence_reliability_audit_v1.csv')
    threshold=tr.original_confidence.median()
    g['confidence_group']=np.where(g.ce_confidence>=threshold,'high','low')
    g.groupby(['confidence_group','correct']).agg(qa=('img_name','size'),images=('img_name','nunique'),
        confidence=('ce_confidence','mean'),delta_kl=('delta_kl','mean')).assign(threshold=threshold).to_csv(out/'sensitivity_strata.csv')
    g.groupby(['question_type','correct']).agg(qa=('img_name','size'),coverage1=('coverage_top1','mean'),
        coverage5=('coverage_top5','mean'),delta_kl=('delta_kl','mean')).to_csv(out/'question_type_summary.csv')
    record('validation_target_minus_control_KL',g.delta_kl.mean(),avg(w,g.delta_kl))
    p=g.ce_confidence.to_numpy()
    record('validation_confidence_AUROC',roc_auc_score(y,p),auc(w,y,p))
    p=g.delta_kl.to_numpy()
    record('validation_sensitivity_AUROC',roc_auc_score(y,p),auc(w,y,p))
    test=pd.read_csv(out/'uncertainty_qa.csv').query("split=='test'")
    tw=cluster_draws(test)
    yy=test.correct.to_numpy()
    for a,b in [('base',s) for s in ['kl_added','js_added','drop_added','margin_drop_added']]+[('spatial','spatial_kl'),('spatial_energy','spatial_energy_kl')]:
        p,q=test['p_'+a],test['p_'+b]
        record(b+'_minus_'+a,roc_auc_score(yy,q)-roc_auc_score(yy,p),auc(tw,yy,q)-auc(tw,yy,p))
    table=pd.DataFrame(res).set_index('contrast')
    table.to_csv(out/'reviewer_intervals.csv')
    fig,axs=plt.subplots(1,3,figsize=(10,2.8),layout='constrained')
    groups=[(['coverage_top1_minus_random_coverage1','coverage_top1_minus_center1'],['Uniform','Center'],'Coverage@1 advantage'),
            (['validation_target_minus_control_KL'],['Target − control'],'Mean KL difference'),
            (['validation_confidence_AUROC','validation_sensitivity_AUROC'],['Confidence','Sensitivity'],'Correctness AUROC')]
    for ax,(keys,labels,title) in zip(axs,groups):
        rows=table.loc[keys]
        ax.errorbar(np.arange(len(keys)),rows.estimate,yerr=[rows.estimate-rows.low,rows.high-rows.estimate],
                    fmt='o',capsize=4,color='#25587c')
        ax.axhline(.5 if 'AUROC' in title else 0,color='gray',linestyle=':',lw=1)
        ax.set_xticks(np.arange(len(keys)),labels)
        ax.set_xlim(-.5,len(keys)-.5)
        ax.set_title(title,fontsize=10)
    fig.savefig(out/'validation_audit_intervals.pdf')
    plt.close(fig)
    print(table.to_string())
