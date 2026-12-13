"""Fit on validation and evaluate fixed five-control calibrators on test images."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def scores(y,p):
    positives = y.sum()
    negatives = len(y)-positives
    auc = ((rankdata(p)[y==1].sum()-positives*(positives+1)/2)/(positives*negatives)
           if positives and negatives else np.nan)
    errors = 1-y[np.argsort(-p,kind='stable')]
    aurc = (np.cumsum(errors)/np.arange(1,len(y)+1)).mean()
    p = np.clip(p,1e-12,1-1e-12)
    return np.array([auc,aurc,np.mean((y-p)**2),-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))])


def compare(out):
    results,predictions = [],[]
    for model in ('biomedclip','resnet18'):
        rows = pd.read_csv(out/f'{model}_qa.csv')
        for (cohort,selector), g in rows[rows.sigma==5].groupby(['cohort','selector']):
            val = g[g.split=='validation']
            test = g[g.split=='test'].reset_index(drop=True)
            assert set(val.img_name).isdisjoint(test.img_name)
            if len(val.correct.unique())<2 or test.empty:
                continue
            def features(frame):
                c = frame.confidence.clip(1e-6,1-1e-6)
                d = frame.delta_kl
                return np.column_stack([np.log(c/(1-c)),np.sign(d)*np.log1p(1000*d.abs())])
            a,b = features(val),features(test)
            pred = []
            for k in (1,2):
                pipe = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
                pipe.fit(a[:,:k],val.correct)
                pred.append(pipe.predict_proba(b[:,:k])[:,1])
            y = test.correct.to_numpy()
            test = test.assign(model=model,p_base=pred[0],p_extended=pred[1])
            predictions.append(test)
            clusters = list(test.groupby('img_name',sort=True).indices.values())
            rng = np.random.default_rng(2026)
            bootstrap = []
            for _ in range(5000):
                ids = np.concatenate([clusters[j] for j in rng.integers(len(clusters),size=len(clusters))])
                bootstrap.append(scores(y[ids],pred[1][ids])-scores(y[ids],pred[0][ids]))
            lo,hi=np.nanquantile(bootstrap,[.025,.975],axis=0)
            base,ext = (scores(y,p) for p in pred)
            for j,m in enumerate(('AUROC','AURC','Brier','LogLoss')):
                results.append(dict(model=model,cohort=cohort,selector=selector,metric=m,
                                    validation_qa=len(val),test_qa=len(test),test_images=len(clusters),
                                    base=base[j],extended=ext[j],difference=ext[j]-base[j],
                                    ci_low=lo[j],ci_high=hi[j]))
    pd.concat(predictions).to_csv(out/'test_calibrated_predictions.csv',index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(out/'test_incremental_intervals.csv',index=False)
    print(summary[summary.metric=='AUROC'].to_string(index=False))


if __name__=='__main__':
    compare(Path(sys.argv[1]))
