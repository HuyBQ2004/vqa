"""Paired, image-clustered nested comparisons; run with the original project as cwd."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

OUT = Path(__file__).resolve().parent


def auc_statistic(y, score):
    order = np.argsort(score)
    labels = y[order]
    starts = np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
    def evaluate(weights):
        weight = weights[order]
        pos = np.add.reduceat(weight*labels, starts)
        neg = np.add.reduceat(weight*(1-labels), starts)
        if not pos.sum() or not neg.sum():
            return np.nan
        return np.dot(pos,neg.cumsum()-.5*neg)/(pos.sum()*neg.sum())
    return evaluate


def compare(rows, operators, prefix, extra=()):
    cal = rows.split=='validation'
    test = rows.split=='test'
    assert set(rows.loc[cal,'img_name']).isdisjoint(rows.loc[test,'img_name'])
    base = ['confidence','neg_entropy','prob_margin','scaled_confidence',*extra]
    models = {'M0':['confidence'],'M1':base}
    for op in operators:
        rows['s_'+op] = np.sign(rows[op])*np.log1p(1000*rows[op].abs())
        models['M2_'+op] = base+['s_'+op]
    ids = rows.loc[test,'img_name'].astype('category').cat.codes.to_numpy()
    n = int(ids.max())+1
    y = rows.loc[test,'correct'].to_numpy(dtype=int)
    stats,metrics = [],[]
    for name, features in models.items():
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
        model.fit(rows.loc[cal,features],rows.loc[cal,'correct'])
        p = model.predict_proba(rows.loc[test,features])[:,1]
        rows.loc[test,name] = p
        auc = roc_auc_score(y,p)
        stat = auc_statistic(y,p)
        assert np.isclose(stat(np.ones(len(y))),auc)
        stats.append(stat)
        metrics.append(dict(model=name,qa=len(y),images=n,correct=int(y.sum()),AUROC=auc,Brier=brier_score_loss(y,p)))
    rng = np.random.default_rng(2026)
    deltas = []
    for _ in range(5000):
        weights = np.bincount(rng.integers(n,size=n),minlength=n)[ids]
        values = np.array([s(weights) for s in stats])
        deltas.append(values-values[1])
    for i,rec in enumerate(metrics):
        rec['difference_vs_M1'] = rec['AUROC']-metrics[1]['AUROC']
        rec['lower'],rec['upper'] = np.nanpercentile(np.array(deltas)[:,i],[2.5,97.5])
    print(pd.DataFrame(metrics).to_string(index=False))
    rows.to_csv(OUT/(prefix+'_predictions.csv'),index=False)
    pd.DataFrame(metrics).to_csv(OUT/(prefix+'_results.csv'),index=False)


if __name__=='__main__':
    compare(pd.read_csv(OUT.parent/'extended_results/uncertainty_qa.csv'),['kl'],'slake')
