"""Re-evaluate predictions against original published labels without running the VLMs."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,re,json
from sklearn.metrics import roc_auc_score
p=Path('rad12')
for line in Path('SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
    assert hashlib.sha256(Path(line[66:]).read_bytes()).hexdigest()==line[:64],line
m=pd.read_csv(p/'metrics.csv')
a=pd.read_csv('inputs.csv',keep_default_na=False).merge(pd.read_csv('references.csv',keep_default_na=False),on='row',validate='1:1').query('order<12')
def norm(s):return ' '.join(re.findall('[a-z0-9]+',s.lower()))
a['gold']=a.pop('answer').map(norm)
assert a.image_id.nunique()==12 and len(a)==88
for name in ['medgemma','llava']:
    t=pd.read_csv(p/(name+'_scores.csv'),keep_default_na=False)
    t=t.merge(a[['row','gold','image_id','order']],on=['row','image_id','order'],validate='1:1')
    assert len(t)==88
    donor={}
    for i in range(12):
        for v in json.loads((p/name/(str(i)+'.json')).read_text()):
            r=t[t.row==v['row']].iloc[0]
            if 'ids' in v:
                assert r.order==i and r.answer==v['answer'] and r['first']==v['first'] and np.isclose(r.maxprob,v['maxprob'])
            else:
                assert r.order==(i+1)%12
                donor[v['row']]=v['first']
    assert np.array_equal(t.flip,t['first']!=t.row.map(donor))
    assert np.array_equal(t.exact,t.answer.map(norm)==t.gold)
    assert np.array_equal(t.group=='binary',t.gold.isin(['yes','no']))
    for r in m[m.model==name].itertuples():
        g=t if r.group=='all' else t[t.group==r.group]
        assert len(g)==r.n and g.exact.sum()==r.hits and g.flip.sum()==r.flip
        lead=g.answer.map(norm).map(lambda s:s.split()[0] if s.split()[:1] in (['yes'],['no']) else s)
        assert (lead==g.gold).sum()==r.leading_hits
        assert np.isclose(g.groupby('image_id').exact.mean().mean(),r.macro)
        for k in ['kl','maxprob']:
            if g.exact.nunique()==2:assert np.isclose(roc_auc_score(g.exact,g[k]),getattr(r,'auc_'+k))
            else:assert pd.isna(getattr(r,'auc_'+k))
print('Checksums, references, 176 original generations, cyclic donor tokens and ranking metrics verified.')
