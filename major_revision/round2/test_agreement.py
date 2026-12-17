from agreement import *
import tempfile
with tempfile.TemporaryDirectory() as name:
    p=Path(name)
    for letter in 'AB':
        ratings={f'P{i+1:03d}':dict(judgment=levels[i%4]) for i in range(153)}
        if letter=='B':ratings['P004']['judgment']='equivalent'
        (p/f'ratings_{letter}.json').write_text(json.dumps(dict(reviewer=letter,ratings=ratings)))
    out=evaluate(p)
    assert out['agreement']==152/153
    adj=pd.read_csv(p/'adjudicate.csv')
    assert adj.case_id.tolist()==['P004']
    adj['final']='indeterminate'
    adj.to_csv(p/'adjudicate.csv',index=False)
    assert evaluate(p)['indeterminate']==38
print('Synthetic plumbing test passed. No real ratings supplied.')
