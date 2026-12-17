from agreement import *
import tempfile,agreement
with tempfile.TemporaryDirectory() as name:
    p=Path(name)
    # Use only synthetic fixtures. The public archive excludes the private key.
    agreement.__file__=str(p/'agreement.py')
    pd.DataFrame([dict(case_id='P%03d'%(i+1),img_name='mock',question='q',answer='a',
        generated='g',weight=1,correct=i%2,M1=i/153,M2_mean=i/154) for i in range(153)]).to_csv(p/'review_key.csv',index=False)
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
