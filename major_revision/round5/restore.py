"""Rebuild local question and reference files using the original, hash-checked VQA-RAD distribution."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'round4'))
from cohort import *
fetch()
d=data()
m=pd.read_csv('manifest.csv')
assert len(m)==149 and m.row.is_unique
q=d.loc[m.row].reset_index(drop=True)
for col in ['image_id','source','split']:
    assert (q[col]==m[col]).all()
for col in ['row','order','tile']:q[col]=m[col]
q[['image_id','row','order','split','question','tile']].to_csv('rad_inputs.csv',index=False)
q[['row','answer']].to_csv('rad_labels.csv',index=False)
print(q.groupby('split').size())
