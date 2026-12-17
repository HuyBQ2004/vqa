from pathlib import Path
import pandas as pd
a=pd.concat([pd.read_csv('pilot_'+name+'_exact.csv',keep_default_na=False).assign(model=name) for name in ['medgemma','llava']])
o=a.query("split=='test' and format=='open'")[['model','row','img_name','question','reference','answer','correct']].rename(columns={'reference':'answer','answer':'generated'}).copy()
s=Path('../round2/mesh.py').read_text(encoding='utf-8-sig')
exec(s[:s.index("a=pd.read_csv")]+s[s.index('def norm'):s.index('print(n,len')])
o['both']=both
o.to_csv('pilot_mesh_pairs.csv',index=False)
print(o.groupby('model')[['correct','both','lexical']].sum())
