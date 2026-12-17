import sys,os,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'round4'))
src=(D.parent/'round4/morqa.py').read_text(encoding='utf-8-sig')
exec(src.split('x=pd.DataFrame(index=g.index)')[0])
def h(s):return hashlib.sha256(s.encode()).hexdigest()
dev=set(sorted(refs.index,key=lambda x:h('MORQA5|'+x))[:62])
def rating(key):
 b=m[m.metric==key].pivot(index=keys,columns='author_metric',values='value').loc[g.index]
 assert b.shape==(279,2) and not b.isna().any().any()
 return (b==1).all(axis=1)
cohort=pd.DataFrame(dict(overall=rating('overall'),factual=rating('factual-accuracy'))).reset_index()
cohort['split']=np.where(cohort.encounter_id.isin(dev),'development','heldout')
cohort['encounter']=cohort.encounter_id.map(h)
cohort['system']=cohort.author_id.map(lambda x:x.split('_')[0])
path=pd.read_csv(D.parent/'audit_test.csv',keep_default_na=False)
pairs={}
links=[]
def add(dataset,j,pred,ref):
 k=h(json.dumps([pred,ref],ensure_ascii=False))
 pairs[k]=(pred,ref)
 links.append((dataset,j,k))
for i,(idx,row) in enumerate(g.iterrows()):
 for ref in refs[idx[0]]:add('morqa',i,row.system_input,ref)
for i,row in path[path.format=='open'].iterrows():add('path',i,row.generated,row.answer)
links=pd.DataFrame(links,columns=['dataset','row','key'])
if __name__=='__main__':
 print(len(pairs),cohort.groupby('split').overall.agg(['size','mean']))
 cohort[['encounter','system','split']].to_csv('encounters.csv',index=False)

