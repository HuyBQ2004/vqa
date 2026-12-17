from pathlib import Path
import os,gzip,hashlib,re,xml.etree.ElementTree as ET
import pandas as pd,numpy as np
from collections import defaultdict
from sklearn.metrics import roc_auc_score
file=Path(os.environ['TEMP'])/'vqa_round2/desc2026.gz'
assert hashlib.sha256(file.read_bytes()).hexdigest()=='ccd4d0d33bebfd4c836a59e7dd0c635b1d4e20c4f5a6abc55e2eb0ba4c8716dd'
a=pd.read_csv('../audit_test.csv',keep_default_na=False)
o=a[a.format=='open'].copy()
def norm(s):return re.sub('^(a|an|the) ','',' '.join(re.findall('[a-z0-9]+',s.lower())))
terms=set(o.answer.map(norm))|set(o.generated.map(norm))
matches=defaultdict(set)
n=0
for event,node in ET.iterparse(gzip.open(file)):
    if node.tag!='DescriptorRecord':continue
    for con in node.findall('ConceptList/Concept'):
        cid=con.findtext('ConceptUI')
        for t in con.findall('TermList/Term/String'):
            n+=1
            key=norm(t.text)
            if key in terms:matches[key].add(cid)
    node.clear()
def code(s):
    x=matches[norm(s)]
    return next(iter(x)) if len(x)==1 else ''
o['ref_id']=o.answer.map(code)
o['ans_id']=o.generated.map(code)
both=(o.ref_id!='')&(o.ans_id!='')
o['lexical']=(o.correct.astype(bool)|(both&(o.ref_id==o.ans_id))).astype(int)
print(n,len(terms),sum(len(x)==1 for x in matches.values()),(o.ref_id!='').sum(),(o.ans_id!='').sum(),both.sum(),o.lexical.sum())
print(o.query('correct!=lexical')[['answer','generated','ref_id']].value_counts().head())
o[['img_name','question','answer','generated','ref_id','ans_id','correct','lexical']].to_csv('mesh_pairs.csv',index=False)
for label in ['correct','lexical']:
    print(label,[roc_auc_score(o[label],o[k]) for k in ['M1','M2_mean']])
