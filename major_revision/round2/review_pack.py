from pathlib import Path
import pandas as pd,os,io,hashlib,json,base64
from PIL import Image
D=Path(__file__).resolve().parent
data=Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))
o=pd.read_csv('../audit_test.csv',keep_default_na=False).query("format=='open'")
sample=pd.read_csv('../expert_form.csv',keep_default_na=False)
sample=sample.merge(o[['img_name','question','answer','generated','correct','group','M1','M2_mean']],on=['img_name','question','answer','generated'],how='left',validate='1:1')
assert len(sample)==153 and sample.M1.notna().all()
counts=o.groupby(['group','correct']).size()
sample['weight']=[counts[k]/v for k,v in zip(zip(sample.group,sample.correct),sample.groupby(['group','correct']).correct.transform('size'))]
assert abs(sample.weight.sum()-len(o))<1e-6
sample['case_id']=['P%03d'%i for i in range(1,len(sample)+1)]
sample.to_csv('review_key.csv',index=False)
images={}
needed=set(sample.img_name)
for path in sorted(data.glob('test-*.parquet')):
    for item in pd.read_parquet(path,columns=['image']).image:
        b=item['bytes']
        enc=hashlib.sha256(b).digest()
        if enc in images:continue
        im=Image.open(io.BytesIO(b)).convert('RGB')
        k=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        if k in needed:
            buf=io.BytesIO()
            im.save(buf,'PNG')
            images[k]='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
            needed.remove(k)
        images[enc]=''
assert not needed
payload={k:v for k,v in images.items() if v}
print(len(payload),'images')
for i,letter in enumerate(['A','B']):
    items=sample.sample(frac=1,random_state=2026+i)[['case_id','question','answer','generated','img_name']].to_dict('records')
    template=Path('viewer.template').read_text(encoding='utf-8-sig')
    Path('Reviewer_'+letter+'.html').write_text(template.replace('REVIEWER_ID',letter).replace('MEDIA_DATA',json.dumps(payload)).replace('CASE_DATA',json.dumps(items).replace('<',r'\u003c')),encoding='utf8')
