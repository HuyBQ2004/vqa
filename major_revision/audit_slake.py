from pathlib import Path
import sys,zipfile,io,json
import pandas as pd,numpy as np,torch
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from extended_audit import AnswerHead,make_views,five_controls
torch.set_num_threads(3)
z=zipfile.ZipFile(D.parent/'medvqa_audit_inputs.zip')
load=lambda n: torch.load(io.BytesIO(z.read('medvqa/'+n+'.pt')),map_location='cpu',weights_only=True)
f=load('biomedclip_embeddings')
head=AnswerHead(len(f['answer2id']))
head.load_state_dict(load('consistency_training/ce_only_best')['model_state_dict'])
head.eval().requires_grad_(False)
r=pd.read_csv(z.open('medvqa/test_evaluation/slake_test_predictions.csv'))
x,q=f['test']['image'],f['test']['text']
ids,names=pd.factorize(r.img_name)
rep=np.array([np.where(ids==i)[0][0] for i in range(len(names))])
assert torch.allclose(x,x[rep[ids]],atol=1e-4)
p=head(x,q).argmax(1).numpy()
assert np.array_equal(p,r.pred_ce_only)
rng=np.random.default_rng(2026)
n=len(names)
pred=[]
maps=[]
for _ in range(500):
    perm=rng.permutation(n)
    while (perm==np.arange(n)).any():perm=rng.permutation(n)
    pred.append(head(x[rep[perm[ids]]],q).argmax(1).numpy())
    maps.append(perm)
pred=np.array(pred)
y=r.true_id.to_numpy()
acc=(pred==y).mean(1)
r['swap_correct']=(pred==y).mean(0)
r['swap_change']=(pred!=p).mean(0)
r.to_csv(D/'shuffled.csv',index=False)
np.savez_compressed(D/'swaps.npz',pred=pred,maps=maps,ids=ids)
def ci(g,value):
    a=g.assign(value=value).groupby('img_name').value.agg(['sum','size']).to_numpy()
    w=np.random.default_rng(2026).integers(len(a),size=(5000,len(a)))
    v=a[w].sum(1)
    return np.mean(value),np.percentile(v[:,0]/v[:,1],[2.5,97.5])
print(n,len(r),r.correct_ce_only.mean(),acc.mean(),r.swap_change.mean(),ci(r,r.correct_ce_only-r.swap_correct),np.max(acc))
z=zipfile.ZipFile(sys.argv[1])
a=pd.read_csv(D.parent/'extended_results/biomedclip_qa.csv').query("split=='test' and cohort=='identification'").copy()
organs=set('liver|small bowel|spinal cord|colon|spleen|left kidney|right kidney|left lung|right lung|rectum|esophagus|heart|bladder|duodenum|brain stem|stomach|trachea'.split('|'))
rows=[]
for row in a.itertuples():
    path='Slake1.0/imgs/'+row.img_name
    im=Image.open(io.BytesIO(z.read(path))).convert('RGB')
    boxes=json.loads(z.read(path.rsplit('/',1)[0]+'/detection.json'))
    def mask(labels):
        g=Image.new('L',im.size)
        for record in boxes:
            for label,(x,y,w,h) in record.items():
                if label.strip().lower() in labels: ImageDraw.Draw(g).rectangle((x,y,x+w,y+h),fill=255)
        return np.asarray(make_views(g,True,224))>0
    target=mask({s.strip() for s in row.reference.split(',')})
    masks=[target]+five_controls(target,2026+row.sample_idx)
    assert len(masks)==6
    gray=np.asarray(make_views(im,False,224).convert('L'),float)/255
    grad=np.hypot(*np.gradient(gray))
    organ={k:mask({k}) for k in organs if any(k==l.lower() for r0 in boxes for l in r0)}
    def features(m):
        y,x=np.where(m)
        label=max(sorted(organ),key=lambda k:organ[k][m].mean(),default=None)
        if label and organ[label][m].mean()<.5:label=None
        return label,np.array([np.hypot(x.mean()-111.5,y.mean()-111.5)/224,gray[m].mean(),gray[m].std(),grad[m].mean()])
    label,v=features(target)
    for i,(m,kl) in enumerate(zip(masks[1:],json.loads(row.controls))):
        assert m.sum()==target.sum()
        l,u=features(m)
        diff=abs(u-v)
        rows.append([row.sample_idx,row.img_name,i,label,l,m.sum(),*diff,np.linalg.norm(diff),bool(label and l==label),row.target_kl-kl])
b=pd.DataFrame(rows,columns='id img_name control target_organ control_organ pixels radius brightness contrast gradient distance same delta'.split())
b.to_csv(D/'controls.csv',index=False)
for g in [b,b.sort_values('distance').drop_duplicates('id'),b[b.same].sort_values('distance').drop_duplicates('id')]:
    print(len(g),g.img_name.nunique(),g.distance.mean(),g.delta.mean())
print('positive',ci(a,a.delta_kl),'negative',ci(a,a.controls.apply(lambda s:json.loads(s)[0]-np.mean(json.loads(s)[1:]))))
