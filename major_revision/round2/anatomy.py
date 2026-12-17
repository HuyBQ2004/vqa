from images import *
import sys,torch
from scipy.ndimage import distance_transform_edt
sys.path.insert(0,str(ROOT))
from extended_audit import AnswerHead,get_encoder,image_tensor,make_views,TF
torch.set_num_threads(2)
torch.set_grad_enabled(False)
g=pd.concat([pd.DataFrame(json.loads(z.read('Slake1.0/'+k+'.json'))) for k in ['train','validate','test']])
assert g.groupby('img_name').modality.nunique().max()==1
s=pd.read_csv(ROOT/'major_revision/shuffled.csv')
s['modality']=s.img_name.map(g.groupby('img_name').modality.first())
assert not s.modality.isna().any()
arc=zipfile.ZipFile(ROOT/'medvqa_audit_inputs.zip')
def get(k):return torch.load(io.BytesIO(arc.read('medvqa/'+k+'.pt')),map_location='cpu',weights_only=True)
f=get('biomedclip_embeddings')
h=AnswerHead(len(f['answer2id']))
h.load_state_dict(get('consistency_training/ce_only_best')['model_state_dict'])
h.eval()
x,q=f['test']['image'],f['test']['text']
ids,names=pd.factorize(s.img_name)
rep=np.array([np.where(ids==j)[0][0] for j in range(len(names))])
assert np.array_equal(h(x,q).argmax(1).numpy(),s.pred_ce_only)
rng=np.random.default_rng(20261217)
mods=s.modality.to_numpy()[rep]
maps=[]
for _ in range(500):
    perm=np.arange(len(names))
    for mod in sorted(set(mods)):
        group=np.where(mods==mod)[0]
        assert len(group)>1
        while True:
            v=rng.permutation(group)
            if (group!=v).all():break
        perm[group]=v
    maps.append(perm)
pred=np.array([h(x[rep[p[ids]]],q).argmax(1).numpy() for p in maps])
np.savez_compressed('within_modality.npz',maps=maps,pred=pred,ids=ids)
s['within']=(pred==s.true_id.to_numpy()).mean(0)
s['loss']=s.correct_ce_only-s.within
s['flip']=(pred!=s.pred_ce_only.to_numpy()).mean(0)
s.to_csv('modality.csv',index=False)
def ci(df,col):
    a=df.groupby('img_name')[col].agg(['sum','size']).to_numpy()
    w=np.random.default_rng(2026).integers(len(a),size=(5000,len(a)))
    v=a[w].sum(1)
    return np.percentile(v[:,0]/v[:,1],[2.5,97.5])
for label,b in [('all',s),*s.groupby('modality')]:
    print(label,len(b),b.img_name.nunique(),b[['correct_ce_only','within','loss','flip']].mean().to_dict(),ci(b,'loss'),flush=True)
enc,side,mean,std=get_encoder('resnet18',Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))/'resnet.pth','cpu')
h.load_state_dict(torch.load(ROOT/'extended_results/resnet18_answer_head.pt',map_location='cpu',weights_only=True))
arch=pd.read_csv(ROOT/'extended_results/resnet18_qa.csv').query("split=='test' and selector=='annotation' and sigma==5 and cohort=='identification'").set_index('sample_idx')
def windows(arr,w):
    c=np.pad(arr.astype(float),((1,0),(1,0))).cumsum(0).cumsum(1)
    return (c[w:,w:]-c[:-w,w:]-c[w:,:-w]+c[:-w,:-w])/(w*w)
def patch(y,x,w):
    b=np.zeros((side,side),bool)
    b[y:y+w,x:x+w]=1
    return b
ledger=[];results=[]
pathology={95,140,150,175,185,245}
for r in a.itertuples():
    name=r.img_name
    mask=seg(name)
    log=dict(idx=r.sample_idx,img_name=name,reference=r.reference,status='noncategorical')
    ledger.append(log)
    if mask is None:continue
    im=load(name)
    assert im.size==mask.shape[::-1]
    labels={i for i,l in codes.items() if l in r.reference.split(', ')}
    if len(labels)!=len(r.reference.split(', ')) or not labels<=set(np.unique(mask)):
        log['status']='missing_label';continue
    m=np.asarray(make_views(Image.fromarray(mask),True,side))
    d=np.asarray(make_views(im,False,side).convert('L'),float)/255
    lesion=bool(labels & pathology)
    log['kind']='lesion' if lesion else 'organ'
    log['status']='no_organ_label' if lesion and labels!={175} else 'no_pair'
    # Lesions must have an independently marked host organ. Only liver has both.
    organ=70 if labels=={175} else min(labels)
    region=m==organ
    target=np.isin(m,list(labels))
    if not target.any():continue
    tx=np.unravel_index(distance_transform_edt(target).argmax(),target.shape)
    for w in [8,6,4,3,2]:
        y,x0=np.where(windows(target,w)==1)
        if not len(y):continue
        j=np.argmin((y+(w-1)/2-tx[0])**2+(x0+(w-1)/2-tx[1])**2)
        y,x0=int(y[j]),int(x0[j])
        if not lesion:organ=int(m[y,x0]);region=m==organ
        if not (m[y:y+w,x0:x0+w]==m[y,x0]).all():continue
        T=patch(y,x0,w)
        rad=np.indices((side-w+1,side-w+1))+(w-side)/2
        level=windows(d,w)
        stats=np.stack([np.hypot(*rad)/side,level,np.sqrt(np.maximum(windows(d*d,w)-level**2,0)),windows(np.hypot(*np.gradient(d)),w)],axis=-1)
        dist=np.linalg.norm(stats-stats[y,x0],axis=-1)
        free=(windows(T,w)==0)&(windows(np.isin(m,list(pathology)),w)==0)
        candidates=free&(windows(region,w)==1)
        outside=free&(windows(region,w)==0)
        # Outside the labeled host is only a spatial comparator, not known normal tissue.
        if lesion and labels!={175}:candidates[:]=False
        if not outside.any():continue
        if not candidates.any() and w>2 and (not lesion or labels=={175}):continue
        def pick(ok):return np.unravel_index(np.where(ok,dist,np.inf).argmin(),dist.shape)
        oy,ox=pick(outside)
        masks=[T,patch(oy,ox,w)]
        log.update(width=w,y=y,x=x0,out_y=oy,out_x=ox,candidates=int(candidates.sum()),outside_dist=dist[oy,ox])
        if candidates.any():
            cy,cx=pick(candidates)
            masks.append(patch(cy,cx,w))
            log.update(status='matched',organ=codes[organ],cy=cy,cx=cx,matched_dist=dist[cy,cx],avg_dist=dist[candidates].mean())
        image=image_tensor(im,side,mean,std)
        views=torch.where(torch.tensor(np.stack(masks))[:,None],TF.gaussian_blur(image,17,5.),image)
        emb=enc(torch.cat([image[None],views]))
        pairs=[('focus',r.sample_idx)]
        sub=s[(s.img_name==name)&s.question.str.contains('modality',case=False)]
        if len(sub):pairs.append(('modality',sub.index[0]))
        for typ,idx in pairs:
            lp=h(emb,q[idx:idx+1].expand(len(emb),-1)).double().log_softmax(-1)
            if typ=='focus':
                assert lp[0].argmax().item()==arch.loc[idx,'pred_id']
                assert abs(lp[0].exp().max().item()-arch.loc[idx,'confidence'])<.002
            kl=(lp[0].exp()*(lp[0]-lp[1:])).sum(1).numpy()
            results.append(dict(idx=r.sample_idx,img_name=name,kind=log['kind'],question_idx=idx,question=s.question[idx],role=typ,target=kl[0],outside=kl[1],delta=kl[0]-kl[1],matched=kl[2] if len(kl)>2 else np.nan))
        break
b=pd.DataFrame(ledger);b.to_csv('mask_ledger.csv',index=False)
print(b.groupby(['kind','status'],dropna=False).size())
print(b.query("status=='matched'").groupby('kind')[['candidates','avg_dist','matched_dist']].mean())
t=pd.DataFrame(results);t['same_delta']=t.target-t.matched;t.to_csv('local_kl.csv',index=False)
p=t.pivot(index=['idx','img_name','kind'],columns='role',values='delta').dropna().reset_index()
p['contrast']=p.focus-p.modality
p.to_csv('interaction.csv',index=False)
for typ,b in p.groupby('kind'):
    print(typ,len(b),b.img_name.nunique(),b[['focus','modality','contrast']].mean(),ci(b,'contrast'))
print(t.dropna().groupby(['kind','role']).same_delta.agg(['size','mean']))
