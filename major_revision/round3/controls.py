from census import *
import torch,re,hashlib
from sklearn.model_selection import GroupKFold
from scipy.ndimage import label,binary_dilation,distance_transform_edt
from scipy.signal import correlate
from PIL import ImageDraw
sys.path.insert(0,str(ROOT))
from extended_audit import AnswerHead,get_encoder,image_tensor,make_views,TF,five_controls
from torch.nn import functional as F
torch.set_num_threads(1)
f=torch.load(io.BytesIO(arc.read('medvqa/biomedclip_embeddings.pt')),map_location='cpu',weights_only=True)
df=pd.concat([r.assign(answer=f[s]['answers'],original_split=s) for s,r in frames.items()],ignore_index=True)
Q=torch.cat([f[s]['text'] for s in frames])
def norm(x):return ' '.join(re.findall(r'[a-z0-9]+',x.lower()))
def boxmask(name,im,labels):
    records=json.loads(z.read('Slake1.0/imgs/'+name.replace('source.jpg','detection.json')))
    g=Image.new('L',im.size)
    found=set()
    for record in records:
        for key,(x,y,w,h) in record.items():
            key=key.strip().lower()
            if key in labels and x>=0 and y>=0 and min(w,h)>0 and x+w<=im.width+1 and y+h<=im.height+1:
                ImageDraw.Draw(g).rectangle((x,y,x+w,y+h),fill=255)
                found.add(key)
    return g if found==labels else None
def component(m):
    lab,n=label(m,np.ones((3,3)))
    if not n:return np.zeros_like(m,dtype=bool)
    return lab==np.bincount(lab.ravel())[1:].argmax()+1
def match(t,allowed,gray):
    yy,xx=np.where(t)
    if not len(xx):return
    template=t[yy.min():yy.max()+1,xx.min():xx.max()+1].astype(float)
    ok=correlate(allowed.astype(float),template,mode='valid',method='fft')>t.sum()-.5
    r,c=np.where(ok)
    if not len(r):return
    grad=np.hypot(*np.gradient(gray))
    def calc(a):return correlate(a,template,mode='valid',method='fft')[r,c]/t.sum()
    rad=lambda y,x:np.hypot(y-55.5,x-55.5)/112
    mu=calc(gray)
    diff=np.stack([rad(r+yy.mean()-yy.min(),c+xx.mean()-xx.min())-rad(yy.mean(),xx.mean()),mu-gray[t].mean(),np.sqrt(np.maximum(calc(gray**2)-mu**2,0))-gray[t].std(),calc(grad)-grad[t].mean()],1)
    dist=np.linalg.norm(diff,axis=1);j=dist.argmin()
    cy,cx=int(r[j]),int(c[j])
    moved=np.zeros_like(t)
    moved[yy-yy.min()+cy,xx-xx.min()+cx]=True
    assert moved.sum()==t.sum() and np.all(allowed[moved]) and not np.any(t&moved)
    return moved,dict(candidates=len(r),distance=dist[j],avg_distance=dist.mean(),dy=cy-yy.min(),dx=cx-xx.min(),pixels=t.sum(),**dict(zip(['radial','brightness','contrast','gradient'],diff[j])))
def liver(name,im):
    m=seg(name)
    assert m.shape==im.size[::-1]
    b=boxmask(name,im,{'liver cancer'})
    native=component(m==175)
    coverage=(np.array(b)[native]>0).mean() if b is not None else 0.
    log=dict(img_name=name,native_pixels=native.sum(),box_coverage=coverage)
    if coverage<.9:return log,{}
    gray=np.asarray(make_views(im,False,112).convert('L'),float)/255.
    mm=np.asarray(make_views(Image.fromarray(m),True,112))
    target=np.asarray(make_views(Image.fromarray(native.astype('uint8')),True,112))>0
    ok=(mm==70)&~binary_dilation(mm==175,np.ones((3,3)))
    log['visible']=int(target.sum())
    if not target.any():return log,{}
    items={'outline':target}
    cy,cx=np.unravel_index(distance_transform_edt(target).argmax(),target.shape)
    for w in [8,6,4,3,2]:
        y,x=np.where(correlate(target.astype(float),np.ones((w,w)),mode='valid',method='fft')>w*w-.5)
        if not len(x):continue
        j=np.argmin((y+(w-1)/2-cy)**2+(x+(w-1)/2-cx)**2)
        sq=np.zeros_like(target)
        sq[y[j]:y[j]+w,x[j]:x[j]+w]=1
        items['square']=sq
        break
    pairs={}
    for k,t in items.items():
        out=match(t,ok,gray)
        log[k+'_size']=t.sum()
        if out:
            mc,stats=out
            pairs[k]=[t,mc]
            log.update({k+'_'+s:v for s,v in stats.items()})
    return log,pairs
meta=pd.concat([pd.DataFrame(json.loads(z.read('Slake1.0/'+s+'.json'))) for s in ['train','validate','test']])
content={(r.img_name,norm(r.question)):r.content_type for r in meta[meta.q_lang=='en'].itertuples()}
df['category']=[content.get((r.img_name,norm(r.question)),'') for r in df.itertuples()]
df['fold']=-1
for k,(_,ids) in enumerate(GroupKFold(5).split(df,groups=df.img_name)):df.loc[ids,'fold']=k
df[['img_name','fold','original_split']].drop_duplicates().to_csv('folds.csv',index=False)
masks=pd.read_csv('mask_counts.csv')
hosts=set(masks.loc[masks.liver&masks.liver_ca,'img_name'])
cache=Path(os.environ['TEMP'])/'vqa_round3'/'slake.pt'
enc,side,mean,std=get_encoder('resnet18',Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))/'resnet.pth','cpu')
enc.requires_grad_(False)
if cache.exists():original=torch.load(cache,weights_only=True)
else:
    original={}
    for name in df.img_name.unique():
        original[name]=enc(image_tensor(load(name),side,mean,std)[None])
    torch.save(original,cache)
X=torch.cat([original[n] for n in df.img_name])
qc=[];detail=[];partners=[];counts=[]
for k in range(5):
    print('fold',k,flush=True)
    fit=np.flatnonzero((df.fold!=k)&(df.fold!=(k+1)%5))
    vocab={v:j for j,v in enumerate(sorted(df.answer.iloc[fit].unique()))}
    torch.manual_seed(2026+k)
    head=AnswerHead(len(vocab))
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    labels=torch.tensor([vocab[v] for v in df.answer.iloc[fit]])
    for _ in range(20):
        for part in torch.randperm(len(fit)).split(128):
            ids=fit[part.numpy()]
            loss=F.cross_entropy(head(X[ids],Q[ids]),labels[part])
            opt.zero_grad();loss.backward();opt.step()
    head.eval().requires_grad_(False)
    for name,g in df[df.fold==k].groupby('img_name'):
        disease=g[g.question.map(norm)=='what diseases are included in the picture']
        if name in hosts:
            im=load(name)
            log,pairs=liver(name,im)
            log.update(split=g.original_split.iloc[0],fold=k,generic=len(disease)>0)
            qc.append(log)
        else:pairs={}
        if disease.empty:continue
        i=disease.index[0]
        im=load(name)
        bm=boxmask(name,im,set(v.strip() for v in df.answer[i].split(',')))
        if bm is not None:
            t=np.asarray(make_views(bm,True,112))>0
            cs=five_controls(t,2026+int(i))
            if len(cs)==5:pairs['box']=[t]+cs
        counts.append(dict(img_name=name,fold=k,answer=df.answer[i],box='box' in pairs))
        if not pairs:continue
        image=image_tensor(im,side,mean,std)
        blur=TF.gaussian_blur(image,17,5.)
        logits=head(X[g.index],Q[g.index]).double().log_softmax(-1)
        p=logits.exp()
        conf=pd.Series(p.amax(1).numpy(),index=g.index)
        entropy=pd.Series(-(p*logits).sum(1).numpy(),index=g.index)
        def suitable(j):
            text=norm(df.question[j])
            return df.category[j] in ['Position','Organ','Plane','Modality','Size','Quantity','Shape','Color'] and not re.search(r'abnormal|normal|disease|lesion|tumor|cancer|mass|edema|patholog|healthy',text) and not any(v.strip() in text for v in df.answer[i].split(','))
        idx=[j for j in g.index if suitable(j)]
        matchids={}
        for j in idx:
            dc=abs(conf[i]-conf[j]);dh=abs(entropy[i]-entropy[j])
            partners.append(dict(img_name=name,i=i,j=j,category=df.category[j],question=df.question[j],dc=dc,dh=dh))
        for c,h0,tag in [(0.10,0.50,'main'),(0.05,0.25,'strict')]:
            valid=[j for j in idx if abs(conf[i]-conf[j])<=c and abs(entropy[i]-entropy[j])<=h0]
            if valid:matchids[tag]=min(valid,key=lambda j:((conf[i]-conf[j])/c)**2+((entropy[i]-entropy[j])/h0)**2)
        mod=[j for j in idx if 'modality' in norm(df.question[j])]
        if mod:matchids['modality']=mod[0]
        matchids['focus']=i
        for tag,ms in pairs.items():
            views=torch.where(torch.tensor(np.stack(ms))[:,None],blur,image)
            v=torch.cat([original[name],enc(views)])
            for kind,j in matchids.items():
                lp=head(v,Q[j:j+1].expand(len(v),-1)).double().log_softmax(-1)
                kl=(lp[0].exp()*(lp[0]-lp[1:])).sum(1).numpy()
                detail.append(dict(img_name=name,fold=k,split=df.original_split[i],i=i,j=j,question=df.question[j],label=df.answer[i],category=df.category[j],kind=kind,operator=tag,area=ms[0].sum(),confidence=conf[j],entropy=entropy[j],target=kl[0],control=kl[1:].mean(),delta=kl[0]-kl[1:].mean(),in_vocab=df.answer[i] in vocab))
for rows,file in [(qc,'liver_qc'),(counts,'eligibility'),(detail,'oof_kl'),(partners,'question_candidates')]:
    pd.DataFrame(rows).to_csv(file+'.csv',index=False)
print(len(qc),len(counts),len(detail),flush=True)
