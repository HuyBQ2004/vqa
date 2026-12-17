from images import *
import sys,torch
from PIL import ImageDraw
sys.path.insert(0,str(ROOT))
from extended_audit import AnswerHead,get_encoder,image_tensor,make_views,TF,five_controls
torch.set_num_threads(1)
torch.set_grad_enabled(False)
r=pd.read_csv('../shuffled.csv')
arc=zipfile.ZipFile(ROOT/'medvqa_audit_inputs.zip')
f=torch.load(io.BytesIO(arc.read('medvqa/biomedclip_embeddings.pt')),map_location='cpu',weights_only=True)
q=f['test']['text']
net=AnswerHead(len(f['answer2id']))
net.load_state_dict(torch.load(ROOT/'extended_results/resnet18_answer_head.pt',map_location='cpu',weights_only=True))
net.eval()
enc,side,mean,std=get_encoder('resnet18',Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))/'resnet.pth','cpu')
saved=pd.read_csv(ROOT/'extended_results/resnet18_qa.csv').query("split=='test' and selector=='annotation' and sigma==5 and cohort=='identification'").set_index('sample_idx')
results=[]
for row in a.itertuples():
    i=row.sample_idx
    if row.reference.split(',')[0] in set(codes.values())-{'brain edema','brain enhancing tumor','brain non-enhancing tumor','liver cancer','lung cancer','kidney cancer'}:continue
    b=r[(r.img_name==row.img_name)&r.question.str.contains('modality',case=False)]
    if not len(b):continue
    im=load(row.img_name)
    box=json.loads(z.read('Slake1.0/imgs/'+row.img_name.replace('source.jpg','detection.json')))
    geom=Image.new('L',im.size)
    for record in box:
        for label,(x,y,w,h) in record.items():
            if label.lower().strip() in [s.strip() for s in row.reference.split(',')]:ImageDraw.Draw(geom).rectangle((x,y,x+w,y+h),fill=255)
    target=np.asarray(make_views(geom,True,side))>0
    masks=[target]+five_controls(target,2026+i)
    assert len(masks)==6
    image=image_tensor(im,side,mean,std)
    views=torch.where(torch.tensor(np.stack(masks))[:,None],TF.gaussian_blur(image,17,5.),image)
    emb=enc(torch.cat([image[None],views]))
    rec=dict(img_name=row.img_name,idx=i,modality_idx=b.index[0],question=row.question,other=b.question.iloc[0],label=row.reference)
    for tag,idx in [('disease',i),('modality',b.index[0])]:
        lp=net(emb,q[idx:idx+1].expand(len(emb),-1)).log_softmax(-1)
        v=(lp[0].exp()*(lp[0]-lp[1:])).sum(1).numpy()
        rec[tag+'_confidence']=lp[0].exp().max().item()
        rec[tag+'_target']=v[0]
        rec[tag+'_controls']=v[1:].mean()
        rec[tag]=v[0]-v[1:].mean()
        if idx==i:
            assert lp[0].argmax().item()==saved.loc[i,'pred_id']
            assert abs(rec[tag]-saved.loc[i,'delta_kl'])<.00005,(i,rec[tag],saved.loc[i,'delta_kl'])
    rec['interaction']=rec['disease']-rec['modality']
    results.append(rec)
out=pd.DataFrame(results)
out.to_csv('box_interaction.csv',index=False)
print(out[['label','disease','modality','interaction']].to_string(index=False))
print(out.mean(numeric_only=True))
x=out.groupby('img_name').interaction.agg(['sum','size']).to_numpy()
j=np.random.default_rng(2026).integers(len(x),size=(5000,len(x)))
p=x[j].sum(1)
print(len(out),len(x),np.percentile(p[:,0]/p[:,1],[2.5,97.5]),out.interaction.median(),(out.interaction>0).sum())
