"""Five-control SLAKE sensitivity and uncertainty comparisons on matched identification QA."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp, logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torchvision.transforms import functional as TF
from torch.nn import functional as F
from extended_audit import AnswerHead, get_encoder, boxes_for, image_tensor, make_views, five_controls
from compare_backbones import scores


def run(root,images,out,weights=None):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    net,side,mean,std=get_encoder('resnet18',weights,dev)
    head=AnswerHead(205).to(dev)
    head.load_state_dict(torch.load(out/'resnet18_answer_head.pt',weights_only=True,map_location=dev))
    net.requires_grad_(False)
    head.eval().requires_grad_(False)
    data=torch.load(root/'biomedclip_embeddings.pt',weights_only=True,map_location='cpu')
    rows=pd.read_csv(out/'resnet18_qa.csv').query("selector=='annotation' and cohort=='identification' and sigma==5").copy()
    original=[]
    records=[]
    for r in rows.itertuples():
        path=images/r.img_name
        with Image.open(path) as src:
            im=src.convert('RGB')
        x=image_tensor(im,side,mean,std).to(dev).requires_grad_(True)
        boxes=boxes_for(path,im.size)
        mask=Image.new('L',im.size)
        draw=ImageDraw.Draw(mask)
        for label in r.reference.split(','):
            for box in boxes[label.strip()]:
                draw.rectangle(box,fill=255)
        m=np.asarray(make_views(mask,True,side))>0
        masks=torch.tensor(np.stack([m]+five_controls(m,2026+r.sample_idx)),device=dev)
        q=data[r.split]['text'][r.sample_idx:r.sample_idx+1].to(dev)
        logits=head(net(x[None]),q)[0]
        pred=int(logits.argmax())
        assert pred==r.pred_id
        grad,=torch.autograd.grad(logits[pred],x)
        attr=F.avg_pool2d((x*grad).sum(0).relu()[None,None],side//7).flatten()
        areas=F.avg_pool2d(masks[:1,None].float(),side//7).flatten()
        coverage=float(areas[attr.argmax()])
        with torch.no_grad():
            b=TF.gaussian_blur(x,17,5.)
            mods=torch.where(masks[:,None],b,x)
            new=head(net(mods),q.expand(len(mods),-1)).double()
            l=logits.detach().double()
            p=l.softmax(-1)
            pp=new.softmax(-1)
            mixed=(p+pp)/2
            js=(p*(p.log()-mixed.log())+pp*(pp.log()-mixed.log())).sum(-1)/2
            kl=(p*(l.log_softmax(-1)-new.log_softmax(-1))).sum(-1)
            drop=p[pred]-pp[:,pred]
            a,c=l.topk(2).indices
            margin=(l[a]-l[c])-(new[:,a]-new[:,c])
            energy=(mods-x).abs().mean(1).sum((1,2))/masks.sum((1,2))
            diff=lambda v: (v[0]-v[1:].mean()).item()
            assert abs(diff(kl)-r.delta_kl)<1e-4
            original.append(l.cpu().numpy())
            records.append(dict(split=r.split,sample_idx=r.sample_idx,img_name=r.img_name,correct=r.correct,
                                reference=r.reference,confidence=r.confidence,log_conf=logit(np.clip(r.confidence,1e-6,1-1e-6)),
                                neg_entropy=(p*p.log()).sum().item(),prob_margin=(p[a]-p[c]).item(),
                                kl=diff(kl),js=diff(js),drop=diff(drop),margin_drop=diff(margin),
                                pixel_diff=diff(energy),area=m.mean(),coverage=coverage,
                                pathology=int('disease' in r.question.lower() or 'abnormalit' in r.question.lower()),
                                label=data['answer2id'][r.reference]))
    df=pd.DataFrame(records)
    val=df.split=='validation'
    logits=np.asarray(original)
    lab=df.label.to_numpy()[val]
    def nll(log_t):
        z=logits[val]/np.exp(log_t)
        return (logsumexp(z,axis=1)-z[np.arange(len(z)),lab]).mean()
    temp=np.exp(minimize_scalar(nll,bounds=(-4,4),method='bounded').x)
    df['scaled_confidence']=softmax(logits/temp,axis=1).max(axis=1)
    df['temperature']=temp
    y=df.correct.to_numpy()
    results=[]
    def add(name,p,prob):
        s=scores(y[~val],p) if prob else [roc_auc_score(y[~val],p),
            np.mean(np.cumsum((1-y[~val])[np.argsort(-p,kind='stable')])/np.arange(1,len(p)+1)),np.nan,np.nan]
        results.append(dict(model=name,**dict(zip(['AUROC','AURC','Brier','LogLoss'],s))))
    for col in ['confidence','scaled_confidence','neg_entropy','prob_margin','js','drop','margin_drop','kl']:
        add(col,df.loc[~val,col].to_numpy(),col in ['confidence','scaled_confidence'])
    for col in ['kl','js','drop','margin_drop']:
        df['signed_'+col]=np.sign(df[col])*np.log1p(1000*df[col].abs())
    spatial=['log_conf','coverage','area','pathology']
    for name,cols in [('base',['log_conf']),*[(c+'_added',['log_conf','signed_'+c]) for c in ['kl','js','drop','margin_drop']],
                      ('spatial',spatial),('spatial_kl',spatial+['signed_kl']),
                      ('spatial_energy',spatial+['pixel_diff']),('spatial_energy_kl',spatial+['pixel_diff','signed_kl'])]:
        pipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1))
        pipe.fit(df.loc[val,cols],y[val])
        p=pipe.predict_proba(df.loc[~val,cols])[:,1]
        df.loc[~val,'p_'+name]=p
        add(name,p,True)
    df.to_csv(out/'uncertainty_qa.csv',index=False)
    pd.DataFrame(results).to_csv(out/'uncertainty_metrics.csv',index=False)
    print('Temperature',temp,pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('root','images','out','weights'):
        p.add_argument('--'+arg,type=Path,required=arg!='weights')
    run(**vars(p.parse_args()))
