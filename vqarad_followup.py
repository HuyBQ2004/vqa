"""Image-disjoint VQA-RAD yes/no replication with a prediction-conditioned tile selector."""
from pathlib import Path
from io import BytesIO
import hashlib
import argparse
import urllib.request
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from compare_backbones import scores
from extended_audit import get_encoder,image_tensor

FILES={'train-00000-of-00001-eb8844602202be60.parquet':'b07c3441467b99060e5ec412ddd05be06f86f01f23bfa3debfbbcab47874a06e',
       'test-00000-of-00001-e5bc3d208bb4deeb.parquet':'eb520bdab1116dd4f420120da19049d2315389fa126d031f65ec42e153264ea7'}


def run(folder,out,weights=None):
    folder.mkdir(parents=True,exist_ok=True)
    frames=[]
    for name,h in FILES.items():
        p=folder/name
        if not p.exists():
            urllib.request.urlretrieve('https://huggingface.co/datasets/flaviagiammarino/vqa-rad/resolve/main/data/'+name,p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        frames.append(pd.read_parquet(p))
    df=pd.concat(frames,ignore_index=True)
    df['answer']=df.answer.str.strip().str.lower()
    df=df[df.answer.isin(['yes','no'])].copy()
    df['image_id']=df.image.map(lambda a: hashlib.sha256(np.asarray(Image.open(BytesIO(a['bytes'])).convert('RGB')).tobytes()).hexdigest())
    df=df.drop_duplicates(['image_id','question','answer']).reset_index(drop=True)
    train,remaining=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=2026).split(df,groups=df.image_id))
    vi,ti=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=2026).split(remaining,groups=df.image_id.iloc[remaining]))
    val,test=remaining[vi],remaining[ti]
    df['split']='train'
    df.loc[val,'split']='validation'
    df.loc[test,'split']='test'
    assert df.groupby('image_id').split.nunique().max()==1
    torch.set_num_threads(min(4,torch.get_num_threads()))
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    encoder,side,mean,std=get_encoder('resnet18',weights,dev)
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2)
    vectorizer.fit(df.question.iloc[train])
    Q=torch.tensor(vectorizer.transform(df.question).toarray(),dtype=torch.float32,device=dev)
    Y=torch.tensor((df.answer=='yes').to_numpy().astype(int),device=dev)
    unique=df.drop_duplicates('image_id')
    ix=pd.Index(unique.image_id).get_indexer(df.image_id)
    cache=[]
    with torch.inference_mode():
        for row in unique.itertuples():
            im=Image.open(BytesIO(row.image['bytes'])).convert('RGB')
            x=image_tensor(im,side,mean,std)
            tiles=torch.arange(16).reshape(4,4).repeat_interleave(side//4,0).repeat_interleave(side//4,1)
            masks=(tiles[None]==torch.arange(16)[:,None,None])[:,None]
            # Grey occlusion selects the target; Gaussian blur measures its response.
            views=torch.cat([x[None],torch.where(masks,0.,x),torch.where(masks,TF.gaussian_blur(x,17,5.),x)])
            cache.append(F.normalize(encoder(views.to(dev)),dim=-1).cpu())
    emb=torch.stack(cache).to(dev)
    a=emb[ix,0].clone()
    summaries=[]
    all_rows=[]
    df.drop(columns='image').to_csv(out/'vqarad_split.csv',index=False)
    for seed in [2026,2027,2028]:
        torch.manual_seed(seed)
        head=nn.Sequential(nn.Linear(512+Q.shape[1],128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,2)).to(dev)
        opt=torch.optim.AdamW(head.parameters(),lr=.001)
        for _ in range(20):
            for idx in torch.randperm(len(train)).split(64):
                ids=train[idx.numpy()]
                opt.zero_grad()
                F.cross_entropy(head(torch.cat([a[ids],Q[ids]],-1)),Y[ids]).backward()
                opt.step()
        head.eval()
        rows=[]
        with torch.no_grad():
            for i in np.r_[val,test]:
                lp=head(torch.cat([emb[ix[i]],Q[i].expand(33,-1)],-1)).double().log_softmax(-1)
                pred=int(lp[0].argmax())
                tile=int((lp[0,pred].exp()-lp[1:17,pred].exp()).argmax())
                pool=np.delete(np.arange(16),tile)
                controls=np.random.default_rng(2026+int(i)).choice(pool,size=5,replace=False)
                kl=(lp[0].exp()*(lp[0]-lp[17:])).sum(-1)
                rows.append(dict(row_id=i,img_name=df.image_id[i],split=df.split[i],correct=int(pred==int(Y[i])),
                                 confidence=float(lp[0,pred].exp()),delta_kl=float(kl[tile]-kl[controls].mean()),seed=seed))
        rr=pd.DataFrame(rows)
        c=logit(rr.confidence.clip(1e-6,1-1e-6))
        d=rr.delta_kl
        feats=np.column_stack([c,np.sign(d)*np.log1p(1000*d.abs())])
        v=rr.split=='validation'
        for k,key in [(1,'base'),(2,'extended')]:
            pipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1))
            pipe.fit(feats[v,:k],rr.correct[v])
            pred=pipe.predict_proba(feats[~v,:k])[:,1]
            rr.loc[~v,key]=pred
            s=scores(rr.correct[~v].to_numpy(),pred)
            summaries.append(dict(seed=seed,model=key,qa=sum(~v),images=rr.img_name[~v].nunique(),
                                  accuracy=rr.correct[~v].mean(),**dict(zip(['AUROC','AURC','Brier','LogLoss'],s))))
        all_rows.append(rr)
    predictions=pd.concat(all_rows)
    predictions.to_csv(out/'vqarad_predictions.csv',index=False)
    paired_intervals(predictions,out)
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'vqarad_summary.csv',index=False)
    print(summary.to_string(index=False))


def paired_intervals(predictions,out):
    from reviewer_statistics import cluster_draws,auc
    records=[]
    for seed,g in predictions.query("split=='test'").groupby('seed'):
        y=g.correct.to_numpy()
        w=cluster_draws(g)
        delta=auc(w,y,g.extended)-auc(w,y,g.base)
        lo,hi=np.nanquantile(delta,[.025,.975])
        records.append(dict(seed=seed,ci_low=lo,ci_high=hi))
    pd.DataFrame(records).to_csv(out/'vqarad_paired_intervals.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('folder','out','weights'):
        p.add_argument('--'+arg,type=Path,required=arg!='weights')
    run(**vars(p.parse_args()))
