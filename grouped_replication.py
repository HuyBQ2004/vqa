"""Five image folds with separate answer-head, calibration and evaluation partitions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from extended_audit import AnswerHead, get_encoder, image_tensor, ident, boxes_for, make_views, five_controls
from torchvision.transforms import functional as TF
from compare_backbones import scores


def paired_intervals(rows,out):
    rows = rows.reset_index(drop=True)
    clusters = list(rows.groupby('img_name',sort=True).indices.values())
    rng = np.random.default_rng(2026)
    y = rows.correct.to_numpy()
    a,b = rows.p_base.to_numpy(),rows.p_extended.to_numpy()
    diff = scores(y,b)-scores(y,a)
    draws = []
    for _ in range(5000):
        ids = np.concatenate([clusters[j] for j in rng.integers(len(clusters),size=len(clusters))])
        draws.append(scores(y[ids],b[ids])-scores(y[ids],a[ids]))
    low,high = np.nanquantile(draws,[.025,.975],axis=0)
    pd.DataFrame(dict(metric=['AUROC','AURC','Brier','LogLoss'],difference=diff,
                      ci_low=low,ci_high=high)).to_csv(out/'grouped_paired_intervals.csv',index=False)


def run(root,images,out,weights=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(min(4,torch.get_num_threads()))
    encoder,side,mean,std = get_encoder('resnet18',weights,device)
    f = torch.load(root/'biomedclip_embeddings.pt',weights_only=True,map_location='cpu')
    files = {'train':'adaptive_prior/oof/train_image_folds.csv',
             'validation':'consistency_training/paired_validation_predictions.csv',
             'test':'test_evaluation/slake_test_predictions.csv'}
    frames = []
    for split,file in files.items():
        frame = pd.read_csv(root/file,keep_default_na=False)
        answers = f[split]['answers']
        if split=='train':
            assert frame.answer.str.strip().str.lower().tolist()==answers
        else:
            assert np.array_equal(frame.true_id,[f['answer2id'].get(a,-1) for a in answers])
        frames.append(frame.assign(answer=answers,original_split=split,sample_idx=np.arange(len(frame))))
    df = pd.concat(frames,ignore_index=True)
    Q = torch.cat([f[s]['text'] for s in files]).to(device)
    folds = np.empty(len(df),int)
    for k,(_,ids) in enumerate(GroupKFold(5).split(df,groups=df.img_name)):
        folds[ids] = k
    original = {}
    edits = {}
    candidates = []
    with torch.no_grad():
        for name,g in df.groupby('img_name',sort=True):
            path = images/name
            with Image.open(path) as source:
                im = source.convert('RGB')
            x = image_tensor(im,side,mean,std).to(device)
            original[name] = encoder(x[None]).cpu()
            boxes = boxes_for(path,im.size)
            cache = {}
            for i,row in g.iterrows():
                labels = tuple(sorted({a.strip() for a in row.answer.split(',')}))
                if not ident(row.question) or not set(labels)<=boxes.keys():
                    continue
                mask = Image.new('L',im.size)
                draw = ImageDraw.Draw(mask)
                for label in labels:
                    for xyxy in boxes[label]:
                        draw.rectangle(xyxy,fill=255)
                m = np.asarray(make_views(mask,True,side))>0
                controls = five_controls(m,2026+i)
                candidates.append(dict(row_id=i,img_name=name,fold=folds[i],n_controls=len(controls)))
                if len(controls)!=5:
                    continue
                if labels not in cache:
                    cache[labels] = TF.gaussian_blur(x,17,5.)
                ms = torch.as_tensor(np.stack([m]+controls),device=device)[:,None]
                edits[i] = encoder(torch.where(ms,cache[labels],x)).cpu()
    X = torch.cat([original[n] for n in df.img_name]).to(device)
    results = []
    for k in range(5):
        torch.manual_seed(2026+k)
        cal_fold = (k+1)%5
        fit = np.flatnonzero((folds!=k)&(folds!=cal_fold))
        vocab = {a:j for j,a in enumerate(sorted(df.answer.iloc[fit].unique()))}
        head = AnswerHead(len(vocab)).to(device)
        opt = torch.optim.AdamW(head.parameters(),lr=.001)
        y = torch.tensor([vocab[a] for a in df.answer.iloc[fit]],device=device)
        for _ in range(20):
            for ids in torch.randperm(len(fit)).split(128):
                idx = fit[ids.numpy()]
                opt.zero_grad()
                F.cross_entropy(head(X[idx],Q[idx]),y[ids]).backward()
                opt.step()
        head.eval()
        cohort = []
        with torch.no_grad():
            for i,emb in edits.items():
                if folds[i] not in (k,cal_fold) or df.answer[i] not in vocab:
                    continue
                vec = torch.cat([X[i:i+1],emb.to(device)])
                lp = head(vec,Q[i:i+1].expand(len(vec),-1)).log_softmax(-1)
                p = lp[0].exp()
                kl = (p*(lp[0]-lp[1:])).sum(-1)
                cohort.append(dict(row_id=i,img_name=df.img_name[i],original_split=df.original_split[i],
                                   sample_idx=df.sample_idx[i],fold=folds[i],correct=int(p.argmax()==vocab[df.answer[i]]),
                                   confidence=p.max().item(),delta_kl=(kl[0]-kl[1:].mean()).item()))
        rows = pd.DataFrame(cohort)
        c = rows.confidence.clip(1e-6,1-1e-6)
        d = rows.delta_kl
        a = np.column_stack([np.log(c/(1-c)),np.sign(d)*np.log1p(1000*d.abs())])
        cal = rows.fold==cal_fold
        test = rows.loc[~cal].copy()
        for n,name in [(1,'p_base'),(2,'p_extended')]:
            pipe = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
            pipe.fit(a[cal,:n],rows.correct[cal])
            test[name] = pipe.predict_proba(a[~cal,:n])[:,1]
        results.append(test)
    rows = pd.concat(results,ignore_index=True)
    assert rows.row_id.is_unique and rows.groupby('img_name').fold.nunique().max()==1
    rows.to_csv(out/'grouped_replication_predictions.csv',index=False)
    paired_intervals(rows,out)
    pd.DataFrame(candidates).to_csv(out/'grouped_replication_candidates.csv',index=False)
    summaries = []
    for name,g in [('pooled',rows),*rows.groupby('fold')]:
        for col in ('p_base','p_extended'):
            vals=scores(g.correct.to_numpy(),g[col].to_numpy())
            summaries.append(dict(fold=name,model=col,qa=len(g),images=g.img_name.nunique(),
                                  **dict(zip(['AUROC','AURC','Brier','LogLoss'],vals))))
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'grouped_replication_summary.csv',index=False)
    print(summary.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('root','images','out','weights'):
        p.add_argument('--'+arg,type=Path,required=arg!='weights')
    a=p.parse_args()
    run(a.root,a.images,a.out,a.weights)
