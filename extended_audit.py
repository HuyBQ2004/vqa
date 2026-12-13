"""SLAKE follow-up. Run in Kaggle with the original SLAKE and medvqa outputs."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms as T
from torchvision.transforms import functional as TF
from sklearn.metrics import roc_auc_score


class AnswerHead(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(1536, 512), nn.ReLU(), nn.Dropout(.3),
                                        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(.2),
                                        nn.Linear(256, classes))

    def forward(self, image, text):
        image, text = F.normalize(image, dim=-1), F.normalize(text, dim=-1)
        return self.classifier(torch.cat((image, text, image * text), dim=-1))


def ident(question):
    q = re.sub(r'[^a-z0-9]+', ' ', question.lower()).strip()
    if any(w in q for w in ('bigger', 'larger than', 'smaller than', 'compared', 'compare',
                             'which is larger', 'where', 'located', 'location', 'left side', 'right side')):
        return False
    return any(w in q for w in ('what disease', 'which disease', 'what abnormalities',
                                 'which abnormalities', 'what abnormality', 'what organ',
                                 'which organ', 'main organ', 'largest organ'))


def boxes_for(image_file, size):
    path = image_file.with_name('detection.json')
    boxes = {}
    if path.exists():
        for record in json.loads(path.read_text(encoding='utf8')):
            for label, (x, y, w, h) in record.items():
                if (min(x, y) >= 0 and min(w, h) > 0 and
                        x + w <= size[0] + 1 and y + h <= size[1] + 1):
                    boxes.setdefault(label.lower().strip(), []).append((x, y, x+w, y+h))
    return boxes


def make_views(im, mask, side):
    # BiomedCLIP evaluation uses shortest-edge bicubic resize and center crop.
    interp = T.InterpolationMode.NEAREST if mask else T.InterpolationMode.BICUBIC
    return TF.center_crop(TF.resize(im, side, interpolation=interp), [side, side])


def five_controls(mask, seed):
    rng = np.random.default_rng(seed)
    y, x = np.where(mask)
    if not len(x):
        return []
    offsets = set()
    controls = []
    for _ in range(1500):
        dx = int(rng.integers(-x.min(), mask.shape[1]-x.max()))
        dy = int(rng.integers(-y.min(), mask.shape[0]-y.max()))
        if (dx, dy) in offsets:
            continue
        offsets.add((dx, dy))
        if mask[y+dy, x+dx].mean() <= .1:
            c = np.zeros_like(mask)
            c[y+dy, x+dx] = True
            controls.append(c)
            if len(controls) == 5:
                break
    return controls


def image_tensor(im, side, mean, std):
    return TF.normalize(TF.to_tensor(make_views(im, False, side)), mean, std)


def get_encoder(kind, weights, device):
    if kind == 'resnet18':
        net = models.resnet18(weights=None if weights else models.ResNet18_Weights.IMAGENET1K_V1)
        if weights:
            net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        net.fc = nn.Identity()
        return net.eval().to(device), 112, [.485,.456,.406], [.229,.224,.225]
    import timm
    if not weights:
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download('microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
                                  'open_clip_pytorch_model.bin')
    state = torch.load(weights, map_location='cpu', weights_only=True)
    vit = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)
    vit.load_state_dict({k.removeprefix('visual.trunk.'):v for k,v in state.items()
                         if k.startswith('visual.trunk.')})
    proj = nn.Linear(768, 512, bias=False)
    proj.load_state_dict({'weight':state['visual.head.proj.weight']})
    return nn.Sequential(vit, proj).eval().to(device), 224, [.48145466,.4578275,.40821073], [.26862954,.26130258,.27577711]


def train_head(head, encoder, data, features, labels, images, side, mean, std, device):
    unique = data.img_name.unique()
    representations = []
    with torch.no_grad():
        for start in range(0, len(unique), 16):
            batch = []
            for name in unique[start:start+16]:
                with Image.open(images/name) as im:
                    batch.append(image_tensor(im.convert('RGB'),side,mean,std))
            representations.append(encoder(torch.stack(batch).to(device)).cpu())
    ix = pd.Index(unique).get_indexer(data.img_name)
    X = torch.cat(representations)[ix].to(device)
    Q, Y = features.to(device), labels.to(device)
    opt = torch.optim.AdamW(head.parameters(),lr=.001)
    head.train()
    for _ in range(20):
        for ids in torch.randperm(len(Y)).split(128):
            opt.zero_grad()
            loss = F.cross_entropy(head(X[ids],Q[ids]),Y[ids])
            loss.backward()
            opt.step()
    head.eval()


def interventions(encoder, head, image, text, masks, sigmas):
    with torch.inference_mode():
        ref = head(encoder(image[None]), text).log_softmax(-1)
        result = {}
        masks = torch.as_tensor(np.stack(masks),device=image.device)[:,None]
        for sigma in sigmas:
            blurred = TF.gaussian_blur(image,17,sigma)
            batch = torch.where(masks,blurred,image)
            new = head(encoder(batch),text.expand(len(batch),-1)).log_softmax(-1)
            kl = (ref.exp()*(ref-new)).sum(-1).cpu().numpy()
            result[sigma] = (float(kl[0]),kl[1:].tolist())
    return ref.exp()[0], result


def summarize(rows):
    summary = []
    for keys,g in rows.groupby(['split','cohort','selector','sigma']):
        y = g.correct.to_numpy()
        rec = dict(zip(['split','cohort','selector','sigma'],keys))
        rec.update(qa=len(g),images=g.img_name.nunique(),correct=int(y.sum()),
                   mean_delta_kl=g.delta_kl.mean())
        for name in ('confidence','delta_kl'):
            score = g[name].to_numpy()
            errors = 1-y[np.argsort(-score,kind='stable')]
            rec['auc_'+name] = roc_auc_score(y,score) if len(set(y))==2 else np.nan
            rec['aurc_'+name] = np.mean(np.cumsum(errors)/np.arange(1,len(y)+1))
        summary.append(rec)
    return pd.DataFrame(summary)


def run(root, images, out, kind, weights=None):
    torch.manual_seed(2026)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out.mkdir(parents=True,exist_ok=True)
    features = torch.load(root/'biomedclip_embeddings.pt',map_location='cpu',weights_only=True)
    files = {'train':'adaptive_prior/oof/train_image_folds.csv',
             'validation':'consistency_training/paired_validation_predictions.csv',
             'test':'test_evaluation/slake_test_predictions.csv'}
    data = {s:pd.read_csv(root/f,keep_default_na=False) for s,f in files.items()}
    for s,df in data.items():
        assert len(df)==len(features[s]['answers'])
        labels = [features['answer2id'].get(a,-1) for a in features[s]['answers']]
        if s=='train':
            assert df.answer.str.strip().str.lower().tolist()==features[s]['answers']
        else:
            assert np.array_equal(df.true_id,labels)
        df['answer'] = features[s]['answers']
        for t,other in data.items():
            if s!=t:
                assert set(df.img_name).isdisjoint(other.img_name)
    encoder,side,mean,std = get_encoder(kind,weights,device)
    encoder.requires_grad_(False)
    head = AnswerHead(len(features['answer2id'])).to(device)
    if kind=='biomedclip':
        state = torch.load(root/'consistency_training/ce_only_best.pt',map_location='cpu',weights_only=True)
        head.load_state_dict(state['model_state_dict'])
    else:
        labels = torch.tensor([features['answer2id'][a] for a in features['train']['answers']])
        train_head(head,encoder,data['train'],features['train']['text'],labels,images,side,mean,std,device)
        torch.save(head.state_dict(),out/'resnet18_answer_head.pt')
    head.eval().requires_grad_(False)
    results,ledger = [],[]
    for split in ('validation','test'):
        for idx,row in data[split].iterrows():
            is_id = ident(row.question)
            # Additional positives answer a different task; keep them in a separate stratum.
            mention = re.fullmatch(r'does the picture contain (.+?)\?',row.question.strip().lower())
            if not is_id and not mention:
                continue
            path = images/row.img_name
            with Image.open(path) as im:
                im = im.convert('RGB')
            boxes = boxes_for(path,im.size)
            labels = set(row.answer.split(','))
            labels = {s.strip() for s in labels}
            cohort = 'identification' if is_id else 'presence'
            if mention:
                labels = {mention[1]}
            oracle = labels <= boxes.keys() and (is_id or row.answer=='yes')
            selectors = []
            if oracle and row.true_id>=0:
                geom = Image.new('L',im.size)
                draw = ImageDraw.Draw(geom)
                for label in labels:
                    for xyxy in boxes[label]:
                        draw.rectangle(xyxy,fill=255)
                selectors.append(('annotation',np.asarray(make_views(geom,True,side))>0))
            # Apply prediction-conditioned selector to all eligible questions before checking correctness.
            predict_region = kind=='resnet18'
            if not selectors and not predict_region:
                continue
            x = image_tensor(im,side,mean,std).to(device)
            q = features[split]['text'][idx:idx+1].to(device)
            if predict_region:
                x.requires_grad_(True)
                logits = head(encoder(x[None]),q)
                pred = logits.argmax(1)
                grad, = torch.autograd.grad(logits[0,pred.item()],x)
                saliency = (x*grad).abs().sum(0).detach()
                block = side//4
                tile = F.avg_pool2d(saliency[None,None],block).argmax().item()
                yy,xx = divmod(tile,4)
                mask = np.zeros((side,side),bool)
                mask[yy*block:(yy+1)*block,xx*block:(xx+1)*block] = True
                selectors.append(('predicted_logit',mask))
                x = x.detach()
            for selector,mask in selectors:
                controls = five_controls(mask,2026+idx)
                ledger.append(dict(split=split,sample_idx=idx,img_name=row.img_name,
                                   cohort=cohort,selector=selector,n_controls=len(controls),
                                   in_vocab=row.true_id>=0))
                if len(controls)!=5 or row.true_id<0:
                    continue
                sigmas = [5.] if kind=='biomedclip' else [2.,5.]
                prob,effects = interventions(encoder,head,x,q,[mask]+controls,sigmas)
                pid = prob.argmax().item()
                if kind=='biomedclip':
                    expected = row.ce_only_pred if split=='validation' else row.pred_ce_only
                    assert pid==int(expected), (split,idx,pid,expected)
                for sigma,(target,control) in effects.items():
                    results.append(dict(split=split,sample_idx=idx,img_name=row.img_name,
                                        question=row.question,reference=row.answer,cohort=cohort,
                                        selector=selector,sigma=sigma,correct=int(pid==row.true_id),
                                        pred_id=pid,confidence=prob.max().item(),target_kl=target,
                                        controls=json.dumps(control),delta_kl=target-np.mean(control)))
        pd.DataFrame(ledger).to_csv(out/f'{kind}_eligibility.csv',index=False)
        rows = pd.DataFrame(results)
        rows.to_csv(out/f'{kind}_qa.csv',index=False)
        summary = summarize(rows)
        summary.to_csv(out/f'{kind}_summary.csv',index=False)
        print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/kaggle/working/medvqa'))
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('/kaggle/working/medvqa/extended_audit'))
    parser.add_argument('--backbone',choices=['resnet18','biomedclip'],required=True)
    parser.add_argument('--weights',type=Path)
    args=parser.parse_args()
    run(args.root,args.images,args.out,args.backbone,args.weights)
