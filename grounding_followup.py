"""Compare two predicted-logit attribution methods and render archived BiomedCLIP cases."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from extended_audit import AnswerHead, get_encoder, image_tensor, make_views


def run(root, images, out, weights=None):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    bbox = root/'evidence_localization/bbox_grounding'
    strict = pd.read_csv(bbox/'val_bbox_strict_v1.csv')
    val = pd.read_csv(root/'evidence_localization/heldout_reliability_v1/heldout_reliability_results.csv')
    coverage = pd.read_csv(bbox/'val_coverage_weighted_grounding.csv')
    merged = strict.merge(val,on=['sample_idx','img_name'],validate='1:1').merge(
        coverage[['sample_idx','img_name','coverage_top1']],on=['sample_idx','img_name'],validate='1:1')
    merged = merged[merged.true_id>=0].sort_values('sample_idx')
    assert len(merged)==51
    cases = merged[(merged.correct==0)&(merged.coverage_top1>=.5)].drop_duplicates('img_name').head(2)
    fig,axes = plt.subplots(2,2,figsize=(6.5,6.7))
    features = torch.load(root/'biomedclip_embeddings.pt',map_location='cpu',weights_only=True)
    encoder,side,mean,std = get_encoder('resnet18',weights,device)
    head = AnswerHead(205).to(device)
    head.load_state_dict(torch.load(out/'resnet18_answer_head.pt',map_location=device,weights_only=True))
    head.eval().requires_grad_(False)
    encoder.requires_grad_(False)
    rows = []
    for row in merged.itertuples():
        with Image.open(images/row.img_name) as source:
            im = source.convert('RGB')
        mask = Image.new('L',im.size)
        draw = ImageDraw.Draw(mask)
        for b in json.loads(row.bounding_boxes):
            draw.rectangle((b['x'],b['y'],b['x']+b['width'],b['y']+b['height']),fill=255)
        if row.sample_idx in cases.sample_idx.values:
            j = cases.sample_idx.tolist().index(row.sample_idx)
            m = np.asarray(make_views(mask,True,224))
            vis = make_views(im,False,224)
            a = np.load(bbox/f'val_pixel_grad_maps/pixelgrad_{row.sample_idx}.npy').reshape(7,7)
            axes[j,0].imshow(vis)
            axes[j,0].contour(m,levels=[127],colors=['cyan'],linewidths=1)
            axes[j,1].imshow(vis)
            axes[j,1].imshow(a,extent=(-.5,223.5,223.5,-.5),interpolation='nearest',cmap='inferno',alpha=.58)
            axes[j,1].contour(m,levels=[127],colors=['cyan'],linewidths=1)
            pred = features['id2answer'][row.pred_id]
            axes[j,0].set_title(f'QA {row.sample_idx} | Reference: {row.answer}',fontsize=10)
            axes[j,1].set_title(f'Predicted: {pred} | Coverage@1: {row.coverage_top1:.2f}',fontsize=10)
        x = image_tensor(im,side,mean,std).to(device)
        q = features['validation']['text'][row.sample_idx:row.sample_idx+1].to(device)
        # Midpoint quadrature with a zero (mean-color) baseline.
        points = (torch.arange(8,device=device)+.5)/8
        inputs = torch.cat((x[None],points[:,None,None,None]*x)).requires_grad_(True)
        logits = head(encoder(inputs),q.expand(len(inputs),-1))
        cls = int(logits[0].argmax())
        grads, = torch.autograd.grad(logits[:,cls].sum(),inputs)
        target = torch.tensor(np.array(make_views(mask,True,side)),dtype=torch.float32)/255
        area = F.avg_pool2d(target[None,None],side//7).flatten().numpy()
        for name,g in [('Input x Gradient',grads[0]),('Integrated Gradients',grads[1:].mean(0))]:
            attr = (x*g).sum(0).relu()
            patch = F.avg_pool2d(attr[None,None],side//7).flatten().detach().cpu().numpy()
            order = np.argsort(-patch,kind='stable')
            rows.append(dict(sample_idx=row.sample_idx,img_name=row.img_name,method=name,
                             zero_map=not patch.any(),coverage_top1=area[order[0]] if patch.any() else np.nan,
                             coverage_top5=area[order[:5]].sum() if patch.any() else np.nan,
                             random_top1=area.mean()))
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out/'grounded_errors.png',dpi=200,bbox_inches='tight')
    plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(out/'attribution_comparison.csv',index=False)
    print(df.groupby('method')[['coverage_top1','coverage_top5','random_top1','zero_map']].mean())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('root','images','out','weights'):
        p.add_argument('--'+arg,type=Path,required=arg!='weights')
    a=p.parse_args()
    run(a.root,a.images,a.out,a.weights)
