"""Frozen BLIP QA checkpoint on the matched SLAKE identification cohort."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.optimize import minimize_scalar
from transformers import BertTokenizer, BlipForQuestionAnswering
from pathvqa import normalize, OUT
from nested import compare
sys.path.insert(0,str(OUT.parent))
from extended_audit import boxes_for, five_controls


def run(folder):
    torch.set_num_threads(3)
    model = BlipForQuestionAnswering.from_pretrained(folder/'blip').eval()
    tokenizer = BertTokenizer.from_pretrained(folder/'blip')
    cohort = pd.read_csv(OUT.parent/'extended_results/uncertainty_qa.csv')
    annotation = pd.read_csv(OUT.parent/'extended_results/resnet18_qa.csv')
    annotation = annotation.query("selector=='annotation' and cohort=='identification' and sigma==5")
    cohort = cohort[['split','sample_idx','img_name','reference']].merge(
        annotation[['split','sample_idx','img_name','question']],validate='one_to_one')
    first, labels, rows = [], [], []
    for row in cohort.itertuples():
        path = folder/'Slake1.0/imgs'/row.img_name
        im = Image.open(path).convert('RGB')
        mask = Image.new('L',im.size)
        regions = boxes_for(path,im.size)
        for label in row.reference.split(','):
            for box in regions[label.strip()]:
                ImageDraw.Draw(mask).rectangle(box,fill=255)
        size = (224,224)
        mask = np.asarray(mask.resize(size,Image.Resampling.NEAREST))>0
        control = five_controls(mask,2026+row.sample_idx)[0]
        assert mask.sum()==control.sum()
        rgb = np.asarray(im.resize(size,Image.Resampling.BICUBIC))/255.
        mean = rgb.mean((0,1))
        views = np.stack([rgb,np.where(mask[:,:,None],mean,rgb),np.where(control[:,:,None],mean,rgb)])
        views = (views - [.48145466,.4578275,.40821073])/[.26862954,.26130258,.27577711]
        x = torch.tensor(views,dtype=torch.float32).permute(0,3,1,2)
        prompt = tokenizer(row.question,return_tensors='pt')
        with torch.inference_mode():
            visual = model.vision_model(pixel_values=x,interpolate_pos_encoding=True).last_hidden_state
            q = model.text_encoder(input_ids=prompt.input_ids.repeat(3,1),
                                   attention_mask=prompt.attention_mask.repeat(3,1),
                                   encoder_hidden_states=visual).last_hidden_state
            bos = torch.tensor([[model.decoder_start_token_id]])
            ids = model.text_decoder.generate(input_ids=bos,encoder_hidden_states=q[:1],max_new_tokens=20,
                     do_sample=False,num_beams=1,eos_token_id=tokenizer.sep_token_id,pad_token_id=tokenizer.pad_token_id)
            z = model.text_decoder(input_ids=ids[:,:-1].repeat(3,1),encoder_hidden_states=q).logits.double()
            l = z.log_softmax(-1)
            first.append(z[0,0].float())
            labels.append(tokenizer(row.reference,add_special_tokens=False).input_ids[0])
            tokens = ids[0,1:]
            generated = tokenizer.decode(tokens,skip_special_tokens=True)
            best = l[0,0].exp().topk(2).values
            effects = (l[0].exp()*(l[0]-l[1:])).sum(-1).mean(-1)
            rows.append(dict(split=row.split,sample_idx=row.sample_idx,img_name=row.img_name,question=row.question,
                    answer=row.reference,generated=generated,correct=int(normalize(generated)==normalize(row.reference)),
                    confidence=float(best[0]),neg_entropy=float((l[0,0].exp()*l[0,0]).sum()),
                    prob_margin=float(best[0]-best[1]),seq_logp=float(l[0,torch.arange(len(tokens)),tokens].mean()),
                    mean=float(effects[0]-effects[1])))
    df = pd.DataFrame(rows)
    z = torch.stack(first)
    cal = torch.tensor((df.split=='validation').to_numpy())
    labels = torch.tensor(labels)
    t = np.exp(minimize_scalar(lambda t:torch.nn.functional.cross_entropy(z[cal]/np.exp(t),labels[cal]).item(),
                               method='bounded',bounds=(-4,4)).x)
    df['scaled_confidence'] = (z/t).softmax(-1).amax(1).numpy()
    df['temperature'] = t
    df.to_csv(OUT/'blip_predictions.csv',index=False)
    if df.groupby('split').correct.nunique().min() < 2:
        print(df.groupby('split').correct.agg(['size','sum']))
        print(df.generated.value_counts(dropna=False).head(5))
        return
    compare(df,['mean'],'blip',['seq_logp'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    run(parser.parse_args().data)

