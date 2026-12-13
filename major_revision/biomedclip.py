"""BiomedCLIP strong-baseline analysis using the archived answer head and embeddings."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from nested import OUT, compare
sys.path.insert(0,str(OUT.parent))
from extended_audit import AnswerHead


def run(root):
    features = torch.load(root/'biomedclip_embeddings.pt',weights_only=True)
    head = AnswerHead(len(features['answer2id']))
    state = torch.load(root/'consistency_training/ce_only_best.pt',weights_only=True,map_location='cpu')
    head.load_state_dict(state['model_state_dict'])
    head.eval()
    rows = pd.read_csv(OUT.parent/'extended_results/biomedclip_qa.csv')
    rows = rows.query("selector=='annotation' and cohort=='identification' and sigma==5").copy()
    blocks = []
    for split, frame in rows.groupby('split',sort=False):
        ids = frame.sample_idx.to_numpy()
        with torch.no_grad():
            z = head(features[split]['image'][ids],features[split]['text'][ids]).double()
        assert np.array_equal(z.argmax(1).numpy(),frame.pred_id.to_numpy())
        assert np.allclose(z.softmax(1).amax(1).numpy(),frame.confidence,atol=.002)
        blocks.append(z)
    z = torch.cat(blocks)
    rows = pd.concat([frame for _,frame in rows.groupby('split',sort=False)])
    cal = torch.tensor((rows.split=='validation').to_numpy())
    target = torch.tensor(rows.reference.map(features['answer2id']).to_numpy())
    temp = np.exp(minimize_scalar(lambda t:torch.nn.functional.cross_entropy(z[cal]/np.exp(t),target[cal]).item(),
                                  method='bounded',bounds=(-4,4)).x)
    p = z.softmax(1)
    top = p.topk(2).values
    rows['confidence'] = top[:,0].numpy()
    rows['neg_entropy'] = (p*z.log_softmax(1)).sum(1).numpy()
    rows['prob_margin'] = (top[:,0]-top[:,1]).numpy()
    rows['scaled_confidence'] = (z/temp).softmax(1).amax(1).numpy()
    rows['temperature'] = temp
    compare(rows,['delta_kl'],'biomedclip')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
