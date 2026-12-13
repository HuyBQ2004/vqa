"""Run from the project root: python major_revision/pathvqa.py DATA_DIR"""
import argparse
import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from nested import compare

OUT = Path(__file__).resolve().parent
OPS = ['mean', 'blur2', 'blur5']


def normalize(text):
    return ' '.join(re.findall(r"[a-z0-9]+", text.lower()))


def collect(folder):
    rows, images, owners, byte_keys = [], {}, {}, {}
    for split in ['train', 'validation', 'test']:
        files = sorted(folder.glob(split + '-*.parquet'))
        if split == 'train':
            files = files[:1]
        assert len(files) == (1 if split == 'train' else 3)
        for path in files:
            for row in pd.read_parquet(path).itertuples():
                data = row.image['bytes']
                encoded = hashlib.sha256(data).digest()
                if encoded not in byte_keys:
                    im = Image.open(io.BytesIO(data)).convert('RGB')
                    byte_keys[encoded] = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                key = byte_keys[encoded]
                if owners.setdefault(key, split) != split:
                    continue
                images.setdefault(key, data)
                rows.append((key, split, normalize(row.question), normalize(row.answer)))
    df = pd.DataFrame(rows, columns=['img_name', 'split', 'question', 'answer']).drop_duplicates()
    return df.reset_index(drop=True), images


def encode(images, weights):
    net = resnet18(weights=None)
    net.load_state_dict(torch.load(weights, weights_only=True))
    net.fc = nn.Identity()
    net.eval()
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    cache, batch = [], []
    def flush():
        arr = np.stack(batch)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            cache.append(F.normalize(net((tensor - mean) / std), dim=-1))
        batch.clear()
    for data in images.values():
        im = Image.open(io.BytesIO(data)).convert('RGB').resize((128,128), Image.Resampling.BILINEAR)
        fill = tuple(np.asarray(im).mean(axis=(0,1)).round().astype(int))
        for x,y in [(0,0),(64,0),(0,64),(64,64)]:
            crop = im.crop((x,y,x+64,y+64))
            for view in [crop, Image.new('RGB',crop.size,fill), crop.filter(ImageFilter.GaussianBlur(2)), crop.filter(ImageFilter.GaussianBlur(5))]:
                batch.append(np.asarray(view))
        if len(batch) >= 128:
            flush()
    if batch:
        flush()
    return torch.cat(cache).reshape(-1,4,4,512)


class Generator(nn.Module):
    def __init__(self, questions, vocab):
        super().__init__()
        self.q = nn.Linear(questions,128)
        self.image = nn.Linear(512,128)
        self.context = nn.Linear(256,128)
        self.emb = nn.Embedding(vocab,64)
        self.gru = nn.GRU(64,128,batch_first=True)
        self.out = nn.Linear(128,vocab)

    def start(self, v, q):
        q = self.q(q).tanh()
        tiles = self.image(v).tanh()
        att = (tiles*q[:,None]).sum(-1).softmax(-1)
        pooled = (att[:,:,None]*tiles).sum(1)
        return self.context(torch.cat([pooled,q],-1)).tanh()[None], att.argmax(1)

    def decode(self, ids, hidden):
        seq, hidden = self.gru(self.emb(ids),hidden)
        return self.out(seq), hidden


def collect_slake(folder):
    embedded = torch.load(folder/'medvqa/biomedclip_embeddings.pt', weights_only=True)
    manifests = {'train':'adaptive_prior/oof/train_image_folds.csv',
                 'validation':'consistency_training/paired_validation_predictions.csv',
                 'test':'test_evaluation/slake_test_predictions.csv'}
    matched = pd.read_csv(OUT.parent/'extended_results/uncertainty_qa.csv')
    frames = []
    for split, name in manifests.items():
        frame = pd.read_csv(folder/'medvqa'/name,keep_default_na=False)
        frame['answer'] = embedded[split]['answers']
        if split != 'train':
            frame = frame.iloc[matched.loc[matched.split==split,'sample_idx'].to_numpy()]
        frame = frame[['img_name','question','answer']].copy()
        frame['question'] = frame.question.map(normalize)
        frame['answer'] = frame.answer.map(normalize)
        frame['split'] = split
        frames.append(frame)
    df = pd.concat(frames,ignore_index=True)
    images = {name:(folder/'Slake1.0/imgs'/name).read_bytes() for name in df.img_name.unique()}
    assert df.groupby('img_name').split.nunique().max()==1
    return df, images


def run(folder, dataset):
    torch.set_num_threads(3)
    torch.manual_seed(2026)
    df, images = collect_slake(folder) if dataset=="slake_generator" else collect(folder)
    emb = encode(images,folder/'resnet.pth')
    ix = torch.tensor(pd.Index(images.keys()).get_indexer(df.img_name))
    train = np.flatnonzero(df.split=='train')
    tf = TfidfVectorizer(ngram_range=(1,2),min_df=2).fit(df.question.iloc[train])
    q = torch.from_numpy(tf.transform(df.question).toarray()).float()
    words = ['<pad>','<bos>','<eos>','<unk>'] + sorted(set(' '.join(df.answer.iloc[train]).split()))
    vocab = {word:i for i,word in enumerate(words)}
    sequences = [[1]+[vocab.get(w,3) for w in s.split()]+[2] for s in df.answer]
    tokens = nn.utils.rnn.pad_sequence([torch.tensor(s) for s in sequences],batch_first=True)
    net = Generator(q.shape[1],len(words))
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    for epoch in range(30):
        for ids in torch.randperm(len(train)).split(64):
            ids = train[ids.numpy()]
            target = tokens[ids]
            target = target[:,:int((target!=0).sum(1).max())]
            hidden,_ = net.start(emb[ix[ids],:,0],q[ids])
            logits,_ = net.decode(target[:,:-1],hidden)
            loss = F.cross_entropy(logits.flatten(0,1),target[:,1:].flatten(),ignore_index=0)
            opt.zero_grad()
            loss.backward()
            opt.step()
    records, first_logits, first_labels = [], [], []
    net.eval()
    with torch.no_grad():
        for ids in np.array_split(np.flatnonzero(df.split!='train'), max(1,int((df.split!='train').sum()/64))):
            visual = emb[ix[ids],:,0]
            hidden, target = net.start(visual,q[ids])
            logits, emitted = [], []
            token = torch.ones(len(ids),1,dtype=torch.long)
            for step in range(20):
                z,hidden = net.decode(token,hidden)
                z[:,:, [0,1]] = -torch.inf
                logits.append(z)
                token = z.argmax(-1)
                emitted.append(token)
            pred = torch.cat(emitted,1)
            prefix = torch.cat([torch.ones_like(pred[:,:1]),pred[:,:-1]],1)
            mask = (prefix==2).cumsum(1)==0
            original = torch.cat(logits,1)[:,:,2:].log_softmax(-1)
            first_logits.append(original[:,0])
            first_labels.extend(tokens[ids,1].tolist())
            p = original[:,0].exp()
            best = p.topk(2).values
            row = df.iloc[ids].copy()
            row['generated'] = [' '.join(words[i] for i in seq[:seq.index(2) if 2 in seq else len(seq)]) for seq in pred.tolist()]
            row['correct'] = (row.generated==row.answer).astype(int)
            row['confidence'] = best[:,0].numpy()
            row['neg_entropy'] = (p*original[:,0]).sum(1).numpy()
            row['prob_margin'] = (best[:,0]-best[:,1]).numpy()
            row['seq_logp'] = ((original.max(-1).values*mask).sum(1)/mask.sum(1)).numpy()
            row['target_tile'] = target.numpy()
            for op, name in enumerate(OPS,1):
                effects = []
                for tile in [target,3-target]:
                    view = visual.clone()
                    view[torch.arange(len(ids)),tile] = emb[ix[ids],tile,op]
                    edited,_ = net.decode(prefix,net.start(view,q[ids])[0])
                    kl = (original.exp()*(original-edited[:,:,2:].log_softmax(-1))).sum(-1)
                    effects.append((kl*mask).sum(1)/mask.sum(1))
                row[name] = (effects[0]-effects[1]).numpy()
            records.append(row)
    rows = pd.concat(records,ignore_index=True)
    z = torch.cat(first_logits)
    labels = torch.tensor(first_labels)-2
    cal = torch.tensor((rows.split=='validation').to_numpy()) & (labels!=1)
    temp = np.exp(minimize_scalar(lambda t:F.cross_entropy(z[cal]/np.exp(t),labels[cal]).item(),
                                  method='bounded',bounds=(-4,4)).x)
    rows['scaled_confidence'] = (z/temp).softmax(-1).amax(1).numpy()
    rows['temperature'] = temp
    print(df.groupby('split').agg(qa=('answer','size'),images=('img_name','nunique')))
    df.to_csv(OUT/(dataset+'_manifest.csv'),index=False)
    compare(rows,OPS,dataset,['seq_logp'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--dataset',choices=['pathvqa','slake_generator'],default='pathvqa')
    args = parser.parse_args()
    run(args.data,args.dataset)

