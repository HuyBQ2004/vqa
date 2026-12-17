from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pathvqa import *
import nested
nested.OUT=OUT=Path(__file__).resolve().parent
cache=Path(os.environ['TEMP'])/'vqa_round2'
data=Path(os.getenv('VQA_DATA',Path(os.environ['TEMP'])/'medvqa-revision'))
def frozen():
    p=cache/'features.pt'
    if p.exists():return
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    df,images=collect(data)
    assert df.equals(pd.read_csv(OUT.parent/'pathvqa_manifest.csv',keep_default_na=False))
    emb=encode(images,data/'resnet.pth')
    torch.save(dict(emb=emb,names=list(images)),p)
def refit(seed):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    # Restore the random stream consumed by the frozen encoder constructor.
    resnet18(weights=None)
    info=torch.load(cache/'features.pt',weights_only=True)
    df=pd.read_csv(OUT.parent/'pathvqa_manifest.csv',keep_default_na=False)
    images=dict.fromkeys(info['names'])
    emb=info['emb']
    dataset='seed'+str(seed)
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
    assert len(rows)==11838
    compare(rows,OPS,dataset,['seq_logp'])



if __name__=='__main__':
    frozen()
    for seed in (2027,2028):
        refit(seed)
