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
    import json
    manifest=pd.read_csv('cohort.csv',keep_default_na=False)
    net.eval()
    with torch.no_grad():
        for key in manifest.img_name.drop_duplicates():
            ids=np.flatnonzero(df.img_name==key)
            js=manifest.index[manifest.img_name==key].tolist()
            assert df.iloc[ids].question.tolist()==manifest.loc[js].question.tolist()
            img=Image.open(cache/(key+'.png')).convert('RGB')
            w,h=img.size
            grad=np.hypot(*np.gradient(np.asarray(img.convert('L'),float)))
            tiles=[grad[y:y+h//2,x:x+w//2].mean() for y in [0,h-h//2] for x in [0,w-w//2]]
            target=int(np.argmax(tiles))
            visual=emb[ix[ids],:,0]
            hidden,_=net.start(visual,q[ids])
            token=torch.ones(len(ids),1,dtype=torch.long)
            logits=[];emitted=[]
            for step in range(12):
                z,hidden=net.decode(token,hidden)
                token=z[:,:,2:].argmax(-1)+2
                logits.append(z[:,:,2:])
                emitted.append(token)
            pred=torch.cat(emitted,1)
            prefix=torch.cat([torch.ones_like(pred[:,:1]),pred[:,:-1]],1)
            mask=(prefix==2).cumsum(1)==0
            lp=torch.cat(logits,1).double().log_softmax(-1)
            first.append(lp[:,0].numpy())
            labels.extend((tokens[ids,1]-2).tolist())
            rec=[]
            for n,j in enumerate(js):
                arr=pred[n,:int(mask[n].sum())].tolist()
                ans=' '.join(words[x] for x in arr if x!=2)
                p=lp[n,0].exp()
                best=p.topk(2).values
                rec.append(dict(j=j,answer=ans,tile=target,tokens=arr,confidence=float(best[0]),neg_entropy=float(p@lp[n,0]),prob_margin=float(best[0]-best[1]),seq_logp=float(lp[n].max(-1).values[mask[n]].mean())))
            Path('matched_'+key[:8]+'_original.json').write_text(json.dumps(rec,indent=1))
            for name,tile in [('target',target),('control',3-target)]:
                view=visual.clone()
                view[:,tile]=emb[ix[ids],tile,1]
                z,_=net.decode(prefix,net.start(view,q[ids])[0])
                kl=(lp.exp()*(lp-z[:,:,2:].double().log_softmax(-1))).sum(-1)
                kl=((kl*mask).sum(1)/mask.sum(1)).tolist()
                Path('matched_'+key[:8]+'_'+name+'.json').write_text(json.dumps([dict(j=j,kl=v) for j,v in zip(js,kl)],indent=1))
    np.savez_compressed('matched_first.npz',z=np.concatenate(first),labels=labels)
if __name__=='__main__':
    first=[];labels=[]
    frozen()
    refit(2026)
