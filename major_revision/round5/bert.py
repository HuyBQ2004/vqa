from pairs import *
from models import base,bert
sys.path.insert(0,str(base/'pkg'))
import torch
torch.set_num_threads(2)
from bert_score import score
active={k:v for k,v in pairs.items() if all(t.strip() for t in v)};cand,ref=zip(*active.values())
print('encoding',len(cand),flush=True)
p,r,f=score(list(cand),list(ref),model_type=str(bert),num_layers=5,device='cpu',batch_size=12,idf=False,rescale_with_baseline=False,verbose=False)
pd.DataFrame(dict(key=list(pairs),bert=pd.Series(dict(zip(active,f.numpy()))).reindex(list(pairs),fill_value=0).to_numpy())).to_csv('bert.csv',index=False)
print('done',f.min(),f.max())

