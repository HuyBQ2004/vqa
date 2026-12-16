import re,csv
def normalized(s):
    return ' '.join(re.findall('[a-z0-9]+',s.lower()))
def read(file):
    with open(file,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
m=read('medgemma_pilot.csv')
l=read('llava_pilot.csv')
g=[x for x in read('slake_generator_predictions.csv') if x['split']=='test']
assert len(l)==len(m)==4
out=[]
for a,b in zip(m,l):
    assert a['image']==b['image'] and a['reference']==b['reference'] and a['prompt']==b['prompt']
    c=next(x for x in g if x['img_name']==a['image'])
    assert c['answer']==a['reference'] and a['prompt'].endswith(c['question']+'?')
    row=dict(image=a['image'],question=c['question'],answer=c['answer'],GRU=c['generated'],MedGemma=a['raw'],LLaVA=b['raw'])
    for key in ['GRU','MedGemma','LLaVA']:row[key+'_correct']=int(normalized(row[key])==normalized(row['answer']))
    out.append(row)
with open('pilot_scored.csv','w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
print({k:sum(x[k+'_correct'] for x in out) for k in ['GRU','MedGemma','LLaVA']})
