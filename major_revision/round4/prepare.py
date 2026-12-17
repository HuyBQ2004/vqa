from cohort import *
fetch()
d=data()
a=d[d.split=='test'].copy()
assert a.image_id.nunique()==59
order=sorted(set(a.image_id),key=lambda k:hashlib.sha256(('RAD4|'+k).encode()).digest())
cache=folder/'rgb'
cache.mkdir(exist_ok=True)
for k,g in a.groupby('image_id'):
 im=rgb(g.image.iloc[0])
 im.save(cache/(k+'.png'))
a['order']=a.image_id.map(order.index)
a['row']=a.index
a=a.sort_values(['order','row'])
a.drop(columns=['image','answer']).to_csv('inputs.csv',index=False)
a[['row','answer']].to_csv('references.csv',index=False)
print(a[a.order<12].shape)
