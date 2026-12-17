from plan import *
def select():
    plan=pd.read_csv(D/'plan.csv')
    g=pd.read_csv(D.parent/'pathvqa_predictions.csv',usecols=['split','img_name','question','target_tile'],keep_default_na=False)
    items=[]
    for x in plan.itertuples():
        subset=g[(g.img_name==x.img_name)&g.target_tile.isin([x.tile,3-x.tile])]
        inds=sorted(subset.index,key=lambda j:(j!=x.row,h(x.img_name+'|'+g.question[j])))
        for j in inds[:4]:
            items.append(dict(split=x.split,order=x.order,img_name=x.img_name,row=j,question=g.question[j],tile=g.target_tile[j],pilot=x.order<(4 if x.split=='validation' else 6)))
    data=pd.DataFrame(items)
    data.to_csv(D/'questions.csv',index=False)
    print(data.groupby(['pilot','split']).size())
if __name__=='__main__':select()
