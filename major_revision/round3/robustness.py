from summarize import view,test,pd,np
rows=[]
for op in ['box','outline','square']:
    for kind in ['main','strict']:
        a=view(op,'focus').merge(view(op,kind),left_index=True,right_index=True,suffixes=('','_c'))
        assert (a.i==a.i_c).all() and (a.j!=a.j_c).all()
        for subset,t in [('all',a),('single_liver',a[a.label=='liver cancer'])]:
            if len(t)<2:continue
            y=t.delta-t.delta_c
            loo=[y[t.fold!=k].mean() for k in sorted(t.fold.unique())]
            rows.append(dict(operator=op,comparison=kind,subset=subset,**test(y.to_numpy()),fold_min=min(loo),fold_max=max(loo)))
a=view('outline','focus')
rows.append(dict(operator='outline',comparison='target_control',subset='single_liver',**test(a.delta[a.label=='liver cancer'].to_numpy())))
s=pd.DataFrame(rows)
s.to_csv('robustness.csv',index=False)
print(s.round(6).to_string(index=False))
