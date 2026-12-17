import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'round2'))
from images import *
arc=zipfile.ZipFile(ROOT/'medvqa_audit_inputs.zip')
paths={'train':'adaptive_prior/oof/train_image_folds.csv','validation':'consistency_training/paired_validation_predictions.csv','test':'test_evaluation/slake_test_predictions.csv'}
frames={s:pd.read_csv(arc.open('medvqa/'+p),keep_default_na=False) for s,p in paths.items()}
if __name__=='__main__':
    rows=[]
    for split,df in frames.items():
        for name in df.img_name.unique():
            m=seg(name)
            code=set() if m is None else set(np.unique(m))
            rows.append([split,name,m is not None,70 in code,175 in code,245 in code,bool(code&{215,225}),150 in code,','.join(map(str,sorted(code)))])
    t=pd.DataFrame(rows,columns='split img_name mask liver liver_ca lung_ca lung kidney_ca ids'.split())
    assert len(t)==t.img_name.nunique()==642
    t.to_csv('mask_counts.csv',index=False)
    print(t.groupby('split').sum(numeric_only=True))
    print(t[t.liver_ca].groupby('split').liver.sum())
    print(t[t.lung_ca].groupby('split').lung.sum())
