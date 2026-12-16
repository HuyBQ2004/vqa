from pathlib import Path
import zipfile,sys,subprocess,os,json,hashlib
import pandas as pd
D=Path(__file__).resolve().parent
tmp=Path(os.environ['TEMP'])/'vqa_pilot'
s=pd.read_csv(D/'slake_generator_predictions.csv',keep_default_na=False).query("split=='test'").drop_duplicates('img_name').head(4)
z=zipfile.ZipFile(sys.argv[1])
for i,row in enumerate(s.itertuples()):
    (tmp/f'{i}.jpg').write_bytes(z.read('Slake1.0/imgs/'+row.img_name))
print(s[['img_name','question','answer']].to_string(index=False),flush=True)
for name in sys.argv[2:]:
    model,proj=('cpumedgemma-1.5-4b-it-Q4_K_M.gguf','cpummproj-F16.gguf') if name=='medgemma' else ('llava.gguf','medical.gguf')
    rows=[]
    for i,row in enumerate(s.itertuples()):
        prompt='Answer the medical question with a short noun phrase only. '+row.question+'?'
        cmd=[str(tmp/'llama/llama-mtmd-cli.exe'),'-m',model,'--mmproj',proj,'--image',f'{i}.jpg','-p',prompt,'-n','20','--temp','0','--seed','2026','-t','4','-c','2048','-ngl','0']
        result=subprocess.run(cmd,cwd=tmp,capture_output=True,timeout=420)
        (tmp/f'{name}{i}.log').write_bytes(result.stderr)
        ans=result.stdout.decode('utf8',errors='replace').strip()
        print(i,result.returncode,ans,flush=True)
        result.check_returncode()
        rows.append(dict(model=model,image=row.img_name,prompt=prompt,raw=ans,reference=row.answer))
        pd.DataFrame(rows).to_csv(D/f'{name}_pilot.csv',index=False)
