from pathlib import Path
import sys,subprocess,time
for model in ['medgemma','llava']:
    with open(model+'.log','a') as out,open(model+'.err','a') as err:
        print(time.ctime(),model,flush=True)
        subprocess.run([sys.executable,'-u','infer.py',model],stdout=out,stderr=err,check=True)
subprocess.run([sys.executable,'-W','ignore','rad_score.py'],check=True)
print(time.ctime(),'complete',flush=True)
