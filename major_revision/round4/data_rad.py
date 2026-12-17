from pathlib import Path
import os,hashlib,urllib.request,ast
p=Path(__file__).resolve().parents[2]
F=ast.literal_eval((p/'vqarad_followup.py').read_text().split("FILES=")[1].split("def run")[0].strip())
folder=Path(os.getenv("RAD_DATA",Path(os.environ["TEMP"])/"medvqa-rad"))
folder.mkdir(exist_ok=True,parents=True)
def fetch():
 for n,h in F.items():
    f=folder/n
    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
        urllib.request.urlretrieve("https://huggingface.co/datasets/flaviagiammarino/vqa-rad/resolve/main/data/"+n,f)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    print(n,h,flush=True)
if __name__=="__main__":fetch()
