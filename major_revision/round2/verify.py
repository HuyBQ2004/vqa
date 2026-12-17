import urllib.request as u,zipfile,hashlib,io,json,subprocess,sys,tempfile
from pathlib import Path
sha='c20bab9330dbd82bb8f0370bf630af992c82cc56'
base='https://raw.githubusercontent.com/HuyBQ2004/vqa/'+sha+'/'
def read(path):return u.urlopen(base+path,timeout=120).read()
data=read('MedVQA_reproducibility.zip')
digest=hashlib.sha256(data).hexdigest()
assert digest==read('MedVQA_reproducibility.zip.sha256').decode().split()[0]=='e63036dc9243d02235bad2f65669afda1a9cc2a630f6b5fafe51594051d3832c'
z=zipfile.ZipFile(io.BytesIO(data))
lines=z.read('SHA256SUMS.txt').decode().splitlines()
assert len(lines)==98 and set(z.namelist())=={l[66:] for l in lines}|{'SHA256SUMS.txt'}
for l in lines:assert hashlib.sha256(z.read(l[66:])).hexdigest()==l[:64]
with tempfile.TemporaryDirectory() as folder:
    z.extractall(folder)
    script='major_revision/verify_primary.py'
    (Path(folder)/script).write_bytes(read(script))
    output=subprocess.check_output([sys.executable,script],cwd=folder,text=True)
    print(output)
    Path('verification.json').write_text(json.dumps(dict(commit=sha,digest=digest,passed=len(lines),verify_primary=output),indent=2))
