"""Run from any working directory. Checks archived data without training or network access."""
import hashlib,json,zipfile,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
major=root/'major_revision'
def digest(b):return hashlib.sha256(b).hexdigest()
def check(lines,read):
    for line in lines:
        file=line[66:]
        if digest(read(file))!=line[:64]:raise RuntimeError('Digest mismatch '+file)
    return len(lines)
def verify():
    info={}
    z=root/'MedVQA_reproducibility.zip'
    assert digest(z.read_bytes())==(root/(z.name+'.sha256')).read_text().split()[0]
    with zipfile.ZipFile(z) as f:
        info['round1']=check(f.read('SHA256SUMS.txt').decode().splitlines(),f.read)
    for n in range(2,6):
        base=major/f'round{n}'
        info[base.name]=check((base/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines(),lambda name:(base/name).read_bytes())
    assert list(info.values())==[98,81,80,39,114]
    print(json.dumps(info),sum(info.values()),'archived entries verified',flush=True)
    for line in (root/'combined'/'index.tsv').read_text(encoding='utf8').splitlines()[1:]:
        for path in line.split('\t')[-1].split('|'):
            assert (root/path).is_file(),path
    for script in [major/'verify_primary.py',major/'round5'/'verify.py']:
        subprocess.run([sys.executable,'-W','ignore',script.name],cwd=script.parent,check=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    verify()
