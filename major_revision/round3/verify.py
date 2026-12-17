from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
for folder in (root.parent/'round2',root):
    lines=(folder/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    for line in lines:
        with open(folder/line[66:],'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=line[:64]:raise ValueError(line)
    print(folder.name,len(lines),'digests verified')
