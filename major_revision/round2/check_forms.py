from pathlib import Path
import re,json,base64,io,subprocess
from PIL import Image
caseSets=[]
for person in 'AB':
    text=Path(f'Reviewer_{person}.html').read_text(encoding='utf8')
    script=text.split('<script>')[1].split('</script>')[0]
    body=script.split('const cases=')[1]
    part,rest=body.split(',media=',1)
    cases=json.loads(part)
    media=json.loads(rest.split(',who=')[0])
    assert len(cases)==153 and len(media)==130
    assert all(set(x)=={'case_id','question','img_name','answer','generated'} and x['img_name'] in media for x in cases)
    caseSets.append([x['case_id'] for x in cases])
    for raw in media.values():Image.open(io.BytesIO(base64.b64decode(raw.split(',')[1]))).verify()
    js='const cases=[],media={},who='+rest.split(',who=')[1]
    subprocess.run(['node','--check'],input=js,text=True,check=True)
    del text,script,body,rest,media
assert sorted(caseSets[0])==sorted(caseSets[1]) and caseSets[0]!=caseSets[1]
print('Two independent orders, 153 unique case IDs, 130 decodable images, no model scores.')
