from pairs import *
s=(D.parent/'round2/mesh.py').read_text(encoding='utf-8-sig')
exec(s[:s.index('a=pd.read_csv')]+s[s.index('def norm'):s.index('terms=set')])
terms={norm(t) for pair in pairs.values() for t in pair}
exec(s[s.index('matches=defaultdict'):s.index("o['ref_id']")])
rows=[]
for key,(x,y) in pairs.items():
 u,v=tokens(x),tokens(y)
 e=int(u==v)
 a,b=code(x),code(y)
 rows.append(dict(key=key,exact=e,token=overlap(u,v) if u or v else e,mesh=int(e or bool(a and a==b)),mapped=int(bool(a and b))))
pd.DataFrame(rows).to_csv('lex.csv',index=False)
