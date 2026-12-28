import json
from pathlib import Path
def questions():
 panel=json.load(open('design/panel.json'))
 source=list(map(json.loads,Path('structured_100.jsonl').read_text().splitlines()))
 for i,(p,q) in enumerate(zip(panel,source,strict=True)):
  assert p['id']==q['id']
  ns=list(map(int,q['reference_output'].split(',')[:4]))
  assert len(ns)==len(p['animals'])==4 and len(set(a for a,n in p['animals']))==4
  assert sum(c*t for c,(a,t) in zip(ns,p['animals']))==int(p['reference_answer'])
  assert ns[0]==p['count']
  for j,(a,n) in enumerate(p['animals']):
   facts='; '.join(f'{b} (quantity {cnt})'for b,cnt in p['animals'])
   known=' '.join(f'One {b} has {ns[k]} legs.'for k,(b,cnt) in enumerate(p['animals'][:j]))
   intro='Animals in this problem: '+facts+'.\n'
   if known:intro+='Given: '+known+'\n'
   intro+=f'How many legs does one {a} have? Give the number per individual only. Do not multiply by the quantity or compute a total.\n'
   for mode,u,end in [('sentence',f'One {a} has ',' legs.'),('label',f'Legs per {a}: ','.')]:
    user=intro+'Reply with exactly the following line, replacing N with an integer. No explanation.\n'+u+'N'+end
    x='<｜begin▁of▁sentence｜><｜User｜>'+user+'<｜Assistant｜><think>\n\n</think>\n\n'
    yield dict(id=p['id'],slot=j+1,animal=a,n=n,mode=mode,x=x,u=u,end=end,gold=ns[j],given=known,stratum=p['stratum'])
if __name__=='__main__':
 rows=list(questions())
 assert len({r['x'] for r in rows})==len(rows)==800
 Path('questions.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n'for q in rows))
