from pathlib import Path
import math,time,sys,os,json,gzip
from importlib.metadata import version
import torch
from tokenizers import Tokenizer
from reasoning_gym.arithmetic.leg_counting import ANIMALS
from backend import open_engine
from study import CFG,MODELDIR,enc,dec,sha,digest,load
from prompts import questions
from rules import N,CAP,FORM
m,half=sys.argv[1:]
tag=m+half
assert m in ('base','prorl') and half in ('0','1')
assert load(MODELDIR/'revisions.json')==CFG['models']
for f,h in CFG['artifacts'][m].items():assert sha(MODELDIR/m/f)==h
sw={k:(torch.__version__ if k=='torch' else version(k))for k in CFG['software']}
assert sw==CFG['software']
T,U=[Tokenizer.from_file(str(MODELDIR/t/'tokenizer.json'))for t in ('base','prorl')]
assert T.get_vocab()==U.get_vocab()
digits=list(range(15,25))
assert [enc(T,str(i))for i in range(10)]==[[i]for i in digits]
Q=list(map(json.loads,open('questions.jsonl')))
assert Q==list(questions())
Q=[q for q in Q if q['mode']=='sentence']
assert len(Q)==400 and CFG['temperature']==.6 and CFG['top_p']==.95
items=[]
for q in Q:
 x=enc(T,q['x']);h=enc(T,q['u'][:-1])
 assert x==enc(U,q['x']) and x[0]==CFG['bos'] and CFG['eos']not in x and len(x)<300
 assert q['gold']==ANIMALS[q['animal']]
 paths={}
 for f,s in FORM.items():
  st=q['u'][:-1]+s
  a=enc(T,st)
  assert a[:len(h)]==h and dec(T,a)==st and a==enc(U,st)
  for n in range(15):
   full=q['x']+st+str(n)
   assert enc(T,full)==enc(U,full)==x+a+[digits[int(c)]for c in str(n)]
  paths[f]=a
 assert len(set(tuple(v)for v in paths.values()))==5
 items.append((x,h,paths))
print('checked',tag,sw,items[0][1:])
CFG['max_tokens']=CAP
torch.manual_seed(296378)
eng=open_engine(m,T,16,448)
seal=sha('frozen.sha256')
Path(tag+'.meta.json').write_text(json.dumps(dict(tag=tag,seal=seal,sw=sw,ids=digest(items),gpu=torch.cuda.get_device_name(),models=CFG['models'],eos=CFG['eos']),indent=2))
@torch.inference_mode()
def replay(x,paths):
 p=list(paths.values())
 t={}
 dist=eng.begin(x)
 for j in range(max(map(len,p))+1):
  order,w,_,pre,_=dist
  F=torch.empty_like(w[:5]).scatter_(1,order[:5],w[:5])
  G=torch.empty_like(pre[:5]).scatter_(1,order[:5],pre[:5])
  keep=F>0
  keep[:,15:25]=True
  tokens=[a[j] if len(a)>j else 15 for a in p]
  for i,k in enumerate(tokens):keep[i,k]=True
  ii,jj=keep.nonzero(as_tuple=True)
  scores=torch.stack((ii.float(),jj.float(),F[ii,jj],G[ii,jj]),1).tolist()
  vals=[{}for _ in p]
  for i,k,f,g in scores:vals[int(i)][str(int(k))]=[f,g]
  for i,a in enumerate(p):
   if len(a)<j:continue
   history=tuple(a[:j])
   node=t.setdefault(history,{})
   for k,v in vals[i].items():
    if k in node:assert abs(node[k][0]-v[0])<1e-6
    node[k]=v
  if j<max(map(len,p)):dist=eng.advance(torch.tensor(tokens+[15]*11,dtype=torch.long,device='cuda')[:,None])
 for node in t.values():assert abs(sum(v[0]for v in node.values())-1)<1e-5
 return t
start=time.time()
with gzip.open(tag+'.jsonl.gz','xt',compresslevel=2)as f:
 for i in range(int(half),400,2):
  q=Q[i];x,h,paths=items[i]
  t=replay(x,paths)
  draws=[];err=0.
  for batch in range(N//16):
   seeds=[int(digest(['fb2',m,q['id'],q['slot'],batch,l])[:15],16)for l in range(16)]
   ds=eng.generate(x,[],seeds)
   for d in ds:
    for k,lp in enumerate(d['logp']):
     hist=tuple(d['ids'][:k])
     if hist not in t:break
     err=max(err,abs(math.log(t[hist][str(d['ids'][k])][0])-lp))
   draws+=ds
  assert err<1e-5
  f.write(json.dumps(dict(i=i,x=x,h=h,paths=paths,trace=list(t.items()),draws=draws,err=err),separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
  if i//2 in (0,4) or (i//2+1)%20==0:print(tag,i//2+1,round(time.time()-start,1),flush=True)
print('DONE',tag,sha(tag+'.jsonl.gz'))
