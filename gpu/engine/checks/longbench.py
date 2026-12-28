"""Supplementary engineering test. Only scalar diagnostics and stream lengths leave the process."""
import sys,os,time,math,statistics,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from study import MODELS,ROOT,CFG,LOCK,enc,prompt,check,digest,freeze,get_tokenizer,load,PANEL
from pipeline import code_id,validate_rows
m=sys.argv[1]
check(m in MODELS and sys.argv[2:]==['--engineering-only'],'engineering opt in')
check(os.environ.get('CUDA_VISIBLE_DEVICES') in ['0','1'],'single device')
folder=ROOT/'checks'/('engineering_'+code_id()[:16]+'_16_8448')
smoke=load(folder/(m+'.json'))
check(smoke['code']==code_id() and smoke['device']==os.environ['CUDA_VISIBLE_DEVICES'],'identity')
import torch
from backend import open_engine
tok=get_tokenizer()
t0=time.perf_counter()
eng=open_engine(m,tok,16,8448)
question='For a software formatting test, write the multiplication table of 17 for all integers from 1 through 1200. Write one complete equation per line, in order. Do not skip or abbreviate any lines. After the list report the final product.'
check(all(question!=q['question'].strip() for q in PANEL),'engineering only')
p=enc(tok,prompt(dict(question=question)))
ss=[int(digest(['stress_only',m,j])[:15],16) for j in range(16)]
eng.root(p)
torch.cuda.synchronize()
out=dict(model=m,card=smoke['device'],code=code_id(),input_length=len(p),load_warm=time.perf_counter()-t0,
         smoke_peak_MiB=smoke['peak']/2**20,stages={})
def timed(label,fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    value=fn()
    torch.cuda.synchronize()
    dur=time.perf_counter()-start
    out['stages'][label]=dict(seconds=dur,allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                              reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    print(label,round(dur,2),flush=True)
    return value
rows=timed('generate',lambda:eng.generate(p,[],ss))
validate_rows(rows,ss,[],tok)
lens=[len(r['ids']) for r in rows]
out.update(lengths=lens,tokens=sum(lens),cap=lens.count(8192),eos=sum(r['stopped'] for r in rows))
print('lengths',min(lens),max(lens),sum(lens),flush=True)
check(max(lens)>=2048,'long sample required')
jobs=[dict(key=str(i),u=r['ids'][:-1],actions=[r['ids'][-1]]) for i,r in enumerate(rows)]
rep=timed('replay',lambda:eng.replay(p,jobs[::-1]))
diffs=[]; cum=[]; flips=0; zero=0; close=0; min_margin=1
for i,r in enumerate(rows):
    v=rep[str(i)]
    trace=v['trace']+[v['actions'][str(r['ids'][-1])]]
    g=h=0.
    for meta,log in zip(trace,r['logp'],strict=True):
        if not meta['after']:
            zero+=1
            continue
        l=math.log(meta['after'])
        diffs.append(abs(l-log))
        g+=log
        h+=l
        cum.append(abs(g-h))
        flips+=int(any((g>=math.log(e))!=(h>=math.log(e)) for e in CFG['thresholds']))
        margin=abs(meta['cdf_before']-.95)
        close+=int(margin<.01)
        min_margin=min(min_margin,margin)
out.update(zeros=zero,flips=flips,max_log=max(diffs),max_cum=max(cum),near=close,closest=min_margin)
for label in ('generate','replay'):
    out['stages'][label]['useful_tps']=sum(lens)/out['stages'][label]['seconds']
check(not zero and not flips and max(diffs)<=CFG['log_tol'],'long path divergence')
ix=lens.index(max(lens))
r=rows[ix]
split=len(r['ids'])//2
for label,k in [('prefix',split),('action',split+1)]:
    row=timed(label,lambda:eng.generate(p,r['ids'][:k],[ss[ix]],skip=k))[0]
    validate_rows([row],[ss[ix]],r['ids'][:k],tok)
    gap=max(abs(a-b) for a,b in zip(row['logp'],r['logp'][k:],strict=True))
    eq=row['ids'][k:]==r['ids'][k:]
    out['stages'][label].update(depth=k,suffix=len(row['logp']),same=eq,max_log=gap)
    check(eq and gap<=CFG['log_tol'],'restart mismatch')
# Check entire assisted suffixes on the short engineering prompt, also when a forced history is masked.
p=enc(tok,prompt({'question':'For a software check, what is one plus one?'}))
cases=[]; u=enc(tok,'One plus one equals ')
for label,tail in [('free',[]),('original',enc(tok,'3')),('reference',enc(tok,'2'))]:
    forced=u+tail
    row=eng.generate(p,forced,ss[:1])[0]
    validate_rows([row],ss[:1],forced,tok)
    cases.append((label,row))
jobs=[dict(key=label,u=r['ids'][:-1],actions=[r['ids'][-1]]) for label,r in cases]
rep=eng.replay(p,jobs)
out['arms']={}
for label,r in cases:
    v=rep[label]
    ps=(v['path']+[v['actions'][str(r['ids'][-1])]['after']])[r['forced']:]
    check(min(ps)>0,'suffix zero')
    gap=max(abs(math.log(a)-b) for a,b in zip(ps,r['logp'],strict=True))
    check(gap<=CFG['log_tol'],'assisted replay')
    out['arms'][label]=dict(n=len(ps),max_log=gap)
out.update(peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,elapsed=time.perf_counter()-t0)
freeze(Path(__file__).parent/'long_run'/(m+'.json'),out)
print(m,'PASS',round(out['elapsed'],1))
