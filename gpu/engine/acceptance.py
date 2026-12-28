"""Future engineering stage only. No execution or certification by default."""
import argparse, math, os, re
from study import (CFG,MODELS,ROOT,LOCK,enc,check,freeze,load,digest,preflight,prompt,get_tokenizer)
from pipeline import code_id,compare,validate_rows

def assess(info):
    check(info['lock']==LOCK and info['code']==code_id(),'stale test')
    check(info['batch']>=4 and info['context']>=CFG['max_tokens']+256,'capacity')
    check(info['eos'] and info['boundary'] and info['mixed'] and info['repeat'] and info['top_p'],
          'incomplete engineering coverage')
    check(set(info['arms'])=={'free','observed','benchmark'},'restore conditions')
    check(info['max_log']<=CFG['log_tol'] and info['exclusions']==0 and info['flip']==0,'replay check')

def combine(results):
    check(set(results)==set(MODELS),'need both models')
    for m,result in results.items():
        assess(result)
        check(result['model']==m,'wrong checkpoint')
    a,b=results.values()
    check((a['batch'],a['context'])==(b['batch'],b['context']),'incompatible capacities')
    return dict(code=code_id(),lock=LOCK,passed=True,batch=a['batch'],context=a['context'],
                devices={k:v['device'] for k,v in results.items()},checks=results)

def future_gpu_test(m,batch,context):
    check(re.fullmatch('[0-9]+',os.getenv('CUDA_VISIBLE_DEVICES','')),'choose exactly one card')
    check(batch>=4 and context>=CFG['max_tokens']+256,'test dimensions')
    check(preflight()==load(ROOT/'checks'/'inputs.json'),'inputs')
    from backend import open_engine
    import torch
    tok=get_tokenizer()
    eng=open_engine(m,tok,batch,context)
    # An engineering-only prompt and RNG domain, absent from the formal panel.
    p=enc(tok,prompt({'question':'For a software check, what is one plus one?'}))
    seeds=[int(digest(['engineering_only',m,i])[:15],16) for i in range(4)]
    rows=eng.generate(p,[],seeds)
    validate_rows(rows,seeds,[],tok)
    root,_=eng.root(p)
    nearest=min(abs(v['cdf_at']-.95) for v in root.values())
    check(max(v['cdf_at'] for v in root.values())>=.95-1e-6 and
          all(v['cdf_before']<.95 for v in root.values()),'nucleus cutoff')
    jobs=[]
    for i,r in enumerate(rows):
        check(len(r['ids'])>=2,'engineering output too short')
        jobs.append(dict(key=str(i),u=r['ids'][:-1],actions=[r['ids'][-1]]))
    rep=eng.replay(p,jobs)
    compare(rep,eng.replay(p,jobs[::-1]))
    gaps=[]
    cumulative=[]
    for i,row in enumerate(rows):
        item=rep[str(i)]
        values=item['path']+[item['actions'][str(row['ids'][-1])]['after']]
        check(min(values)>0,'self exclusion')
        gaps.extend(abs(math.log(v)-l) for v,l in zip(values,row['logp'],strict=True))
        a=math.fsum(row['logp'])
        b=math.fsum(map(math.log,values))
        cumulative.append(abs(a-b))
        check(all((a>=math.log(e))==(b>=math.log(e)) for e in CFG['thresholds']),'threshold flip')
    # Restart an autonomous suffix with identical uniforms, then use a supplied digit on an artificial history.
    r=rows[0]
    split=max(1,(len(r['ids'])-1)//2)
    for k in sorted({split,min(split+1,len(r['ids'])-1)}):
        row=eng.generate(p,r['ids'][:k],seeds[:1],skip=k)[0]
        check(row['ids']==r['ids'],'autonomous continuation mismatch')
        gaps.extend(abs(x-y) for x,y in zip(row['logp'],r['logp'][k:],strict=True))
    forced=enc(tok,'One plus one equals ')
    for arm,tail in [('free',[]),('observed',enc(tok,'3')),('benchmark',enc(tok,'2'))]:
        u=forced+tail
        given=eng.generate(p,u,seeds[:1])[0]
        validate_rows([given],seeds[:1],u,tok)
        t=given['ids'][len(u)]
        target=eng.replay(p,[dict(key='s',u=u,actions=[t])])['s']['actions'][str(t)]
        check(target['after']>0,arm+' restart zero')
        gaps.append(abs(math.log(target['after'])-given['logp'][0]))
    # Exercise the last admissible position even if all natural draws stop early.
    token=enc(tok,'1')[0]
    u=[token]*(CFG['max_tokens']-1)
    end=eng.generate(p,u,seeds[:1])[0]
    validate_rows([end],seeds[:1],u,tok)
    t=end['ids'][-1]
    item=eng.replay(p,[dict(key='last',u=u,actions=[t]),dict(key='root',u=[],actions=[rows[0]['ids'][0]])])
    gaps.append(abs(math.log(item['last']['actions'][str(t)]['after'])-end['logp'][0]))
    info=dict(lock=LOCK,code=code_id(),model=m,device=os.environ['CUDA_VISIBLE_DEVICES'],
              gpu=torch.cuda.get_device_name(),batch=batch,context=context,peak=torch.cuda.max_memory_allocated(),
              eos=any(x['stopped'] for x in rows),boundary=len(end['ids'])==CFG['max_tokens'],
              mixed=True,repeat=True,top_p=True,cdf_margin=nearest,arms=['free','observed','benchmark'],
              max_log=max(gaps),exclusions=0,flip=0,max_cumulative=max(cumulative))
    assess(info)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--model',choices=MODELS)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--context',type=int,default=8448)
    p.add_argument('--seal',action='store_true')
    args=p.parse_args()
    folder=ROOT/'checks'/('engineering_'+code_id()[:16]+f'_{args.batch}_{args.context}')
    if args.seal and not args.execute_gpu:
        result=combine({m:load(folder/(m+'.json')) for m in MODELS})
        freeze(ROOT/'checks'/'gpu_acceptance.json',result)
    elif args.execute_gpu and args.model and not args.seal:
        result=future_gpu_test(args.model,args.batch,args.context)
        freeze(folder/(args.model+'.json'),result)
    else:
        p.error('use --model with explicit GPU opt-in, or --seal after both tests')
    print(result)
