"""No default GPU action. CPU stages never import the GPU backend."""
import argparse, os, re, sys, fcntl
from study import (ROOT,LOCK,PANEL,CFG,MODELS,sha,digest,preflight,seed,check,load,freeze,
                   get_tokenizer,prompt,enc,dec,select,probe_seeds,arms)
import math

def code_id():
    return digest({p.name:sha(p) for p in sorted(ROOT.glob('*.py'))})

def file(out,c,m,stage):
    return out/'raw'/c['id']/(m+'_'+stage+'.json.gz')

def catalog(out):
    spec=load(out/'candidates.json.gz')
    check(digest(spec)==load(out/'seal.json')['candidates'],'selection seal')
    return spec

def select_all(out,tok,panel=PANEL):
    chosen={}
    used=set()
    for c in panel:
        batches={m:load(file(out,c,m,'explore')) for m in MODELS}
        case=select(c,batches,tok)
        chosen[c['id']]=case
        for m in MODELS:
            for stage,n in CFG['draws'].items():
                sd=[seed(m,c,stage,i) for i in range(n)]
                check(not used.intersection(sd) and len(set(sd))==n,'seed reuse')
                used.update(sd)
                if stage=='explore':
                    validate_rows(batches[m],sd,[],tok)
            for x,s in errors(case,m):
                for arm in arms(x,s):
                    sd=probe_seeds(m,c,x,s,arm)
                    check(not used.intersection(sd) and len(set(sd))==len(sd),'probe seeds')
                    used.update(sd)
    freeze(out/'candidates.json.gz',chosen)
    freeze(out/'seal.json',dict(candidates=digest(chosen),unique_seeds=len(used)))
    return len(used)

def errors(case,m):
    return [(x,s) for x in case['nodes'] for s in x['sources']
            if s['model']==m and s['block']=='incorrect']

def validate_rows(rows,seeds,forced,tok):
    check([r['seed'] for r in rows]==seeds,'wrong seeds')
    for r in rows:
        ids=r['ids']
        check(len(forced)<len(ids)<=CFG['max_tokens'] and len(r['logp'])==len(ids)-len(forced)
              and ids[:len(forced)]==forced and r['forced']==len(forced),'budget')
        check(all(math.isfinite(x) and x<=0 for x in r['logp']),'logp')
        check(CFG['eos'] not in ids[:-1] and r['stopped']==(ids[-1]==CFG['eos'])
              and (r['stopped'] or len(ids)==CFG['max_tokens']),'termination')
        check(dec(tok,ids[:-1] if r['stopped'] else ids)==r['text'],'decode')

def self_check(case,m,replays,explore):
    checks=[]
    for x in case['nodes']:
        r=replays[x['key']]
        for src in x['sources']:
            if src['model']!=m:
                continue
            row=explore[src['index']]
            a=src['token']
            k=len(x['u'])
            check(row['seed']==src['seed'] and row['ids'][:k+1]==x['u']+[a],'source alignment')
            ps=r['path']+[r['actions'][str(a)]['after']]
            check(len(ps)==k+1 and min(ps)>0,'own exclusion')
            ref=row['logp'][:k+1]
            err=max(abs(math.log(p)-v) for p,v in zip(ps,ref,strict=True))
            check(err<=CFG['log_tol'],'own probability drift')
            ld=r['actions'][str(a)]['log_occupancy']
            check(all((ld>=math.log(e))==(math.fsum(ref)>=math.log(e)) for e in CFG['thresholds']),
                  'source threshold flip')
            checks.append(dict(key=x['key'],max_log=err,reach_gap=abs(math.fsum(ref[:-1])-r['log_reach'])))
    return checks

def compare(r1,r2):
    check(r1.keys()==r2.keys(),'different repeated support')
    for k in r1:
        a,b=r1[k],r2[k]
        check(a['first_zero']==b['first_zero'],'repeat first_zero')
        for p,q in zip(a['path'],b['path'],strict=True):
            check((p==q==0) or (p>0 and q>0 and abs(math.log(p/q))<=CFG['log_tol']),'repeat history')
        for t,v in a['actions'].items():
            u=b['actions'][t]
            check(v['above']==u['above'] and v['excluded']==u['excluded'] and
                  (v['after']==u['after'] or abs(math.log(v['after']/u['after']))<=CFG['log_tol']),
                  'repeat action or threshold flip')

def draw(engine,tok,p,u,seeds):
    rows=[]
    for i in range(0,len(seeds),engine.batch):
        rows.extend(engine.generate(p,u,seeds[i:i+engine.batch]))
    validate_rows(rows,seeds,u,tok)
    return rows

def execute_case(engine,tok,out,c,m,stage,case=None):
    p=enc(tok,prompt(c))
    if stage in CFG['draws']:
        return draw(engine,tok,p,[],[seed(m,c,stage,i) for i in range(CFG['draws'][stage])])
    if stage=='replay':
        root,pre=engine.root(p)
        check(abs(math.fsum(t['after'] for t in root.values())-1)<1e-5,'root mass')
        check((root,pre)==engine.root(p),'root repeat')
        nodes=case['nodes']
        rep=engine.replay(p,nodes)
        compare(rep,engine.replay(p,nodes[::-1]))
        own=self_check(case,m,rep,load(file(out,c,m,'explore')))
        return dict(root=root,root_pre=pre,rep=rep,checks=own)
    check(stage=='probe','unknown stage')
    result={}
    for x,s in errors(case,m):
        result[x['key']]={label:draw(engine,tok,p,x['u']+tail,probe_seeds(m,c,x,s,label))
                          for label,tail in arms(x,s).items()}
    return result

def verify_saved(out,c,m,case,tok):
    data={k:load(file(out,c,m,k)) for k in (*CFG['draws'],'replay','probe')}
    for phase,n in CFG['draws'].items():
        validate_rows(data[phase],[seed(m,c,phase,i) for i in range(n)],[],tok)
    r=data['replay']
    check(self_check(case,m,r['rep'],data['explore'])==r['checks'],'own path audit')
    check(set(data['probe'])=={x['key'] for x,s in errors(case,m)},'probe list')
    for x,s in errors(case,m):
        for arm,tail in arms(x,s).items():
            validate_rows(data['probe'][x['key']][arm],probe_seeds(m,c,x,s,arm),x['u']+tail,tok)
    return data

def require(out,stage,models=MODELS):
    for m in models:
        manifest=load(out/(m+'_'+stage+'.sha.json'))
        check(manifest=={c['id']:sha(file(out,c,m,stage)) for c in PANEL},'incomplete or altered '+stage)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['verify','status','explore','select','replay','evaluate','probe','analyze'])
    parser.add_argument('--run',default='formal')
    parser.add_argument('--model',choices=MODELS)
    parser.add_argument('--execute-gpu',action='store_true')
    args=parser.parse_args()
    check(re.fullmatch('[a-zA-Z0-9_-]{1,48}',args.run),'run id')
    out=ROOT/'runs'/args.run
    stage,m=args.stage,args.model
    if stage=='status':
        print({k:sum(file(out,c,model,k).is_file() for model in MODELS for c in PANEL)
               for k in (*CFG['draws'],'replay','probe')})
        return
    if stage=='verify':
        print(preflight())
        return
    gpu=stage not in ('select','analyze')
    check(not gpu or (m and args.execute_gpu),'explicit GPU opt-in and model required')
    if gpu:
        check((ROOT/'checks'/'gpu_acceptance.json').is_file(),'pending independent GPU acceptance')
        acceptance=load(ROOT/'checks'/'gpu_acceptance.json')
        check(acceptance['code']==code_id() and acceptance['lock']==LOCK and acceptance['passed'] is True,
              'full-length engineering validation required')
        check(os.environ.get('CUDA_VISIBLE_DEVICES')==str(acceptance['devices'][m]) and
              re.fullmatch('[0-9]+',os.environ['CUDA_VISIBLE_DEVICES']),'device assignment')
        check(acceptance['batch']>=1 and acceptance['context']>=CFG['max_tokens']+256,'capacity')
        inputs=preflight()
        check(inputs==load(ROOT/'checks'/'inputs.json'),'input mismatch')
        out.mkdir(exist_ok=True,parents=True)
        freeze(out/'identity.json',dict(lock=LOCK,code=code_id(),inputs=inputs,acceptance=acceptance))
    identity=load(out/'identity.json')
    check(identity['code']==code_id() and identity['lock']==LOCK,'run identity mismatch')
    mutex=open(out/((m if gpu else 'cpu')+'.lock'),'a')
    fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tok=get_tokenizer()
    if stage!='explore':
        require(out,'explore')
    if stage=='select':
        print('frozen streams',select_all(out,tok))
        return
    candidates=catalog(out) if stage!='explore' else {}
    if stage in ('evaluate','probe','analyze'):
        require(out,'replay')
    if stage=='analyze':
        from report import analyze
        for b in ('A','B','probe'):
            require(out,b)
        analyze(out,candidates,tok)
        return
    from backend import open_engine
    engine=open_engine(m,tok,acceptance['batch'],acceptance['context'])
    for phase in (['A','B'] if stage=='evaluate' else [stage]):
        for i,c in enumerate(PANEL):
            path=file(out,c,m,phase)
            if not path.exists():
                freeze(path,execute_case(engine,tok,out,c,m,phase,candidates.get(c['id'])))
            if i%10==9:
                print(m,phase,i+1,flush=True)
        freeze(out/(m+'_'+phase+'.sha.json'),{c['id']:sha(file(out,c,m,phase)) for c in PANEL})

if __name__=='__main__':
    main()
