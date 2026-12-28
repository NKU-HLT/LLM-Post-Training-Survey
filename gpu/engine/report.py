"""Compact server-side analysis, also used by the CPU synthetic integration test."""
from collections import Counter
from functools import lru_cache
import math,base64
import numpy as np
from study import (CFG,PANEL,MODELS,LOCK,check,digest,score,detect,freeze,select,load,dec)
from pipeline import verify_saved,errors

@lru_cache(None)
def interval(k,n,alpha=.05):
    """Clopper-Pearson via finite binomial tail, for n <= 32."""
    def lower(j):
        if not j:
            return 0.
        a,b=0.,1.
        for _ in range(60):
            p=(a+b)/2
            tail=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(j,n+1))
            if tail<alpha/2:
                a=p
            else:
                b=p
        return (a+b)/2
    return [lower(k),1-lower(n-k)]

def passk(k,n,c):
    return 1-math.comb(n-c,k)/math.comb(n,k)

def mean(x):
    return math.fsum(x)/len(x) if len(x) else None

def stats(k,n):
    return dict(success=k,n=n,rate=k/n,ci=interval(k,n))

def brief(x):
    v=np.asarray(x,dtype=float)
    vals=v[np.isfinite(v)]
    return dict(ci=np.quantile(vals,[.025,.975]).tolist() if vals.size else None,
                undefined=1-vals.size/len(v))

def fixed(avg,var):
    se=math.sqrt(max(var,0))
    return dict(mean=avg,se=se,normal95=[avg-1.96*se,avg+1.96*se])

def weights(panel,reps):
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    idx=np.empty((reps,len(panel)),dtype=int)
    for group in sorted(set(c['stratum'] for c in panel)):
        cols=[i for i,c in enumerate(panel) if c['stratum']==group]
        idx[:,cols]=rng.choice(cols,size=(reps,len(cols)))
    return idx,np.stack([np.bincount(row,minlength=len(panel)) for row in idx]).astype(float)

def group_mean(x,w):
    x=np.asarray(x,float)
    valid=np.isfinite(x)
    if not valid.any():
        return dict(n=0,mean=None,bootstrap=None)
    den=w[:,valid].sum(axis=1)
    num=w[:,valid]@x[valid]
    return dict(n=int(valid.sum()),mean=float(x[valid].mean()),
                bootstrap=brief(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)))

def audit_item(audit,c,m,r,phase,i,sc,block):
    key=digest([CFG['audit_seed'],c['id'],m,phase,i])
    mismatch=len({sc['ok'],sc['loose'],sc['strict']})!=1 or sc['conflict']
    # Keep only the bottom hashes per audit stratum. Never export these texts.
    categories=['dispute' if mismatch else 'agreement']
    if phase in ('A','B'):
        categories.append('recognition')
    for cat in categories:
        name=(cat,m,block)
        pool=audit.setdefault(name,{})
        if cat!='dispute' and len(pool)>=20 and key>max(pool):
            continue
        txt=r['text']
        if cat=='recognition':
            txt=txt.split('</think>',1)[0] if '</think>' in txt else txt.rsplit('\\boxed',1)[0]
        pool[key]=(dict(code=key,task='count' if cat=='recognition' else 'answer',
                        question=c['question'],text=txt),dict(model=m,id=c['id'],phase=phase,index=i,block=block,category=cat))
        if cat!='dispute' and len(pool)>20:
            del pool[max(pool)]

def answer(c,m,data,audit):
    rows=[]
    for phase in ('A','B'):
        for i,r in enumerate(data[phase]):
            sc=score(r['text'],r['stopped'],c['reference_answer'])
            hit=detect(c,r['text'])
            audit_item(audit,c,m,r,phase,i,sc,hit['block'])
            rows.append(dict(phase=phase,length=len(r['ids']),block=hit['block'],changed=hit['changed'],**sc))
    n=len(rows)
    k=sum(x['ok'] for x in rows)
    blocks={}
    for b in ('correct','incorrect','other'):
        sub=[x for x in rows if x['block']==b]
        z=sum(x['ok'] for x in sub)
        blocks[b]=dict(visits=len(sub),success=z,phi=len(sub)/n,m=z/n,psi=z/len(sub) if sub else None)
    check(abs(sum(x['m'] for x in blocks.values())-k/n)<1e-10,'block identity')
    return dict(**stats(k,n),pass8=passk(8,n,k),pass16=passk(16,n,k),
                A=sum(x['ok'] for x in rows if x['phase']=='A'),B=sum(x['ok'] for x in rows if x['phase']=='B'),
                blocks=blocks,lengths=[x['length'] for x in rows],
                **{k:mean([x[k] for x in rows]) for k in ['strict','loose','parsed','truncated','conflict','changed']})

def decompose(a,b):
    measures={}
    for key,x in a.items():
        y=b[key]
        dm=y['m']-x['m']
        reach=quality=None
        if None not in (x['psi'],y['psi']):
            reach=(y['phi']-x['phi'])*(x['psi']+y['psi'])/2
            quality=(y['psi']-x['psi'])*(x['phi']+y['phi'])/2
            check(abs(dm-reach-quality)<1e-10,'decomposition')
        measures[key]=dict(delta=dm,reach=reach,quality=quality)
    return measures,.5*sum(abs(a[k]['phi']-b[k]['phi']) for k in a)

def intervention(c,m,case,data,audit,tok):
    selected=errors(case,m)
    if not selected:
        return None
    check(len(selected)==1,'multiple interventions')
    x,s=selected[0]
    rep=data['replay']['rep'][x['key']]
    obs=rep['actions'][str(s['token'])]
    rule=rep['actions'][str(x['rule'])]
    check(rep['reachable'] and obs['after']>0,'ineligible source')
    r=math.exp(rep['log_reach'])
    rates={}
    for label,rows in data['probe'][x['key']].items():
        outcomes=[]
        for i,row in enumerate(rows):
            sc=score(row['text'],row['stopped'],c['reference_answer'])
            h=detect(c,row['text'])
            audit_item(audit,c,m,row,'probe_'+label,i,sc,h['block'])
            outcomes.append((sc['ok'],h['changed'],dec(tok,row['ids'][row['forced']:])[:1].isdigit()))
        rates[label]=dict(**stats(sum(v[0] for v in outcomes),len(rows)),
                          changed=sum(v[1] for v in outcomes),
                          extends_digit=sum(v[2] for v in outcomes) if label!='free' else None)
    def diff(a,b,scale):
        ra,rb=rates[a],rates[b]
        return fixed(scale*(ra['rate']-rb['rate']),scale**2*sum(t['rate']*(1-t['rate'])/(t['n']-1) for t in (ra,rb)))
    return dict(id=c['id'],model=m,key=x['key'],log_R=rep['log_reach'],P_m=obs['after'],
                benchmark_assisted=rule['excluded'],rates=rates,
                local=diff('benchmark','observed',1),arrival=diff('benchmark','free',r),
                replace=diff('benchmark','observed',r*obs['after']))

def edge_rows(c,i,case,data):
    pre={m:np.frombuffer(base64.b64decode(d['replay']['root_pre']),dtype='<f4') for m,d in data.items()}
    nodes=[dict(key='root',u=[],actions=sorted({int(k) for d in data.values() for k in d['replay']['root']}))]+case['nodes']
    for x in nodes:
        u=x['u']
        k=len(u)
        for t in x['actions']:
            line=dict(id=c['id'],index=i,key=x['key'],depth=k,token=t,reference=x.get('rule')==t)
            for m,d in data.items():
                rep=d['replay']
                if k:
                    node=rep['rep'][x['key']]
                    first=node['first_zero']
                    lr=node['log_reach']
                    a=node['actions'][str(t)]
                    ld=a['log_occupancy']
                else:
                    first=None
                    lr=0.
                    a=rep['root'].get(str(t),dict(after=0.,before=float(pre[m][t]),excluded=True))
                    ld=math.log(a['after']) if a['after'] else None
                visits=[r for phase in ['A','B'] for r in d[phase] if len(r['ids'])>k and r['ids'][:k]==u]
                hits=[r for r in visits if r['ids'][k]==t]
                check(not (visits and lr is None or hits and ld is None),'visited but excluded')
                gap=max((abs(math.fsum(r['logp'][:k+1])-ld) for r in hits),default=0)
                check(all(abs(math.log(a['after'])-r['logp'][k])<=CFG['log_tol'] for r in hits),'eval drift')
                if hits:
                    check(all((math.fsum(r['logp'][:k+1])>=math.log(e))==(ld>=math.log(e))
                              for r in hits for e in CFG['thresholds']),'eval threshold flip')
                status=('first' if first==0 else 'history' if first is not None else 'masked' if ld is None
                        else 'low' if ld<math.log(CFG['primary_threshold']) else 'effective')
                line[m]=dict(log_R=lr,log_d=ld,P=a['after'],pre=a['before'],first_zero=first,
                             reason=status,visits=len(visits),hits=len(hits),eval_log_gap=gap,
                             normalized=math.fsum(1/len(r['ids']) for r in hits)/32)
            yield line

def support(edges,eps,w,tests):
    n=w.shape[1]
    names=('entry','exit','shared','below')
    counts=Counter()
    evidence=Counter()
    prompt={name:Counter() for name in names}
    mass=np.zeros((n,5))
    shared=[]
    for e in edges:
        x,y=[e[m]['log_d'] for m in MODELS]
        a,b=[math.exp(z) if z is not None else 0. for z in (x,y)]
        h,j=[z is not None and z>=math.log(eps) for z in (x,y)]
        label='shared' if h and j else 'exit' if h else 'entry' if j else 'below'
        counts[label]+=1
        i=e['index']
        prompt[label][i]+=1
        if label=='entry':
            mass[i,0]+=b-a
        if label=='exit':
            mass[i,1]+=a-b
        if label=='shared':
            mass[i,2:]+=[abs(b-a),a,b]
            shared.append((i,a,b))
        (l0,u0),(l1,u1)=[interval(e[m]['hits'],32,.05/tests) for m in MODELS]
        result=('entry' if u0<eps<=l1 else 'exit' if u1<eps<=l0 else 'shared' if min(l0,l1)>=eps
                else 'below' if max(u0,u1)<eps else 'unresolved')
        evidence[result]+=1
        e.setdefault('thresholds',{})[str(eps)]=[label,result]
    summary=dict(counts={k:counts[k] for k in names},prompts={k:len(v) for k,v in prompt.items()},
                 two_shared=sum(x>=2 for x in prompt['shared'].values()),simultaneous=dict(evidence))
    # One row of unit multiplicities for the point estimate. Resamples carry all prompt edges.
    W=np.vstack([np.ones(n),w])
    totals=(W@mass)/n
    d=np.zeros(len(W))
    valid=(totals[:,3]>0)&(totals[:,4]>0)
    d[~valid]=np.nan
    for start in range(0,len(shared),64):
        idx,a,b=map(np.asarray,zip(*shared[start:start+64]))
        with np.errstate(invalid='ignore',divide='ignore'):
            d+=.5*np.sum(W[:,idx]*np.abs(a/totals[:,3,None]-b/totals[:,4,None]),axis=1)/n
    for k,v in zip(['M_entry','M_exit','M_shared','c0','c1','shared_delta','D_shared'],
                   [*totals.T,totals[:,4]-totals[:,3],d]):
        summary[k]=dict(value=float(v[0]) if np.isfinite(v[0]) else None,**brief(v[1:]))
    return summary

def summarize(rows,w):
    out={}
    for m in MODELS:
        model={}
        a=[x[m] for x in rows]
        lengths=[k for r in a for k in r['lengths']]
        model.update(total_tokens=sum(lengths),length_quantiles=np.quantile(lengths,[.25,.5,.75,.95]).tolist())
        for label in ('rate','pass8','pass16','parsed','strict','loose','conflict','truncated','changed'):
            model[label]=group_mean([r[label] for r in a],w)
        model['blocks']={}
        for block in a[0]['blocks']:
            v=[r['blocks'][block] for r in a]
            phi=mean([s['phi'] for s in v])
            z=mean([s['m'] for s in v])
            model['blocks'][block]=dict(phi=phi,m=z,psi_pooled=z/phi if phi else None,
                                       visits=sum(s['visits'] for s in v),success=sum(s['success'] for s in v))
        model['repeat']=dict(Counter(str(int(r['A']>0))+str(int(r['B']>0)) for r in a))
        for name,mask in [('eligible_all',[True]*len(a)),('zero_A',[not r['A'] for r in a])]:
            selected=[r['probe'] if use else None for r,use in zip(a,mask)]
            q=[s for s in selected if s]
            group=dict(total=sum(mask),eligible=len(q),assisted=sum(s['benchmark_assisted'] for s in q),
                       B_rate=mean([r['B']/16 for r,use in zip(a,mask) if use]))
            for key in ('local','arrival','replace'):
                group[key]=group_mean([s[key]['mean'] if s else None for s in selected],w)
                if q:
                    group[key]['fixed']=fixed(group[key]['mean'],sum(s[key]['se']**2 for s in q)/len(q)**2)
            model[name]=group
        model['probe_rates']={}
        for arm in ('free','observed','benchmark'):
            rates=[r['probe']['rates'][arm] for r in a if r['probe']]
            model['probe_rates'][arm]=dict(eligible=len(rates),success=sum(t['success'] for t in rates),
                n=sum(t['n'] for t in rates),mean=mean([t['rate'] for t in rates]),
                changes=sum(t['changed'] for t in rates),
                extends=sum(t['extends_digit'] for t in rates) if arm!='free' else None)
        out[m]=model
    for b in ['A','B']:
        out['coverage_'+b]=dict(Counter(''.join(str(int(r[m][b]>0)) for m in MODELS) for r in rows))
    for k in ('rate','pass8','pass16'):
        v=[r['prorl'][k]-r['base'][k] for r in rows]
        out['delta_'+k]=group_mean(v,w)
        if k=='rate':
            var=sum(r[m][k]*(1-r[m][k])/31 for m in MODELS for r in rows)/len(rows)**2
            out['delta_rate']['fixed']=fixed(mean(v),var)
            out['sensitivity']={g:group_mean([y if (r['target']=='starfish')==z else None
                              for r,y in zip(rows,v)],w) for g,z in [('starfish',True),('other',False)]}
    out['block_tv']=group_mean([r['block_tv'] for r in rows],w)
    out['decomposition']={b:{k:group_mean([r['decomposition'][b][k] for r in rows],w)
                         for k in ('delta','reach','quality')} for b in ('correct','incorrect','other')}
    return out

def analyze(out,candidates,tok,panel=PANEL,reps=None):
    rows,edges,audit,selection,own=[],[],{},Counter(),[]
    for i,c in enumerate(panel):
        case=candidates[c['id']]
        data={m:verify_saved(out,c,m,case,tok) for m in MODELS}
        check(case==select(c,{m:d['explore'] for m,d in data.items()},tok),'selection drift')
        selection.update(r['model']+'_'+r['reason'] for r in case['audit'])
        a=dict(id=c['id'],target=c['target'],stratum=c['stratum'])
        for m,d in data.items():
            own.extend(d['replay']['checks'])
            a[m]=answer(c,m,d,audit)
            a[m]['probe']=intervention(c,m,case,d,audit,tok)
        a['decomposition'],a['block_tv']=decompose(a['base']['blocks'],a['prorl']['blocks'])
        rows.append(a)
        edges.extend(edge_rows(c,i,case,data))
    indices,w=weights(panel,reps or CFG['bootstrap'])
    report=summarize(rows,w)
    report['lock']=LOCK
    report['selection']=dict(selection)
    report['quality']=dict(paths=len(own),max_log=max((x['max_log'] for x in own),default=None),
                           max_logR_gap=max((x['reach_gap'] for x in own),default=None))
    report['example']=next((dict(id=a['id'],model=m,key=a[m]['probe']['key'])
                            for a in rows for m in MODELS if a[m]['probe']),None)
    for e in edges:
        for m in MODELS:
            e[m]['simultaneous_ci']=interval(e[m]['hits'],32,.05/(2*len(edges)))
    for kind in ('root','task'):
        part=[e for e in edges if (e['key']=='root')==(kind=='root')]
        report[kind]={str(eps):support(part,eps,w,2*len(edges)) for eps in CFG['thresholds']}
        report[kind]['reasons']={m:dict(Counter(e[m]['reason'] for e in part)) for m in MODELS}
    details=out/'details'
    freeze(details/'indices.json.gz',indices.tolist())
    freeze(details/'rows.json.gz',rows)
    freeze(details/'edges.json.gz',edges)
    blinded=sorted([v for pool in audit.values() for v in pool.values()],key=lambda x:x[0]['code'])
    freeze(details/'blind.json.gz',[v[0] for v in blinded])
    freeze(details/'blind_key.json.gz',[[v[0]['code'],v[1]] for v in blinded])
    report['audit_pending']=len(blinded)
    freeze(out/'export'/'summary.json',report)
    freeze(out/'export'/'identity.json',load(out/'identity.json'))
    freeze(out/'export'/'seal.json',load(out/'seal.json'))
    main=report['delta_rate']
    digest_text=(f"# RG100 | automated checks pending human review\n\n"
            f"Panel size {len(rows)}. ProRL minus Base pass@1 {main['mean']:+.4f}. "
            f"Prompt bootstrap 95% {main['bootstrap']['ci']}.\n\n"
            f"Self-replay paths {len(own)}. Pending blinded checks {len(blinded)}.\n")
    path=out/'export'/'summary.md'
    if path.exists():
        check(path.read_text()==digest_text,'summary mismatch')
    else:
        with path.open('x') as f:
            f.write(digest_text)
    print('analyzed',len(rows),'questions',len(edges),'edges')
    return report
