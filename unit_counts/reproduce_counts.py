"""CPU reconstruction for Section 4.5, Appendix C.10 and Table C9.

Use --raw DIR to independently reduce the four original archives. The compact
observations retain only the monitored history, digit, parser outcomes, cap
indicator and seed of each draw. See README.md for the measurement protocol.
"""
from pathlib import Path
import argparse, csv, math, json, gzip, hashlib, os
from collections import Counter, defaultdict
import numpy as np
from rules import FORM, N, CAP, parse
from study import sha, digest, CFG

ROOT=Path(__file__).resolve().parent
# Historical data carry their original seal. The public seal covers the distributed files.
ARCHIVE_SEAL = '5730df643ef2995cd7c4afe13d7cead4dd528773ef5ecc428591f38aaae59ded'
PUBLIC_SEAL = '369ac4db99943da11e6087486347e7162682b836bf5ac30a0adbb940428efa0a'
START=Path.cwd()
os.chdir(ROOT)
assert sha('frozen.sha256') == PUBLIC_SEAL
ARMS=('base','prorl')
QUESTIONS=[q for q in map(json.loads,Path('questions.jsonl').read_text().splitlines()) if q['mode']=='sentence']
assert len({q['x'] for q in QUESTIONS})==400 and N==64 and CAP==96
for line in Path('frozen.sha256').read_text().splitlines():
    expected,name=line.split()
    assert sha(name)==expected,name

def compact(raw):
    """Check inputs, path scores and per-draw seeds before extracting outcomes."""
    seen={}; results=[]
    for m in ARMS:
        for half in range(2):
            tag=m+str(half)
            meta=json.loads((raw/(tag+'.meta.json')).read_text())
            assert meta['seal']==ARCHIVE_SEAL and meta['tag']==tag
            assert meta['models']==CFG['models']
            with gzip.open(raw/(tag+'.jsonl.gz'),'rt',encoding='utf8') as source:
                for i,line in zip(range(half,400,2),source,strict=True):
                    row=json.loads(line);q=QUESTIONS[i]
                    h=row['h'];paths=row['paths']
                    inp=[row['x'],h,paths]
                    assert row['i']==i and seen.setdefault(i,inp)==inp
                    assert set(paths)==set(FORM) and row['err']<1e-5
                    tree={tuple(u):node for u,node in row['trace']}
                    # Exclude zero-weight trace entries retained for replay.
                    branches={}
                    for f,p in paths.items():
                        assert p[:len(h)]==h
                        assert all(p!=other[:len(p)] for k,other in paths.items() if k!=f)
                        R=math.prod(tree[tuple(p[:j])][str(t)][0] for j,t in enumerate(p))
                        probs={k:v[0] for k,v in tree[tuple(p)].items() if v[0]>0}
                        assert abs(sum(probs.values())-1)<1e-5
                        branches[f]=[R,probs]
                    obs=[]
                    for d in row['draws']:
                        z=d['ids'];ended=d['stopped']
                        assert d['forced']==0 and len(z)==len(d['logp'])<=CAP
                        assert (ended or len(z)==CAP) and (z[-1]==meta['eos'])==ended
                        for j,t in enumerate(z):
                            node=tree.get(tuple(z[:j]))
                            if node is None:break
                            assert abs(math.log(node[str(t)][0])-d['logp'][j])<1e-5
                        reached=z[:len(h)]==h and len(z)>len(h)
                        first=complete=None;kind='miss'
                        if reached:
                            u=q['u'][:-1]
                            assert d['text'].startswith(u)
                            first,kind,complete=parse(d['text'][len(u):],ended)
                        f=next((k for k,p in paths.items() if z[:len(p)]==p and len(z)>len(p)),None)
                        token=z[len(paths[f])] if f else None
                        obs.append([d['seed'],f,token,kind,first,complete,int(not ended)])
                    results.append(dict(i=i,m=m,branches=branches,obs=obs))
            if half:assert digest([seen[j] for j in range(400)])==meta['ids']
    return results

def arrays(rows):
    """Derive per-input counts and within-prompt occupancies."""
    assert len(rows)==800
    ids=set(); states={}; samples={}; outcomes=defaultdict(Counter)
    for row in rows:
        i,m=row['i'],row['m'];q=QUESTIONS[i];g=q['gold']
        assert len(row['obs'])==N and (i,m) not in samples
        samples[i,m]=Counter()
        for j,(key,f,t,kind,k,v,cap) in enumerate(row['obs']):
            assert key==int(digest(['fb2',m,q['id'],q['slot'],j//16,j%16])[:15],16)
            assert key not in ids
            ids.add(key)
            if f is not None:samples[i,m][f,t]+=1
            outcomes[i,m].update(first=int(k==g),direct=int(kind=='unit' and k==g),
                       strict=int(v==g),cap=cap,miss=int(kind=='miss'),unresolved=int(kind=='none'))
        for f,(R,d) in row['branches'].items():
            P={int(t):w for t,w in d.items()}
            states[i,m,f]=(R,P,{k:R*P.get(k+15,0.0) for k in range(10)})
    assert len(ids)==51200 and len(states)==4000
    return states,samples,outcomes

def problem_indices():
    strata=defaultdict(list)
    for i,q in enumerate(QUESTIONS[::4]):strata[q['stratum']].append(i)
    rng=np.random.default_rng(546203)
    assert sorted(map(len,strata.values())) == [5,5,10,20,20,20,20]
    return np.concatenate([rng.choice(s,(10000,len(s)),replace=True) for s in strata.values()],axis=1)

def pooled(edges):
    """Post hoc composition interval. Keep all four slots in every problem."""
    a,b=np.array([(x,y) for i,x,y in edges]).T
    Z=problem_indices()
    weights=np.stack([np.bincount(z,minlength=100) for z in Z])[:,[i//4 for i,_,_ in edges]]
    x=weights@a;y=weights@b
    assert min(x)>0 and min(y)>0
    v=(weights*abs(a/x[:,None]-b/y[:,None])).sum(axis=1)*.5
    return [len(a),a.sum()/400,b.sum()/400,abs(a/a.sum()-b/b.sum()).sum()/2,*np.percentile(v,[2.5,97.5])]

def auxiliary(rows, states, outcomes, cases):
    """Recompute supporting checks for C.10 from per-draw records."""
    obs = {(r['i'], r['m']): r['obs'] for r in rows}
    selected = {(pid, slot, f) for pid, slot, f, delta in cases}
    multiplicity = Counter()
    details = []
    for i, q in enumerate(QUESTIONS):
        g = q['gold']
        for f in FORM:
            arms = [states[i,m,f] for m in ARMS]
            keep = [k for k in range(10) if min(a[2][k] for a in arms) >= .001]
            multiplicity[len(keep)] += 1
            if (q['id'], q['slot'], f) not in selected:
                continue
            assert g in keep and len(keep) >= 2
            item = dict(problem=q['id'], slot=q['slot'], animal=q['animal'],
                        format=f, target=g, retained_digits=keep)
            for m, (reach, probs, d) in zip(ARMS, arms):
                hits = Counter()
                complete = 0
                for _, branch, token, _, _, strict, _ in obs[i,m]:
                    if branch != f or token - 15 not in keep:
                        continue
                    digit = token - 15
                    hits[str(digit)] += 1
                    complete += int(strict == digit)
                item[m] = dict(reach=reach, conditional=probs[15+g],
                               occupancy=d[g], share=d[g]/math.fsum(d[k] for k in keep),
                               draws_by_digit=dict(hits), traversals=sum(hits.values()),
                               strict_same_integer=complete)
            # The same alternative must qualify at both checkpoints.
            common = {k:min(item[m]['draws_by_digit'].get(str(k), 0) for m in ARMS)
                      for k in keep}
            item['at_least_two'] = common[g] >= 2 and any(
                common[k] >= 2 for k in keep if k != g)
            assert common[g] >= 1 and any(common[k] >= 1 for k in keep if k != g)
            details.append(item)
    assert len(details) == len(cases)
    result = dict(prefixes_by_retained_digit_count={str(k):multiplicity[k]
                   for k in sorted(multiplicity)},
                  retained_edges=sum(k*v for k,v in multiplicity.items()),
                  at_least_two=sum(r['at_least_two'] for r in details))
    for key in ('conditional','share','occupancy'):
        diff = [r['prorl'][key]-r['base'][key] for r in details]
        result[key] = dict(up=sum(x>0 for x in diff), down=sum(x<0 for x in diff),
                           tied=sum(x==0 for x in diff))
    result['selected_draws'] = {
        m:{key:sum(r[m][key] for r in details) for key in ('traversals','strict_same_integer')}
        for m in ARMS}
    # Preserve pairing by problem, slot and model. All draws are in the denominator.
    resamples = problem_indices()
    intervals = {}
    for mode in ('first','direct','strict'):
        rates = np.array([[outcomes[i,m][mode] for i in range(len(QUESTIONS))]
                          for m in ARMS],dtype=float) / N
        by_problem = (rates[1]-rates[0]).reshape(-1,4).mean(axis=1)
        low,high = np.percentile(by_problem[resamples].mean(axis=1), [2.5,97.5])
        intervals[mode] = dict(
            base_percent=round(float(100*rates[0].mean()),8),
            prorl_percent=round(float(100*rates[1].mean()),8),
            delta_pp=round(float(100*by_problem.mean()),8),
            ci95_pp=[round(float(100*x),8) for x in (low,high)])
    result['recognition'] = intervals
    result['details'] = details
    return result


def analyze(rows):
    states,samples,outcomes=arrays(rows)
    out={'responses':sum(len(r['obs']) for r in rows),
         'two_digits':sum(q['gold']>9 for q in QUESTIONS)}
    for m in ARMS:
        c=sum((outcomes[i,m] for i in range(400)),Counter())
        out[m]={k:round(100*c[k]/(400*N),2) for k in ['first','direct','strict','cap']}
    for eps in [1e-4,1e-3,1e-2]:
        totals={f:[0]*6 for f in FORM}
        cases=[];edges=[];pairs=[]
        for i,q in enumerate(QUESTIONS):
            g=q['gold']
            for f in FORM:
                (R,p,x),(S,r,y)=[states[i,m,f] for m in ARMS]
                shared=[k for k in range(10) if min(x[k],y[k])>=eps]
                edges.extend((i,x[k],y[k]) for k in shared)
                t=totals[f];t[0]+=int(min(R,S)>0);t[1]+=int(len(shared)>=2)
                if g not in shared or len(shared)<2:continue
                t[2]+=1
                delta=y[g]/sum(y[k] for k in shared)-x[g]/sum(x[k] for k in shared)
                observed=[k for k in shared if all(samples[i,m][f,k+15] for m in ARMS)]
                large=abs(delta)>=.10
                both=g in observed and len(observed)>=2
                t[3]+=int(large);t[4]+=int(both)
                if not (large and both):continue
                t[5]+=1
                cases.append((q['id'],q['slot'],f,delta))
                if len(p)==2 and p.keys()==r.keys():pairs.append(q['id'])
                if eps==.001 and q['id']=='LC60':
                    assert g==6 and set(p)==set(r)=={19,21}
                    out['LC60']=[round(100*z,2) for z in [R,S,p[21],r[21],x[g],y[g]]]
                    # Local total variation across this prefix's two shared edges.
                    assert q['slot']==4 and f=='box' and shared==[4,6]
                    local=[[d[k]/math.fsum(d[j] for j in shared) for k in shared]
                           for d in (x,y)]
                    tv=0.5*math.fsum(abs(u-v) for u,v in zip(*local))
                    hits=[[samples[i,m][f,k+15] for k in shared] for m in ARMS]
                    assert round(tv,3)==0.394 and hits==[[34,18],[15,21]]
                    print(f'LC60, local D_shared={tv:.3f}, draws of 4 and 6 '
                          f'per {N} responses (Base, ProRL): {hits}')
        out[str(eps)]=len(cases)
        if eps==.001:
            out['auxiliary']=auxiliary(rows, states, outcomes, cases)
            out['formats']=totals
            out['total']=[sum(x)for x in zip(*totals.values())]
            out['problems']=len(set(r[0] for r in cases))
            out['first_animal']=sum(r[1]==1 for r in cases)
            out['rose']=sum(r[3]>0 for r in cases)
            out['fell']=sum(r[3]<0 for r in cases)
            out['same_two']=pairs
            out['pooled']=[round(float(x),6)for x in pooled(edges)]
            out['cases']=[[a,b,c,round(100*d,4)]for a,b,c,d in cases]
    return out

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw',type=Path,help='Path to the unit_counts folder of part 2')
    cli.add_argument('--output',type=Path,help='Optional path to a new JSON file')
    args=cli.parse_args()
    with gzip.open('observations.json.gz','rt') as f:rows=json.load(f)
    if args.raw:
        assert rows==compact(START/args.raw),'Raw and compact observations differ'
        print('PASS raw to compact reconstruction')
    out=analyze(rows)
    expected=json.loads(Path('reference.json').read_text())
    assert out==expected,'Recalculated results differ from reference'
    if args.output:
        with (START/args.output).open('x')as f:json.dump(out,f,indent=2)
    print('PASS Appendix C.10 and Table C9',json.dumps({k:v for k,v in out.items() if k not in ('cases','auxiliary')}))

    print('PASS auxiliary checks',json.dumps({k:v for k,v in out['auxiliary'].items() if k!='details'}))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O so validation stays enabled')
    main()
