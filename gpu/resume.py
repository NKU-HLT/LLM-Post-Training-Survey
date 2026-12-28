"""Read-only validation before an interrupted stage reuses existing shards."""
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'engine'))
from pipeline import (file, catalog, self_check, validate_rows, errors, require)
from study import (CFG, LOCK, MODELS, PANEL, load, check, get_tokenizer, seed,
                   probe_seeds, arms, select, sha)

PHASES=(*CFG['draws'],'replay','probe')


def replay_record(row,case,model,explore):
    root=row['root']
    check(abs(math.fsum(x['after'] for x in root.values())-1)<1e-5,'root mass')
    rep=row['rep']
    check(set(rep)=={n['key'] for n in case['nodes']},'replay candidates')
    for node in case['nodes']:
        r=rep[node['key']]
        path=r['path']
        check(len(path)==len(node['u']) and all(0<=p<=1 for p in path)
              and path==[v['after'] for v in r['trace']], 'replay path')
        first=next((i for i,p in enumerate(path) if not p),None)
        lr=math.fsum(map(math.log,path)) if first is None else None
        check(first==r['first_zero'] and lr==r['log_reach'],'replay reach')
        check(set(r['actions'])==set(map(str,node['actions'])),'replay endpoints')
        for action in r['actions'].values():
            p=action['after']
            ld=lr+math.log(p) if lr is not None and p else None
            check(0<=p<=1 and action['excluded']==(not p) and action['log_occupancy']==ld
                  and action['above']=={str(t):ld is not None and ld>=math.log(t) for t in CFG['thresholds']},
                  'endpoint probability/thresholds')
    check(self_check(case,model,rep,explore)==row['checks'],'source path alignment')


def inspect(out,tok,expected):
    if not out.exists():
        return
    if not (out/'identity.json').exists():
        check(not any(out.iterdir()),'nonempty run without identity')
        return
    check(load(out/'identity.json')==expected,'run identity or acceptance changed')
    known={file(out,c,m,k) for c in PANEL for m in MODELS for k in PHASES}
    check(set((out/'raw').glob('*/*.json.gz'))<=known,'unexpected shards')
    pending=set()
    for m in MODELS:
        for k in PHASES:
            if (out/f'{m}_{k}.sha.json').exists():
                require(out,k,[m])
            elif any(file(out,c,m,k).exists() for c in PANEL):
                pending.add((m,k))
    for earlier,later in [('replay',('A','B','probe')),('A',('probe',)),('B',('probe',))]:
        if any(file(out,c,m,k).exists() for c in PANEL for m in MODELS for k in later):
            require(out,earlier)
    has_later=any(file(out,c,m,k).exists() for c in PANEL for m in MODELS for k in PHASES if k!='explore')
    spec=None
    if has_later or (out/'seal.json').exists():
        require(out,'explore')
        spec=catalog(out)
        check(set(spec)=={c['id'] for c in PANEL},'candidate coverage')
        nbad=sum(len(errors(case,m)) for case in spec.values() for m in MODELS)
        check(load(out/'seal.json')['unique_seeds']==8000+48*nbad,'selection count')
    for c in PANEL:
        explore={}
        if spec:
            explore={m:load(file(out,c,m,'explore')) for m in MODELS}
            check(select(c,explore,tok)==spec[c['id']], 'candidate drift '+c['id'])
        for m,k in sorted(pending):
            path=file(out,c,m,k)
            if not path.exists():
                continue
            try:
                check(not path.is_symlink(),'linked shard')
                row=load(path)
                if k in CFG['draws']:
                    validate_rows(row,[seed(m,c,k,j) for j in range(CFG['draws'][k])],[],tok)
                elif k=='replay':
                    replay_record(row,spec[c['id']],m,explore[m])
                else:
                    sites=errors(spec[c['id']],m)
                    check(set(row)=={n['key'] for n,_ in sites},'probe sites')
                    for n,s in sites:
                        group=row[n['key']]
                        check(set(group)==set(arms(n,s)),'probe arms')
                        for arm,tail in arms(n,s).items():
                            validate_rows(group[arm],probe_seeds(m,c,n,s,arm),n['u']+tail,tok)
            except Exception as exc:
                raise ValueError(f'Invalid partial shard {path}: {exc}') from exc
    print('Existing manifests and partial shards checked. Unsealed groups:',sorted(pending))


if __name__=='__main__':
    work=Path(sys.argv[1])
    root=work/'engine'
    # Load frozen code from the distribution. Point its tokenizer at the verified workspace.
    import study
    study.MODELDIR=work/'rg_matched/models'
    check(sha(study.MODELDIR/'base/tokenizer.json')==CFG['artifacts']['base']['tokenizer.json'],'tokenizer')
    identity=dict(code=load(work/'workspace.json')['code'],lock=LOCK,
                  inputs=load(root/'checks/inputs.json'),acceptance=load(root/'checks/gpu_acceptance.json'))
    inspect(root/'runs/formal', get_tokenizer(), identity)
