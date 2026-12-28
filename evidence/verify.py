"""Independent standard-library replay audit. No model code or logits needed."""
import csv,gzip,hashlib,json,math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from checks_rg import REVIEW_EXCLUSIONS
RECORDS=ROOT/'evidence/records'


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def read(name):
    return json.loads(gzip.decompress((RECORDS/(name+'.json.gz')).read_bytes()))


def rows(name):
    with (ROOT/'data'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def verify():
    cfg=json.loads((ROOT/'data/protocol.json').read_bytes())
    plan = ROOT/'gpu/engine/design/seeds.json'
    check(hashlib.sha256(plan.read_bytes()).hexdigest() == 'c8ea919b4d1e6164252803112cdfe9fc164922c913d98f230c3198e5fe0f2340', 'seed schedule')
    seeds = json.loads(plan.read_bytes())
    edges={(r['prompt'],r['model'],r['key'],int(r['token'])):r for r in rows('edges')}
    replay={(r['prompt'],r['source'],r['key']):r for r in rows('replay')}
    selected={(r['prompt'],r['model'],int(r['draw'])) for r in rows('selection') if r['reason']=='selected'}
    stats={}
    excluded=set()
    for r in read('paths'):
        q,m,k,j=r['prompt'],r['source'],r['key'],r['draw']
        check(r['seed']==seeds[q][m]['explore'][j],'seed')
        selected.remove((q,m,j))
        ref=replay.pop((q,m,k))
        ids,logp=r['ids'],r['generated_logp']
        p=r['path']+[r['endpoint']]
        check(k==digest(ids[:-1]) and len(ids)==len(p)==len(logp)==int(ref['depth'])+1,'source IDs')
        check(all(0<x<=1 for x in p) and all(math.isfinite(x) and x<=0 for x in logp),'source exclusion')
        edge=edges[q,m,k,ids[-1]]
        logs=list(map(math.log,p))
        lr=math.fsum(logs[:-1])
        ld=lr+logs[-1]
        check(float(edge['P'])==p[-1] and abs(lr-float(edge['log_R']))<1e-12 and
              abs(ld-float(edge['log_d']))<1e-12,'edge record')
        err=max(abs(a-b) for a,b in zip(logs,logp))
        gap=abs(lr-math.fsum(logp[:-1]))
        check(err<=cfg['log_tol'] and abs(err-float(ref['max_log']))<1e-12 and
              abs(gap-float(ref['reach_gap']))<1e-12,'probability drift')
        for eps in cfg['thresholds']:
            check((math.fsum(logp)>=math.log(eps))==(ld>=math.log(eps)), 'threshold flip')
        stamp=(q,m,str(j),k)
        if stamp in REVIEW_EXCLUSIONS:
            excluded.add(stamp)
            continue
        n,t,w,g=stats.get(m,(0,0,0,0))
        stats[m]=(n+1,t+len(ids),max(w,err),max(g,gap))
    check(not replay and not selected,'missing trace')
    check(excluded==set(REVIEW_EXCLUSIONS),'position review')
    print('Checked all 199 original paths. Table C3 uses the following 197 paths after review.')
    for m,v in stats.items():
        print(m,'%d paths, %d tokens, max log errors %.3g / %.3g'%v)
    mask=read('masked')
    locked=json.loads((ROOT/'data/locked.json').read_bytes())
    audit=rows('answers')+rows('counts')
    check(set(mask)==set(locked)=={r['blind_id'] for r in audit} and len(mask)==len(audit)==243,'audit IDs')
    for r in audit:
        check(locked[r['blind_id']].split(':')[0]==r['ai_review'],'audit label')
    seen=0
    for i,(record,s) in enumerate(zip(read('sites'),rows('sites'),strict=True),1):
        check(record['site']==f'S{i:03}' and record['text'][record['offset']]==s['observed_value']
              and record['offset']==min(180,int(s['offset'])),'site join')
        seen+=1
    check(seen==91,'site count')
    print('PASS. No source exclusion or threshold flip. Matched 243 review IDs and 91 original site contexts (90 analyzed).')


if __name__=='__main__':
    verify()
