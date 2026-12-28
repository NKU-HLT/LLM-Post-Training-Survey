"""Relations that hold under the study design, including fresh selections."""
from collections import Counter, defaultdict
from itertools import product
from math import isclose, log, fsum, isfinite

# The two pinned vocabularies encode each ASCII digit as one token, IDs 15–24.
DIGIT_TOKEN = {str(i): str(15+i) for i in range(10)}
MASS_TOL = 1e-5  # Same tolerance as the frozen engine's FP32 root check.


def check(condition, why):
    if not condition:
        raise ValueError(why)


# Locked post hoc decisions for this archive only. Each tuple identifies
# one source occurrence, never an entire prompt or a newly generated run.
REVIEW_EXCLUSIONS = {
    ('LC49', 'base', '0', '1f8e6002197af5fca764b7fbcfd759a865a45c240222dcbc3aa65b194b6500e3'): 'subtotal',
    ('LC99', 'prorl', '3', '55e615d6b12edeebf5408609c6737bd6898ef200ccf046f4e9683cefda16253c'): 'animal_quantity',
}
EXCLUDED_PREFIXES = {(q, key) for q, m, draw, key in REVIEW_EXCLUSIONS}


def check_site(r, panel, actions):
    q, m, key = r['prompt'], r['model'], r['key']
    where = f'{q}/{m}/{key}'
    observed, benchmark = r['observed_value'], str(panel[q]['count'])
    check(observed in DIGIT_TOKEN and benchmark in DIGIT_TOKEN and observed != benchmark,
          'expected two different single digits at '+where)
    reach = float(r['logR'])
    check(isfinite(reach) and reach <= 0 and 0 < float(r['pm']) <= 1 and 0 <= float(r['pb']) <= 1,
          'invalid site probability at '+where)
    for digit, field in ((observed, 'pm'), (benchmark, 'pb')):
        edge = actions[q,m,key].get(DIGIT_TOKEN[digit])
        check(edge is not None, 'missing '+field+' edge at '+where)
        check(edge['log_R'] and isclose(reach,float(edge['log_R']),abs_tol=1e-12,rel_tol=0),
              'site/edge logR mismatch at '+where)
        # Both columns are copies of the same decoder weight. Preserve exact zeros.
        check(float(r[field]) == float(edge['P']), 'site/edge '+field+' mismatch at '+where)


def validate(a, models, arms):
    panel = {c['id']: c for c in a.panel}
    units = set(product(panel, models))
    unit = lambda r: (r['prompt'], r['model'])
    def complete(rows, expected, key, name):
        actual = [key(r) for r in rows]
        check(len(actual) == len(expected) and set(actual) == expected, name + ' draw IDs')

    selection = a.rows('selection')
    complete(selection, {(q,m,str(i)) for q,m in units for i in range(8)},
             lambda r: (*unit(r),r['draw']), 'exploration')
    complete(a.ev, {(q,m,b,str(i)) for q,m in units for b in ('A','B') for i in range(16)},
             lambda r: (*unit(r),r['phase'],r['draw']), 'evaluation')
    for r in a.ev + a.cont:
        check(all(r[k] in ('0','1') for k in ('ok','strict','loose','conflict','parsed','truncated')),
              'nonbinary score')
        check(r['strict'] <= r['ok'] and (r['ok']=='0' or
              (r['parsed']=='1' and r['truncated']==r['conflict']=='0')), 'inconsistent verifier')
    selected = [r for r in selection if r['reason']=='selected']
    check(len(selected)==len({(*unit(r),r['block']) for r in selected}), 'multiple selections per class')
    bad = {unit(r):r['draw'] for r in selected if r['block']=='incorrect'}
    check(len(a.sites)==len(bad) and {unit(r):r['draw'] for r in a.sites}==bad, 'eligible sites')
    complete(a.cont, {(q,m,k,str(i)) for q,m in bad for k in arms for i in range(16)},
             lambda r: (*unit(r),r['arm'],r['draw']), 'continuation')
    replay = a.rows('replay')
    for r in replay:
        for field in ('max_log','reach_gap'):
            error = float(r[field])
            check(isfinite(error) and error >= 0, f"invalid {field} at {r['prompt']}/{r['source']}")
        check(float(r['max_log']) <= a.cfg['log_tol'], 'source step error exceeds tolerance')
    source = {(x['prompt'],x['source'],x['key']):x['depth'] for x in replay}
    check(len(replay)==len(source) and Counter((q,m) for q,m,k in source)==Counter(map(unit,selected)),
          'source paths')
    for x in a.sites:
        check(source.get((*unit(x),x['key']))==x['depth'], 'missing source path')
    pairs = defaultdict(set)
    root = defaultdict(list)
    states = {}
    actions = defaultdict(dict)
    threshold = log(a.cfg['primary_threshold'])
    for t in a.edges:
        q,m = unit(t)
        k = t['key']
        depth = int(t['depth'])
        check((q,m) in units and 0<=depth<a.cfg['max_tokens'] and (k=='root')==(depth==0),
              'edge identity')
        check(t['token']==str(int(t['token'])) and int(t['token'])>=0, 'invalid token ID')
        key = (q,k,t['token'])
        check(m not in pairs[key], 'duplicate edge')
        pairs[key].add(m)
        actions[q,m,k][t['token']] = t
        hits,visits = int(t['hits']),int(t['visits'])
        p = float(t['P'])
        check(0<=hits<=visits<=32 and 0<=p<=1 and 0<=float(t['pre'])<=1, 'visits/probability')
        check(0<=float(t['normalized'])<=hits/32 and (not hits or float(t['normalized'])>0), 'length weight')
        lr,ld = t['log_R'],t['log_d']
        gap = float(t['eval_log_gap'])
        check(isfinite(gap) and gap>=0 and (hits or gap==0), 'invalid evaluation log gap')
        first = int(t['first_zero']) if t['first_zero'] else None
        check((first is None)==bool(lr) and (first is None or 0<=first<depth),
              f'inconsistent first_zero at {q}/{m}/{k}')
        check(bool(ld)==(bool(lr) and p>0) and (not hits or ld) and (not visits or lr), 'structural zero')
        if lr:
            check(isfinite(float(lr)) and float(lr)<=0, 'reach')
        if ld:
            check(isfinite(float(ld)) and float(ld)<=0 and
                  isclose(float(ld),float(lr)+log(p),abs_tol=1e-12,rel_tol=0), 'occupancy identity')
        reason = ('first' if first==0 else 'history' if first is not None else
                  'masked' if p==0 else 'low' if float(ld)<threshold else 'effective')
        check(t['reason']==reason, f'inconsistent edge reason at {q}/{m}/{k}')
        if k=='root':
            check(float(lr)==0 and visits==32,'root reach')
            root[q,m].append(t)
        else:
            state = (t['depth'],lr,t['first_zero'],visits)
            check(states.setdefault((q,m,k),state)==state, 'inconsistent prefix')
    check(all(v==set(models) for v in pairs.values()), 'unpaired edge')
    check({(q,k) for q,m,k in source}=={(q,k) for q,m,k in states}, 'candidate union')
    for key,depth in source.items():
        check(states[key][0]==depth and states[key][1], 'source reach/depth')
    for site in a.sites:
        check_site(site,panel,actions)
    for key,group in actions.items():
        check(fsum(float(t['P']) for t in group.values())<=1+MASS_TOL,
              f'measured action probabilities exceed one at {key}')
    lengths = defaultdict(list)
    for r in a.ev:
        n = int(r['length'])
        check(0<n<=a.cfg['max_tokens'],'length budget')
        lengths[unit(r)].append(1/n)
    for key in units:
        group = root[key]
        check(sum(int(r['hits']) for r in group)==32 and
              abs(fsum(float(r['P']) for r in group)-1)<MASS_TOL, 'root totals')
        check(abs(fsum(float(r['normalized']) for r in group)-fsum(lengths[key])/32)<1e-12,
              'normalized root totals')


def validate_review(a, locked, answers, counts, actual):
    reviewed = answers+counts
    check(len(reviewed)==len(locked) and set(locked)=={r['blind_id'] for r in reviewed},'audit bijection')
    for rows,letter in ((answers,'A'),(counts,'C')):
        seen=set()
        for r in rows:
            key = r['model'],r['prompt'],r['phase'],r['index']
            check(key in actual and key not in seen and r['blind_id'].startswith(letter),'audit identity')
            seen.add(key)
            x=actual[key]
            check(locked[r['blind_id']].split(':')[0]==r['ai_review'], 'locked judgment')
            if letter=='A':
                check(r['pass_auto']==x['ok'] and int(r['pass_blind'])==int(r['ai_review']==r['reference']),
                      'answer alignment')
            else:
                check(r['auto']==x['frozen'] and r['expanded']==x['expanded'] and r['outcome']==x['ok'],
                      'count alignment')
    flagged=a.rows('flagged')
    flags={(r['model'],r['prompt'],r['phase'],r['index']) for r in flagged if r['phase']!='explore'}
    check(flags=={k for k,x in actual.items() if k[2] in ('A','B') and x['frozen']!=x['screened']},
          'screened recognition flags')
    sites={(r['prompt'],r['model']):r for r in a.original_sites}
    reviews=a.rows('probe_review')
    check(len(reviews)==len(sites) and {(r['prompt'],r['model']) for r in reviews}==set(sites),'site review join')
    for r in reviews:
        q,m=r['prompt'],r['model']
        s=sites[q,m]
        check(r['phase']=='explore' and (r['index'],r['depth'],r['frozen_offset'],r['frozen_value'])==
              (s['draw'],s['depth'],s['offset'],s['observed_value']), 'site review position')
        for arm in ('free','observed','benchmark'):
            check(int(r[arm])==sum(int(actual[m,q,'probe_'+arm,str(i)]['ok']) for i in range(16)), 'review scores')
