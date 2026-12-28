"""CPU-only bridge from a completed two-checkpoint run to the paper analysis."""
import argparse
import csv
import gzip
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from collections import defaultdict

from run import HERE, REF, ENGINE, CODE, audit, verify_acceptance
from run import ARCHIVE_IDENTITY, ARCHIVE_LOCK, public_inputs, verify_archived_acceptance
from study import CFG, LOCK, PANEL, MODELS, check, load, sha, score, detect, seed, probe_seeds
from pipeline import catalog, file, require, self_check
from report import edge_rows, weights
from expanded import extended
from mask_review import prepare
sys.path.insert(0, str(HERE.parent))
import reproduce

CPU = HERE.parent/'data'
STAGES = ('explore','A','B','replay','probe')
COLUMNS = {
    'selection': 'prompt model draw reason block',
    'evaluation': 'prompt model phase draw length ok strict loose conflict parsed truncated changed frozen reasoning screened expanded',
    'edges': 'prompt model key depth token root_word log_R log_d P pre first_zero reason visits hits eval_log_gap normalized',
    'replay': 'prompt source depth key max_log reach_gap',
    'sites': 'prompt model key depth draw logR pm pb segment observed_value expanded_value offset expanded_offset',
    'continuations': 'prompt model arm draw ok strict loose conflict parsed truncated detected question_filter digit_extended',
}


def payload(path):
    return hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()


def verify_run(run, dest):
    identity = load(run/'identity.json')
    if identity['lock'] == ARCHIVE_LOCK:
        check(sha(run/'identity.json') == ARCHIVE_IDENTITY, 'unexpected archived identity')
        check(identity['inputs'] == load(REF/'inputs.json') and
              identity['acceptance'] == load(REF/'engineering.json'), 'archive mismatch')
        verify_archived_acceptance(identity['acceptance'])
    else:
        check(identity['code'] == CODE and identity['lock'] == LOCK and
              identity['inputs'] == public_inputs(), 'incompatible run')
        verify_acceptance(identity['acceptance'], identity['acceptance']['devices'])
    fps = {}
    for stage in STAGES:
        require(run,stage)
        for m in MODELS:
            files = sorted(file(run,c,m,stage) for c in PANEL)
            fps[m+'_'+stage] = hashlib.sha256(''.join(map(payload,files)).encode()).hexdigest()
    for key in ('candidates','details/blind','details/blind_key'):
        fps[key] = payload(run/(key+'.json.gz'))
    indices = load(run/'details/indices.json.gz')
    check(indices == weights(PANEL,CFG['bootstrap'])[0].tolist(), 'resampling indices')
    queue = dest/'review'
    items, mapping = prepare(run,queue)
    for key in ('mapping','masked'):
        fps[key] = payload(queue/(key+'.json.gz'))
    print('Review tasks',len(items))
    return fps, mapping


def variants(c,text,hit):
    value = hit.get('value')
    lo,hi = hit.get('span',[-1,-1])
    flag = value is not None and (value > 14 or re.match(r'\**\s*\n\s*legs?\b',text[hi:],re.I))
    pos,alt = extended(c,text,hit)
    return value,None if flag else value,alt,lo,pos


def rows(run,spec,words):
    result = defaultdict(list)
    for i,c in enumerate(PANEL):
        q = c['id']
        case = spec[q]
        batches = {m:{k:load(file(run,c,m,k)) for k in STAGES} for m in MODELS}
        for e in edge_rows(c,i,case,batches):
            for m in MODELS:
                word = words.get(str(e['token']),'') if not e['depth'] else ''
                result['edges'].append(dict(prompt=q,model=m,key=e['key'],depth=e['depth'],
                                            token=e['token'],root_word=word,**e[m]))
        for m,d in batches.items():
            for phase, size in CFG['draws'].items():
                expected = [seed(m, c, phase, j) for j in range(size)]
                check([draw['seed'] for draw in d[phase]] == expected, 'seed mismatch '+q+' '+phase)
            rep = d['replay']
            checks = self_check(case,m,rep['rep'],d['explore'])
            for x,y in zip(checks,rep['checks'],strict=True):
                check(x['key']==y['key'] and all(abs(x[j]-y[j])<1e-12 for j in ('max_log','reach_gap')),
                      'source diagnostics '+q)
            for r in case['audit']:
                if r['model']==m:
                    result['selection'].append(dict(prompt=q,model=m,draw=r['index'],
                                                    reason=r['reason'],block=r['block']))
            for phase in ('A','B'):
                for j,r in enumerate(d[phase]):
                    text = r['text']
                    hit = detect(c,text)
                    earlier = detect(c,text.split('</think>',1)[0])
                    value,screened,alt,_,_ = variants(c,text,hit)
                    result['evaluation'].append(dict(prompt=q,model=m,phase=phase,draw=j,
                        length=len(r['ids']),**score(text,r['stopped'],c['reference_answer']),
                        changed=int(hit['changed']),frozen=value,reasoning=earlier.get('value'),
                        screened=screened,expanded=alt))
            for path in checks:
                key = path['key']
                node = next(x for x in case['nodes'] if x['key']==key)
                src = next(x for x in node['sources'] if x['model']==m)
                result['replay'].append(dict(prompt=q,source=m,depth=len(node['u']),**path))
                if src['block']!='incorrect':
                    continue
                j = src['index']
                text = d['explore'][j]['text']
                value,_,alt,offset,new_offset = variants(c,text,detect(c,text))
                check(value==src['value'] and offset==src['span'][0],'source offset')
                prefix = text[:offset]
                state = rep['rep'][key]
                result['sites'].append(dict(prompt=q,model=m,key=key,depth=len(node['u']),draw=j,
                    logR=state['log_reach'],pm=state['actions'][str(src['token'])]['after'],
                    pb=state['actions'][str(node['rule'])]['after'],
                    segment='final' if '</think>' in prefix else 'reasoning',
                    observed_value=value,expanded_value=alt,offset=offset,expanded_offset=new_offset))
                for arm,draws in d['probe'][key].items():
                    expected = probe_seeds(m, c, node, src, arm)
                    check([draw['seed'] for draw in draws] == expected, 'probe seed mismatch '+q)
                    for k,r in enumerate(draws):
                        text = r['text']
                        same = question = extra = False
                        if arm=='benchmark':
                            check(text.startswith(prefix+str(c['count'])),'supplied digit')
                            same = detect(c,text).get('span')==[offset,offset+1]
                            rest = text[offset+1:]
                            extra = rest[:1].isdigit()
                            question = bool(not same and re.match(r'^\**\s+legs?\b',rest,re.I)
                                            and '?' in re.split(r'[.!;\n]',rest)[0])
                        result['continuations'].append(dict(prompt=q,model=m,arm=arm,draw=k,
                            **score(text,r['stopped'],c['reference_answer']),detected=int(same),
                            question_filter=int(question),digit_extended=int(extra)))
    return result


def match_csv(path,ref):
    with path.open(newline='',encoding='utf8') as a, ref.open(newline='',encoding='utf8') as b:
        left,right = csv.DictReader(a),csv.DictReader(b)
        if left.fieldnames != right.fieldnames:
            return 'columns'
        for i,(x,y) in enumerate(zip_longest(left,right),1):
            if x is None or y is None:
                return "length"
            for key,val in x.items():
                if val == y[key]:
                    continue
                if key in ('log_d','eval_log_gap','max_log','reach_gap') and val and y[key]:
                    if math.isclose(float(val),float(y[key]),rel_tol=0,abs_tol=1e-12):
                        continue
                return f'row {i} column {key}'
    return None


def attach_review(data,mapping):
    for name in ('answers','counts'):
        with (CPU/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                _,meta = mapping[row['blind_id']]
                check((row['prompt'],row['model'],row['phase'],int(row['index']),row['audit']) ==
                      tuple(meta[k] for k in ('id','model','phase','index','category')), 'review join')
    check(set(mapping)==set(load(CPU/'locked.json')), 'review labels')
    for name in ('answers.csv','counts.csv','flagged.csv','probe_review.csv','locked.json','rubric.md'):
        shutil.copyfile(CPU/name,data/name)


def export_observations(run,data,spec):
    words = load(REF/'root_tokens.json')
    results = rows(run,spec,words)
    for name,header in COLUMNS.items():
        path = data/(name+'.csv')
        with path.open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=header.split(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(results[name])
        print(name,len(results[name]))
    for name in ('protocol.json','panel.json'):
        shutil.copyfile(ENGINE/'design'/name,data/name)
    shutil.copyfile(run/'details/indices.json.gz',data/'indices.json.gz')


def bridge(run,dest):
    audit()
    reproduce.validate_inputs()
    spec = catalog(run)
    dest.mkdir(parents=True,exist_ok=False)
    data = dest/'data'
    data.mkdir()
    fps,mapping = verify_run(run,dest)
    ref = load(REF/'payloads.json')
    changes = {k:'payload' for k in set(fps)|set(ref) if fps.get(k)!=ref.get(k)}
    export_observations(run,data,spec)
    for name in COLUMNS:
        path=data/(name+'.csv')
        diff=match_csv(path,CPU/path.name)
        if diff:
            changes[path.name]=diff
    report = dict(changes=changes,payload_hashes=fps,archived_review_attached=False)
    if not changes:
        attach_review(data,mapping)
        report['archived_review_attached'] = True
        analysis = reproduce.Analysis(data)
        computed = analysis.run()
        cells = reproduce.compare(computed,HERE.parent/'reference/paper.txt')
        report.update(paper_checks=len(cells),failures=[list(x[:3]) for x in cells if x[-1]=='FAIL'])
        (dest/'results.json').write_text(json.dumps(computed,indent=2,allow_nan=False,
                                                    default=lambda x:x.item())+'\n')
        reproduce.tables(computed,dest)
    (dest/'comparison.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    if changes:
        print('Different run. No archived judgments attached. Review comparison.json and the new queue. Use gpu/analyze_new.py on the exported data/ directory.')
        return 2
    check(not report['failures'], 'paper mismatch')
    print('PASS',report['paper_checks'],'paper checks from raw shards and locked review')
    return 0


if __name__=='__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('destination',type=Path)
    args = p.parse_args()
    run = args.run.resolve(strict=True)
    dest = args.destination.resolve()
    check(not dest.is_relative_to(run) and not dest.is_relative_to(HERE.parent),'use separate output')
    raise SystemExit(bridge(run,dest))
