"""Rebuild the masked review and join locked AI readings. Standard library."""
import argparse, csv, gzip, hashlib, json
from pathlib import Path
from collections import Counter, defaultdict
from checks_rg import REVIEW_EXCLUSIONS
HERE=Path(__file__).resolve().parent
def load(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        return json.load(f)
def gather(rep,raw):
    candidates=load(raw/'formal/candidates.json.gz')
    panel={x['id']:x for x in json.loads((rep/'data/panel.json').read_text())}
    paths={(x['prompt'],x['source'],x['key'],x['draw']):x for x in load(rep/'evidence/records/paths.json.gz')}
    assert len(paths)==199
    items=[]
    for pid,cand in candidates.items():
        for node in cand['nodes']:
            for s in node['sources']:
                model,draw=s['model'],s['index']
                p=paths.pop((pid,model,node['key'],draw))
                rec=load(raw/'formal/raw'/pid/(model+'_explore.json.gz'))[draw]
                a,b=s['span']
                assert rec['seed']==s['seed']==p['seed']
                assert rec['ids'][:len(p['ids'])]==p['ids']==node['u']+[s['token']]
                assert rec['text'][a:b]==str(s['value']) and b==a+1
                rank=hashlib.sha256(('semantic-alignment-v1/'+node['key']).encode()).hexdigest()
                items.append((rank,pid,model,draw,node['key'],panel[pid]['target'],panel[pid]['count'],a,rec['text']))
    assert len(items)==199 and not paths
    return {f'S{i:03d}':v for i,v in enumerate(sorted(items),1)}
def window(item,n=100):
    *_,a,t=item
    return ' '.join((t[max(0,a-n):a]+'【'+t[a]+'】'+t[a+1:a+1+n]).split())
def analyze(items, out):
    for line in (HERE/'review.sha256').read_text().splitlines():
        digest, name = line.split('  ',1)
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest, name
    with (HERE/'semantic_review.csv').open(encoding='utf-8') as f:
        readings=list(csv.DictReader(f))
    assert [r['review_id'] for r in readings]==list(items)
    positions=[['review_id','prompt','model','draw','target','offset','marked_digit','role','accepted','note','context','prefix_key']]
    prompts=[['prompt','target','reference','base_values','prorl_values','shared_values','category']]
    groups=defaultdict(lambda: {'base':set(),'prorl':set()})
    meta={}
    roles=Counter()
    for row in readings:
        k=row['review_id']
        _,pid,model,draw,key,target,ref,a,t=items[k]
        digit,role=row['marked_digit'],row['role']
        assert digit==t[a] and role in set('PLQTHOMU')
        roles[role]+=1
        ok=role in ('P','L')
        vals=groups[pid][model]
        if ok:
            vals.add(int(digit))
        meta[pid]=(target,ref)
        positions.append([k,pid,model,draw,target,a,digit,role,int(ok),row['note'],window(items[k],100),key])
    cats=Counter()
    def render(vals):
        return '|'.join(map(str,sorted(vals)))
    for pid,g in sorted(groups.items()):
        target,ref=meta[pid]
        a,b=g['base'],g['prorl']
        common=a&b
        if not a or not b:
            cat='not_comparable'
        elif ref in common:
            cat='benchmark_shared'
        elif common:
            cat='only_nonbenchmark_shared'
        else:
            cat='none_shared'
        cats[cat]+=1
        prompts.append([pid,target,ref,render(a),render(b),render(common),cat])
    print('Position codes:',dict(roles))
    print('Prompt categories:',dict(cats))
    assert roles==Counter(P=157,L=40,T=1,Q=1)
    assert cats==Counter(benchmark_shared=48,only_nonbenchmark_shared=14,
                         none_shared=27,not_comparable=1)
    assert {(r[1],r[2],r[7]) for r in positions[1:] if not r[8]}=={('LC49','base','T'),('LC99','prorl','Q')}
    assert [r[0] for r in prompts[1:] if r[-1]=='not_comparable']==['LC49']
    excluded={(r[1],r[2],str(r[3]),r[-1]):{'T':'subtotal','Q':'animal_quantity'}[r[7]]
              for r in positions[1:] if not r[8]}
    assert excluded==REVIEW_EXCLUSIONS
    print('PASS: 197/199 accepted positions, 89/90 comparable prompts, 62/89 share a unit count.')
    if out:
        out.mkdir(parents=True,exist_ok=True)
        for name,rows in [('semantic_positions.csv',positions),('semantic_prompts.csv',prompts)]:
            with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
                csv.writer(f).writerows(rows)

def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks execute.")
    parser=argparse.ArgumentParser()
    parser.add_argument('--rep',type=Path,default=HERE)
    parser.add_argument('--raw',type=Path,default=HERE.parent/'rg-raw')
    parser.add_argument('--show',nargs=2,type=int)
    parser.add_argument('--width',type=int,default=100)
    parser.add_argument('--out',type=Path,help='Write the position and prompt tables to this directory')
    args=parser.parse_args()
    items=gather(args.rep,args.raw)
    if args.show:
        for k,v in items.items():
            if args.show[0]<=int(k[1:])<=args.show[1]:
                print(k,v[5],window(v,args.width))
        return
    analyze(items,args.out)
if __name__=='__main__':
    main()
