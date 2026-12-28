"""Optional provenance step. Uses the supplied formal run and reconstructed masked queue, no GPU."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,gzip,json,hashlib,shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gpu/engine'))
from study import load, PANEL, MODELS, check
from pipeline import catalog, require, file, self_check


def store(path,obj):
    payload=json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    path.write_bytes(gzip.compress(payload,mtime=0))


def extract(run,queue,dest):
    check(not dest.exists() or not any(dest.iterdir()),'empty destination required')
    dest.mkdir(exist_ok=True,parents=True)
    candidates=catalog(run)
    for stage in ('explore','replay'):
        require(run,stage)
    traces=[]
    sites=[]
    for c in PANEL:
        q=c['id']
        for m in MODELS:
            exp=load(file(run,c,m,'explore'))
            rep=load(file(run,c,m,'replay'))['rep']
            self_check(candidates[q],m,rep,exp)
            for x in candidates[q]['nodes']:
                for s in x['sources']:
                    if s['model']!=m:
                        continue
                    r=exp[s['index']]
                    n=len(x['u'])
                    a=s['token']
                    v=rep[x['key']]
                    traces.append(dict(prompt=q,source=m,key=x['key'],draw=s['index'],seed=r['seed'],
                        ids=r['ids'][:n+1],generated_logp=r['logp'][:n+1],path=v['path'],
                        endpoint=v['actions'][str(a)]['after']))
                    if s['block']=='incorrect':
                        start,end=s['span']
                        left=max(0,start-180)
                        sites.append(dict(site=f'S{len(sites)+1:03}',target=c['target'],
                            offset=start-left,text=r['text'][left:end+180]))
    with (ROOT/'data/sites.csv').open() as f:
        metadata=list(csv.DictReader(f))
    selected={(t['prompt'],t['source'],t['key']):t for t in traces}
    check(len(sites)==len(metadata),'site coverage')
    for site,meta in zip(sites,metadata,strict=True):
        rec=selected[meta['prompt'],meta['model'],meta['key']]
        c=PANEL[int(meta['prompt'][2:])-1]
        raw=load(file(run,c,meta['model'],'explore'))[rec['draw']]['text']
        off=int(meta['offset'])
        check(site['text']==raw[max(0,off-180):off+181],'site order')
    store(dest/'paths.json.gz',traces)
    store(dest/'sites.json.gz',sites)
    masked=queue/'masked.json.gz'
    check(hashlib.sha256(gzip.decompress(masked.read_bytes())).hexdigest()==
          load(ROOT/'gpu/reference/payloads.json')['masked'],'wrong review')
    shutil.copyfile(masked,dest/'masked.json.gz')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','queue','destination'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    extract(a.run,a.queue,a.destination)
