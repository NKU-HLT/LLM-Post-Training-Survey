"""Frozen protocol and CPU-only selection. No archived response is an input."""
import gzip, hashlib, json, os, re, math, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
D = ROOT/'design'
MODELS = ('base','prorl')
MODELDIR = ROOT.parent/'rg_matched/models'
LOCK = 'ec2750f0617788c8876eb4f97ce91a2c65dc4eb2f758f766ce1d2afac0fc8788'

def check(ok, why):
    if not ok:
        raise ValueError(why)

def sha(p):
    h = hashlib.sha256()
    with open(p,'rb') as fp:
        for data in iter(lambda: fp.read(8388608),b''):
            h.update(data)
    return h.hexdigest()

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,
                                    separators=(',',':'),allow_nan=False).encode()).hexdigest()

def load(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path,'rt',encoding='utf8') as f:
        return json.load(f)

def freeze(path,x):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        check(load(path)==x,'immutable output mismatch '+str(path))
        return
    payload=(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.suffix=='.gz':
        payload=gzip.compress(payload,compresslevel=3,mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name,path)
        except FileExistsError:
            check(load(path)==x,'concurrent conflicting writes '+str(path))

def verify_design():
    check(sha(D/'SHA256SUMS')==LOCK,'protocol fingerprint')
    for line in (D/'SHA256SUMS').read_text().splitlines():
        h,name=line.split()
        check(sha(D/name)==h,'protocol drift '+name)

verify_design()
CFG=load(D/'protocol.json')
PANEL=load(D/'panel.json')

def prompt(c):
    return CFG['template'].format(question=c['question'].strip())

# The public study name differs from the collection name. Use the exact
# recorded random streams for every existing prompt and probe branch.
SEEDS = load(D/'seeds.json')

def seed(model,c,stage,index,branch=''):
    if c['id'] in SEEDS:
        group = SEEDS[c['id']][model][stage]
        if stage == 'probe':
            group = group.get(digest(branch))
        else:
            check(branch == '', 'unexpected autonomous branch')
        if group is not None:
            return group[index]
    # A fresh run can select a previously unseen history or intervention.
    return int(digest([CFG['study'],CFG['seed'],model,c['id'],stage,branch,index])[:15],16)

def enc(tok,s):
    return tok.encode(s,add_special_tokens=False).ids

def dec(tok,ids):
    return tok.decode(ids,skip_special_tokens=False)

def get_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(MODELDIR/'base/tokenizer.json'))

def preflight():
    from importlib.metadata import version
    from tokenizers import Tokenizer
    from reasoning_gym.arithmetic.leg_counting import ANIMALS
    import reasoning_gym
    check(len(PANEL)==100 and len({tuple(sorted(map(tuple,c['animals']))) for c in PANEL})==100,'panel')
    check([c['id'] for c in PANEL]==[f'LC{i:02}' for i in range(1,101)],'id order')
    check(load(MODELDIR/'revisions.json')==CFG['models'],'revisions')
    for k,v in CFG['software'].items():
        actual=__import__('torch').__version__ if k=='torch' else version(k)
        check(actual==v,k+' '+actual)
    for m,files in CFG['artifacts'].items():
        for k,h in files.items():
            check(sha(MODELDIR/m/k)==h,m+' '+k)
    t,u=[Tokenizer.from_file(str(MODELDIR/m/'tokenizer.json')) for m in MODELS]
    check(t.get_vocab()==u.get_vocab(),'vocabulary')
    for tok in (t,u):
        check(enc(tok,'<｜end▁of▁sentence｜>')==[CFG['eos']] and len(enc(tok,'10'))==2,'EOS/digits')
    generators={}
    inputs={}
    seeds=set()
    for c in PANEL:
        s=c['generator_seed']
        if s not in generators:
            generators[s]=reasoning_gym.create_dataset('leg_counting',seed=s,size=40000 if s==61304217 else 1024,
                  min_animals=4,max_animals=4,min_instances=2,max_instances=9)
        row=generators[s][c['generator_index']]
        check(row['question']==c['question'] and row['answer']==c['reference_answer']
              and list(row['metadata']['animals'].items())==list(map(tuple,c['animals'])),c['id'])
        check(c['target']==c['animals'][0][0] and c['count']==ANIMALS[c['target']],'target')
        check(sum(ANIMALS[a]*n for a,n in c['animals'])==int(c['reference_answer']),'answer')
        ids=enc(t,prompt(c))
        check(ids==enc(u,prompt(c)) and ids[0]==CFG['bos'] and ids.count(CFG['bos'])==1
              and CFG['eos'] not in ids and len(ids)<=256,'prompt')
        inputs[c['id']]=ids
        seeds.update(seed(m,c,b,i) for m in MODELS for b,n in CFG['draws'].items() for i in range(n))
    check(len(seeds)==8000,'seed collision')
    return dict(lock=LOCK,prompts=len(inputs),max_input=max(map(len,inputs.values())),ids_sha=digest(inputs),
                autonomous_seeds=len(seeds),weights='verified',training_overlap='unknown')

NUM=r'[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)'
BOX=re.compile(r'\\boxed\s*\{\s*('+NUM+r')\s*\}')
LINE=re.compile(r'(?im)^[ \t]*(?:\*\*)?(?:final +)?answer(?:\*\*)?(?::| +is) *(?:\*\*)?('+NUM+r')(?:\*\*)?\.?[ \t]*$')
TAG=re.compile(r'<answer>\s*('+NUM+r')\s*</answer>',re.I)
BARE=re.compile(r'^(?:\*\*)?('+NUM+r')(?:\*\*)?\.?$')

def score(text,stopped,ref):
    final=text.rsplit('</think>',1)[-1].strip()
    bare=BARE.findall(final.splitlines()[-1].strip()) if final else []
    groups=[BOX.findall(final),LINE.findall(final),TAG.findall(final),bare]
    vals=[str(int(v.replace(',',''))) if len(v)<100 else 'overflow' for g in groups for v in g]
    loose=next((g[-1] for g in groups if g),None)
    parse=bool(vals) and len(set(vals))==1 and '</think>' in text
    ok=stopped and parse and vals[0]==ref
    return dict(ok=int(ok),strict=int(ok and bool(groups[0])),loose=int(loose is not None and len(loose)<100 and int(loose.replace(',',''))==int(ref)),
                conflict=int(len(set(vals))>1),parsed=int(parse),truncated=int(not stopped))

WORDS='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen'.split()
def detect(c,text):
    name=c['target']
    stem=re.escape(name)
    plural={'butterfly':'butterflies','jellyfish':'jellyfish','starfish':'starfish','human':'humans',
            'praying mantis':'praying mantises','leech':'leeches'}.get(name,name+'s')
    pattern=r'(?<!\w)(?:'+stem+r'(?:es|s)?|'+re.escape(plural)+r')\b'
    pattern+=r'[\s*:\-]*(?:(?:they|it|each|typically|usually|generally|also|has|have|had|is|are|with|only|exactly)\s+)*'
    pattern+=r'\**(?P<value>[0-9]{1,2}|no|'+'|'.join(WORDS)+r')\**\s+legs?\b'
    hits=[]
    for m in re.finditer(pattern,text,re.I):
        left=re.split(r'[.!?;\n]',text[:m.start()])[-1].lower()
        after=re.split(r'[.!;\n]',text[m.end():])[0]
        if (re.search(r'\b(if|suppose|assuming|perhaps|maybe|might|could|would|unless)\b',left)
            or re.search(r'\b(?:\d+|'+'|'.join(WORDS)+r')\s*$',left)
            or '?' in after or re.match(r'\s*(?:in total|altogether|or \d|combined|[×*])',after,re.I)):
            continue
        v=m['value'].lower()
        n=int(v) if v.isdecimal() else 0 if v=='no' else WORDS.index(v)
        hits.append((n,m.span('value')))
    if not hits:
        return dict(block='other',changed=False)
    n,span=hits[0]
    return dict(block='correct' if n==c['count'] else 'incorrect',value=n,span=list(span),
                changed=any(v!=n for v,_ in hits[1:]))

def select(c,batches,tok):
    nodes={}
    audit=[]
    for m in MODELS:
        chosen=set()
        for i,row in enumerate(batches[m]):
            text=row['text']
            hit=detect(c,text)
            role=hit['block']
            rec=dict(model=m,index=i,seed=row['seed'],**hit)
            audit.append(rec)
            if role=='other':
                rec['reason']='unidentified'
                continue
            lo,hi=hit['span']
            if hi-lo!=1 or not text[lo:hi].isdigit() or c['count']>9:
                rec['reason']='not_single_digit'
                continue
            ids=row['ids']
            l,r=0,len(ids)
            while l<r:
                j=(l+r)//2
                if len(dec(tok,ids[:j+1]))<=lo:
                    l=j+1
                else:
                    r=j
            u=ids[:l]
            alt=enc(tok,str(c['count']))
            if not (0<l<len(ids) and l+1<CFG['max_tokens'] and len(alt)==1 and
                    dec(tok,u)==text[:lo] and dec(tok,ids[:l+1])==text[:hi] and
                    dec(tok,u+alt)==text[:lo]+str(c['count'])):
                rec['reason']='unaligned'
                continue
            if role in chosen:
                rec['reason']='later_eligible'
                continue
            chosen.add(role)
            key=digest(u)
            node=nodes.setdefault(key,dict(key=key,u=u,rule=alt[0],sources=[]))
            check(node['rule']==alt[0] and node['u']==u,'node')
            rec.update(reason='selected',key=key,token=ids[l])
            node['sources'].append(rec)
    for node in nodes.values():
        node['actions']=sorted({node['rule']}|{s['token'] for s in node['sources']})
    return dict(nodes=list(nodes.values()),audit=audit)

def arms(node,source):
    return dict(free=[],observed=[source['token']],benchmark=[node['rule']])

def probe_seeds(m,c,node,source,arm):
    branch=[node['key'],arms(node,source)[arm] or 'free']
    return [seed(m,c,'probe',i,branch) for i in range(CFG['continuations'])]
