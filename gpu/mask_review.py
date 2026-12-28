"""Recreate the masked queue before judgments. Adapted for arbitrary run sizes."""
import random, re, collections
from study import PANEL, CFG, load, freeze, digest, sha, check


def prepare(out, D):
    v=load(out/'details/blind.json.gz')
    key=load(out/'details/blind_key.json.gz')
    check(len(key)==len(v), "review queue")
    pairs=list(zip(v,key,strict=True))
    random.Random(85246157).shuffle(pairs)
    seen=collections.Counter()
    items={}; mapping={}
    for orig,(code,k) in pairs:
        check(code==orig['code']==digest([CFG['audit_seed'],k['id'],k['model'],k['phase'],k['index']]), "inconsistent review input")
        c=PANEL[int(k['id'][2:])-1]
        check(orig['question']==c['question'], 'question mismatch')
        ph=k['phase']; m=k['model']; b=ph.split('_')[0]
        path=out/'raw'/c['id']/(m+'_'+b+'.json.gz')
        check(sha(path)==load(out/(m+'_'+b+'.sha.json'))[c['id']], "inconsistent review input")
        r=load(path)
        if b=='probe':
            check(len(r)==1, "inconsistent review input")
            r=next(iter(r.values()))[ph.split('_')[1]]
        r=r[k['index']]
        text=r['text']
        task='C' if orig['task']=='count' else 'A'
        seen[task]+=1; id=task+('%03d'%seen[task])
        mapping[id]=[code,k]
        if task=='A':
            check(orig['text']==text, "inconsistent review input")
            items[id]=dict(closed='</think>' in text,eos=r['stopped'],body=text.rsplit('</think>',1)[-1])
        else:
            check(orig['text']==(text.split('</think>',1)[0] if '</think>' in text else text.rsplit('\\boxed',1)[0]), "inconsistent review input")
            def mask(s):
                s=re.sub(r'\\boxed\s*\{[^{}]*\}|<answer>.*?</answer>|(?im:^\s*(?:\*\*)?(?:final\s+)?answer[: ].*$)','[MASK]',s)
                s=re.sub(r'(?<![\d,])\d{2,}(?:,\d+)*(?!\d)',lambda a:a[0] if int(a[0].replace(',',''))<=14 else '#',s)
                return re.sub(r'\s+',' ',s).strip()
            items[id]=dict(target=c['target'],n=c['animals'][0][1],body=mask(orig['text']),extra=mask(text.split('</think>',1)[-1]) if '</think>' in text else '')

    freeze(D/'masked.json.gz',items);freeze(D/'mapping.json.gz',mapping)
    return items, mapping
