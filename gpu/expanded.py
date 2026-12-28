"""Verbatim expanded recognition functions from local/review/blind/sensitivity.py."""
import re
from functools import lru_cache
from study import WORDS
W=r'no|'+'|'.join(WORDS)+r'|[0-9]{1,2}'
def name(n):
    return {'praying mantis':r'(?:praying\s+)?mantis(?:es|s|sa|sas|sae)?','leech':r'(?:leech(?:s|es)?|lecch)','butterfly':r'butterfl(?:y|ys|ies)','jellyfish':r'jellyfish(?:es|s)?'}.get(n,re.escape(n)+r'(?:es|s)?')
@lru_cache(None)
def grammar(target,others):
    animal=name(target)
    companion='(?:'+'|'.join(map(name,others))+')'
    subj=r'(?<!\w)'+animal+r'\b'
    prep=r'(?:[\s*,:–—-]*(?:and|&)[\s*]*'+companion+r'\b|[\s*]*\([^)\n]{1,18}\))?'
    val=r'(?:(?P<v>'+W+r')\b[ \t*]+legs?\b|(?P<neg>(?:do(?:es)?\s+not\s+have|do(?:es)?n.t\s+have|without)\s+(?:any\s+)?legs?\b|legless\b))'
    aux=r'(?:they|it|each|has|have|is|are|with|both|typically|usually|generally|commonly|also|only|exactly|these|contributes?|contains?|that|which|all|one|yes)'
    sep=r'[\s*:,\-–—]*'
    # Adjacent clauses, explicit pronouns and named per-animal fields. No "N times K" parsing.
    direct=re.compile(subj+prep+sep+r'(?:(?:'+aux+r')\b'+sep+r'){0,7}'+val,re.I)
    pronoun=re.compile(subj+r'[^\n.?!;×*=]{0,68}?(?:[.?!]\s+|,\s+|:\s+)(?:(?:so|yes|thus|and|but|i think|i believe|then)\s*,?\s*){0,2}(?:they|it|these|each|each one)\b\s*(?:(?:have|has|with|contributes?|typically|usually)\s+){0,3}'+val,re.I)
    field=re.compile(r'\blegs per\s+'+animal+r'\s*:\s*(?P<v>'+W+r')\b',re.I)
    return (direct,pronoun,field)
def extended(c,t,basic):
    a=c['target']; n=c['animals'][0][1]
    out=[]
    if basic['block']!='other':
        lo,hi=basic['span']
        if basic['value']<=14 and not re.match(r'\**\s*\n\s*legs?\b',t[hi:],re.I):
            out.append((lo,basic['value']))
    for i,pat in enumerate(grammar(a,tuple(x[0] for x in c['animals'][1:]))):
        for z in pat.finditer(t):
            value=z['v']
            off=z.start('v') if value else z.start('neg')
            val=0 if not value or value.lower()=='no' else int(value) if value.isdecimal() else WORDS.index(value.lower())
            if val>14:continue
            pre=re.split(r'[.!?;\n]',t[:z.start()])[-1].lower()
            rest=re.split(r'[.!;\n]',t[z.end():])[0].lower()
            if '?' in rest or re.match(r'\s*(?:in total|combined|altogether|or [0-9]|[×*]\s*\d)',rest):continue
            if re.search(r'\b(if|maybe|suppose|assuming|possibly|perhaps|might|could|would|unless)\b',pre):continue
            if re.search(r'\b(?:\d+|one|two|three|four|five|six|seven|eight|nine)\s*$',pre) and 'each' not in (t[z.start():off]+rest[:10]).lower():continue
            if i==1 and any(re.search(r'\b'+name(b)+r'\b',t[z.start():off],re.I) for b,_ in c['animals'][1:]):continue
            out.append((off,val))
    return min(out) if out else (-1,None)
