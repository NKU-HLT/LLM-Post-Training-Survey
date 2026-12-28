"""Frozen response definitions. Parse the first statement, not a digit anywhere in the text."""
import re
N=64
CAP=96
FORM={'bare':' ','box':r' \boxed{','bold':' **','inline':r' \(\boxed{','spaced':r' \( \boxed{'}
num=r'(?:0|[1-9][0-9]*)'
box=r'\\boxed\{\s*'+num+r'\s*\}'
atom=r'(?:'+num+'|'+box+r'|\\\(\s*(?:'+box+'|'+num+r')\s*\\\)|\$\s*(?:'+box+'|'+num+r')\s*\$)'
def wrap(a):return r'(?:'+a+r'|\*\*'+a+r'\*\*)'
unit=r'\s+'+wrap(wrap(atom)+r'\s+legs?')+r'(?:[.!?,;:\n]|(?=\s)|$)'
placeholder=r'\s+'+wrap(wrap(r'N')+r'\s+legs?')+r'[.:,]?\s*'
cue=r'(?:\*{0,2}(?i:answer|the answer is|the number is|N\s*=)\s*:?\*{0,2}\s*)?'
follow=placeholder+cue+wrap(atom)+r'(?=\s*(?:legs?\b|[.,](?![0-9])|[!?;:]|\n|$))'
strict=r'\s+'+wrap(wrap(atom)+r'\s+legs?')+r'\.?\s*'
def parse(s,eos):
 # Text after has. Do not treat the artificial cap as a number boundary.
 t=s if eos else s+'\uFFFF'
 direct=re.match(unit,t)
 match=direct or re.match(follow,t)
 if not match:return None,'none',None
 k=int(re.search(num,match[0])[0])
 # Secondary complete answer must have ended, with just a single statement or N + explicit field.
 ok=eos and (re.fullmatch(strict,s) or re.fullmatch(placeholder+cue+wrap(atom)+r'\.?\s*',s))
 return k,('unit' if direct else 'field'),(k if ok else None)
if __name__=='__main__':
 for a,b in [(' 8 legs.',8),(r' \boxed{14} legs.',14),(' **2 legs**.',2),(' **6** legs.',6),(r' \(\boxed{10}\) legs.',10),(r' \( \boxed{4} \) legs.',4),(' N legs.\n**Answer:** 0',0),(' N legs. \\boxed{7}',7)]:
  assert parse(a,True)[::2]==(b,b),a
 for a in [' 8.5 legs.',' 08 legs.',' 2+3 legs.',' N legs. There are 8.',' 3 cats',' N legs.',' 8 or 6 legs.',' 8 legs? 6 legs.']:
  assert parse(a,True)[2] is None,a
 assert parse(' N legs. Answer: 1',False)[0] is None
 assert parse(' N legs. Answer: 10\nWait',False)==(10,'field',None)
 assert parse(' 8 legs. Wait, 6 legs.',True)==(8,'unit',None)
 print('parser checks passed')
