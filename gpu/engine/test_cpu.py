"""Synthetic CPU-only integration. No pretrained model loaded, no inference."""
import os
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
    raise SystemExit('disable GPU first')
import math,tempfile,unittest,random
from pathlib import Path
import numpy as np
from study import *
from pipeline import *
from report import *

def testcase():
    return dict(id='SYN01',stratum='fixture',question='One cat?',target='cat',count=4,reference_answer='4')

class Rules(unittest.TestCase):
    def test_score(self):
        for txt,stop,ok in [('</think> Answer: 4',True,1),('4',True,0),
            (r'</think> \boxed{4}',False,0),('</think> 4',True,1),
            ('</think> \\boxed{4}\nFinal answer: 3',True,0),('</think> <answer>4</answer>',True,1)]:
            self.assertEqual(score(txt,stop,'4')['ok'],ok)
        self.assertEqual(score(r'</think>\boxed{1,224}',True,'1224')['ok'],1)
    def test_blocks(self):
        c=testcase()
        for text,b in [('Cat typically has 4 legs','correct'),('cats: no legs','incorrect'),
                       ('two cats have 8 legs','other'),('If cats have 4 legs','other'),
                       ('Cats have four legs?','other'),('Cats have 2 × 4 legs','other'),
                       ('Cats have 2 legs or 4 legs','other'),('Cats have 4 legs in total','other')]:
            self.assertEqual(detect(c,text)['block'],b,text)
        self.assertTrue(detect(c,'Cats have 2 legs. Cats have 4 legs.')['changed'])
    def test_support(self):
        W=np.array([[2,0],[0,2]],float)
        def log(p):
            return dict(log_d=math.log(p) if p else None,hits=0)
        edges=[dict(index=0,base=log(a),prorl=log(b)) for a,b in
               [(.001,0),(0,.001),(.2,.4),(.3,.1),(.0001,.0002)]]
        s=support(edges,.001,W,10)
        self.assertEqual(s['counts'],dict(entry=1,exit=1,shared=2,below=1))
        self.assertAlmostEqual(s['D_shared']['value'],.4)
        self.assertEqual(s['D_shared']['undefined'],.5)
        self.assertIsNone(support([],.001,W,2)['D_shared']['value'])
        self.assertEqual(support(edges[2:3],.001,W,2)['D_shared']['value'],0)
        self.assertEqual(s['simultaneous']['unresolved'],5)
        self.assertAlmostEqual(interval(0,16)[1],1-.025**(1/16))
        self.assertAlmostEqual(passk(16,32,1),.5)
    def test_seed_and_freeze(self):
        self.assertEqual(len({seed(m,c,st,i) for c in PANEL for m in MODELS
                              for st,n in CFG['draws'].items() for i in range(n)}),8000)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'a.json.gz'
            freeze(path,{'v':1})
            freeze(path,{'v':1})
            with self.assertRaises(ValueError):
                freeze(path,{'v':2})
    def test_replay_failure(self):
        with self.assertRaises(ValueError):
            compare({'x':dict(first_zero=0)},{'x':dict(first_zero=None)})
        n=dict(u=[1],key='x',sources=[dict(model='base',seed=1,index=0,token=2)])
        with self.assertRaises(ValueError):
            self_check(dict(nodes=[n]),'base',dict(x=dict(path=[0],actions={'2':dict(after=1)})),
                       [dict(ids=[1,2],seed=1,logp=[0,0])])

class Fake:
    """Deterministic tokens up to a two-way digit branch. No model or forward."""
    batch=16
    def __init__(self,tok):
        self.tok=tok
        self.prefix=enc(tok,'Cats have ')
        self.digits=[enc(tok,s)[0] for s in ('2','4')]
    def root(self,p):
        return {str(self.prefix[0]):dict(after=1.,before=1.)},base64.b64encode(bytes(151936*4)).decode()
    def generate(self,p,u,seeds):
        rows=[]
        for i,s in enumerate(seeds):
            n=self.digits[i%2] if len(u)<=len(self.prefix) else u[-1]
            ids=self.prefix+[n]+enc(self.tok,' legs.</think>\\boxed{4}')+[CFG['eos']]
            logs=[0.]*len(ids)
            logs[len(self.prefix)]=math.log(.5)
            rows.append(dict(ids=ids,logp=logs[len(u):],seed=s,forced=len(u),stopped=True,
                             text=dec(self.tok,ids[:-1])))
        return rows
    def replay(self,p,nodes):
        return {x['key']:dict(path=[1.]*len(x['u']),first_zero=None,log_reach=0.,reachable=True,
           actions={str(t):dict(before=.5,after=.5,log_occupancy=math.log(.5),excluded=False,above={})
                    for t in x['actions']}) for x in nodes}

class Integration(unittest.TestCase):
    def test_pipeline(self):
        tok=get_tokenizer()
        c=testcase()
        f=Fake(tok)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            freeze(out/'identity.json',dict(mode='synthetic'))
            for m in MODELS:
                freeze(file(out,c,m,'explore'),execute_case(f,tok,out,c,m,'explore'))
            self.assertEqual(select_all(out,tok,[c]),176)
            cases=catalog(out)
            case=cases[c['id']]
            self.assertEqual(len(case['nodes']),1)
            self.assertEqual(len(case['nodes'][0]['sources']),4)
            self.assertEqual(len(errors(case,'base')),1)
            for m in MODELS:
                for st in ('replay','A','B','probe'):
                    freeze(file(out,c,m,st),execute_case(f,tok,out,c,m,st,case))
            result=analyze(out,cases,tok,[c],100)
            self.assertEqual(result['task']['0.001']['counts']['shared'],2)
            self.assertEqual(result['delta_rate']['mean'],0)
            self.assertEqual(result['base']['eligible_all']['eligible'],1)
            self.assertNotIn('Cats have',str(load(out/'export'/'summary.json')))
            self.assertEqual(analyze(out,cases,tok,[c],100),result)
    def test_multidigit(self):
        tok=get_tokenizer()
        c=testcase()
        c.update(count=10)
        row=dict(text='Cat has 2 legs',seed=42)
        result=select(c,dict(base=[row],prorl=[]),tok)
        self.assertEqual(result['nodes'],[])
        self.assertEqual(result['audit'][0]['reason'],'not_single_digit')

if __name__=='__main__':
    unittest.main()
