"""CPU tensors and artificial transition probabilities only. Exercise real sampler and replay logic."""
import os
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
    raise SystemExit('CPU only')
import math,unittest
from types import SimpleNamespace
import torch
from backend import Batched,nucleus
from matched import compact_number

class ToyGraph:
    def __init__(self,end=True):
        self.batch=3
        self.context=32
        self.end=end
        self.ids=torch.zeros(3,1,dtype=torch.long)
        self.random=torch.zeros(3,1)
        self.engine=SimpleNamespace(eos=3,tok=SimpleNamespace(decode=lambda ids,**kw:repr(ids)),
                         cfg=dict(max_tokens=12,top_p=.95,thresholds=[.001]))
        self.graph=SimpleNamespace(replay=self.step)
    def distribution(self):
        vals=torch.tensor([[3.,2.,1.,-10.]]*3)
        vals[:,0]-=self.prev.float()
        if self.end and self.pos>=7:
            vals[:,3]=20.
        return nucleus(vals,1.,.95,trace=True)
    def begin(self,p):
        self.random.zero_()
        self.prev=torch.zeros(3,dtype=torch.long)
        self.pos=0
        return self.distribution()
    def step(self):
        self.prev=self.ids[:,0].clone()
        self.pos+=1
        self.captured_distribution=self.distribution()
        self.lp=self.pick(self.captured_distribution)
    generate=Batched.generate
    pick=Batched.pick
    root=Batched.root
    advance=Batched.advance
    replay=Batched.replay

class GraphChecks(unittest.TestCase):
    def test_restore(self):
        g=ToyGraph()
        r=g.generate([4],[],[45,46])[0]
        self.assertEqual(len(r['ids']),8)
        self.assertTrue(r['stopped'])
        for depth in (1,3,6,7):
            row=g.generate([4],r['ids'][:depth],[45],skip=depth)[0]
            self.assertEqual(row['ids'],r['ids'])
            self.assertEqual(row['logp'],r['logp'][depth:])
        jobs=[dict(key=str(i),u=r['ids'][:i],actions=[r['ids'][i]])for i in (0,1,5,7)]
        rep=g.replay([4],jobs)
        for job in jobs:
            h=rep[job['key']]
            i=len(job['u'])
            self.assertAlmostEqual(h['actions'][str(r['ids'][i])]['log_occupancy'],sum(r['logp'][:i+1]),places=5)
    def test_budget(self):
        g=ToyGraph(False)
        row=g.generate([4],[0]*11,[7])[0]
        self.assertEqual(len(row['ids']),12)
        self.assertEqual(len(row['logp']),1)
        self.assertFalse(row['stopped'])
        for u in ([0]*12,[3]):
            with self.assertRaises(ValueError):
                g.generate([4],u,[7])
    def test_mask(self):
        _,p,*_=nucleus(torch.zeros(1,4),1.,.5,trace=True)
        self.assertEqual(p.tolist(),[[.5,.5,0.,0.]])
        g=ToyGraph(False)
        root,_=g.root([4])
        self.assertAlmostEqual(sum(v['after'] for v in root.values()),1.,places=6)
        rep=g.replay([4],[dict(key='x',u=[],actions=[3])])['x']
        self.assertIsNone(rep['actions']['3']['log_occupancy'])
        self.assertIsInstance(compact_number(-1000),str)
