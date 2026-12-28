"""Design checks and counterexamples outside the original paper's sample."""
import sys
import unittest
from math import log
from unittest.mock import patch
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis_rg import Analysis, visit_label, MODELS, ARMS
from checks_rg import validate


class Integrity(unittest.TestCase):
    def test_site_weights_match_specific_edges(self):
        a=Analysis(ROOT/'data',paper=False)
        lc31=next(r for r in a.sites if (r['prompt'],r['model'])==('LC31','prorl'))
        mixed=next(r for r in a.sites if float(r['pb'])>0)
        for site,change,reason in [
            (lc31,dict(logR=str(float(lc31['logR'])+log(2))),'logR mismatch'),
            (lc31,dict(logR='-inf'),'invalid site probability'),
            (lc31,dict(pm='0.9'),'pm mismatch'),
            (lc31,dict(pb='1e-15'),'pb mismatch'),
            (mixed,dict(pm=mixed['pb'],pb=mixed['pm']),'pm mismatch'),
            (mixed,dict(pb='0'),'pb mismatch')]:
            with self.subTest(change=change), patch.dict(site,change):
                with self.assertRaisesRegex(ValueError,reason):
                    validate(a,MODELS,ARMS)

    def test_replay_error_domains(self):
        a=Analysis(ROOT/'data',paper=False)
        rows=a.rows('replay')
        read=a.rows
        with patch.object(a,'rows',side_effect=lambda name: rows if name=='replay' else read(name)):
            for field in ('max_log','reach_gap'):
                for value in ('-1','nan','inf'):
                    with self.subTest(field=field,value=value), patch.dict(rows[0],{field:value}):
                        with self.assertRaisesRegex(ValueError,field):
                            validate(a,MODELS,ARMS)
            # The step tolerance is not a bound on cumulative error.
            with patch.dict(rows[0],max_log='1e-5',reach_gap='2e-5'):
                validate(a,MODELS,ARMS)

    def test_edge_diagnostics(self):
        a=Analysis(ROOT/'data',paper=False)
        zero=next(t for t in a.edges if t['reason']=='first')
        for edge,field,value in [(zero,'first_zero',''),(zero,'first_zero',zero['depth']),
                                 (a.edges[0],'first_zero','0'),(a.edges[0],'reason','low'),
                                 (a.edges[0],'eval_log_gap','nan')]:
            with self.subTest(field=field,value=value), patch.dict(edge,{field:value}):
                with self.assertRaises(ValueError):
                    validate(a,MODELS,ARMS)

    def test_sum_on_partially_measured_state(self):
        a=Analysis(ROOT/'data',paper=False)
        # On the unreachable side, conditional action weights still form a distribution.
        groups={}
        for t in a.edges:
            if not t['log_R']:
                groups.setdefault((t['prompt'],t['model'],t['key']),[]).append(t)
        x,y=next(group for group in groups.values() if len(group)==2)
        with patch.dict(x,P='0.6'), patch.dict(y,P='0.5'):
            with self.assertRaisesRegex(ValueError,'exceed one'):
                validate(a,MODELS,ARMS)

    def test_visits_independent(self):
        high=(.001,.5)
        low=(0,.00099)
        uncertain=(0,.001)
        for x,y,answer in [(high,low,'exit'),(low,high,'entry'),(high,high,'shared'),
                           (low,low,'below'),(high,uncertain,'unresolved')]:
            self.assertEqual(visit_label((x,y),.001),answer)

    def test_invalid_joins(self):
        a=Analysis(ROOT/'data')
        for rows,k,value in [(a.ev,'draw','27'),(a.cont,'arm','not_an_arm'),(a.edges,'log_d','0'),
                             (a.edges,'visits','33'),(a.sites,'key','wrong')]:
            original=rows[0][k]
            rows[0][k]=value
            with self.assertRaises(ValueError):
                validate(a,MODELS,ARMS)
            rows[0][k]=original

    def test_empty_selection_and_no_labels(self):
        a=Analysis(ROOT/'data',paper=False)
        a.edges=[r for r in a.edges if r['key']=='root']
        a.sites=[]
        a.cont=[]
        selection=a.rows('selection')
        for r in selection:
            r.update(reason='unidentified',block='other')
        a.rows={'selection':selection,'replay':[]}.__getitem__
        out=a.run()
        self.assertEqual(out['5']['counting'],[0,0,0,0,0,None])
        self.assertEqual(out['C7']['base.primary.local'],[None]*3)
        self.assertNotIn('audit',out['C8'])
        self.assertNotIn('C9',out)

    def test_two_sources_one_state(self):
        a=Analysis(ROOT/'data',paper=False)
        replay=a.rows('replay')
        selection=a.rows('selection')
        sites={(r['model'],r['prompt'],r['key']) for r in a.sites}
        source=next(x for x in replay if (x['source'],x['prompt'],x['key']) not in sites)
        other='base' if source['source']=='prorl' else 'prorl'
        replay.append(dict(source,source=other))
        a.rows={'replay':replay,'selection':selection}.__getitem__
        # A state may be selected by both policies. This fixture tests allocation counting only.
        selection.append(dict(model=replay[-1]['source'],reason='selected',block='correct'))
        a.allocation()
        self.assertEqual(sum(a.out['C3'][m][0] for m in MODELS),200)


if __name__=='__main__':
    unittest.main()
