"""No network, model weights, server, or project directory required."""
from pathlib import Path
import csv, json, sys, shutil, subprocess, unittest, tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis_rg import Analysis, passk, exact, np
from reproduce import display, compare, validate_inputs


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        validate_inputs()
        cls.analysis=Analysis(ROOT/'data')
        cls.results=cls.analysis.run()

    def test_metrics(self):
        np.testing.assert_allclose(passk([0,1,32],16),[0,.5,1])
        self.assertAlmostEqual(exact(0,16)[1],1-.025**(1/16))
        self.assertEqual(display(18.125,'18.13'),'18.13')

    def test_all_paper_values(self):
        checks=compare(self.results,ROOT/'reference/paper.txt')
        self.assertEqual(len(checks),531)
        self.assertEqual([r for r in checks if r[-1]!='PASS'],[])

    def test_covered_prompts(self):
        for model,n,median in [('base',30,3),('prorl',25,32)]:
            counts={}
            for row in self.analysis.ev:
                if row['model']==model:
                    key=row['prompt']
                    counts[key]=counts.get(key,0)+int(row['ok'])
            covered=sorted(x for x in counts.values() if x>0)
            self.assertEqual(len(covered),n)
            middle=(covered[(n-1)//2]+covered[n//2])/2
            self.assertEqual(middle,median)
            self.assertEqual(self.results['C4'][model+'.posthoc.covered_median'],middle)

    def test_support(self):
        r=self.results['C6']
        self.assertIsNone(self.results['5']['counting'][-1])
        self.assertEqual(r['counting.undefined'],10000)
        self.assertEqual(r['prefixes'],[197,90,102,0,95])
        self.assertAlmostEqual(r['root.M_exit'][0]-r['root.M_entry'][0],
                               r['root.shared_mass'][1]-r['root.shared_mass'][0])
        self.assertEqual(len(self.analysis.evidence),796)
        self.assertEqual(sum(e[5]=='shared' for e in self.analysis.evidence),34)
        self.assertTrue(all(e[5]=='unresolved' for e in self.analysis.evidence if e[1]=='counting'))

    def test_exact_exclusions_and_raw_integrity(self):
        a=self.analysis
        self.assertEqual(self.results['C8']['position_review'],[199,2,197])
        self.assertEqual(len(a.rows('continuations')),4368)
        self.assertEqual(len(a.cont),4320)
        self.assertEqual(len(a.ev),6400)
        self.assertEqual(len(a.original_sites),91)
        self.assertEqual(len(a.sites),90)
        self.assertEqual(self.results['C1']['all_generated'],12368)
        self.assertEqual(self.results['C1']['all_draws'],12320)
        replay={(r['prompt'],r['key']):(r['source'],int(r['depth'])) for r in a.rows('replay')}
        kept={(r['prompt'],r['key']) for r in a.replay}
        self.assertEqual({(q,*replay[q,k]) for q,k in set(replay)-kept},
                         {('LC49','base',427),('LC99','prorl',446)})
        self.assertEqual({(q,*replay[q,k]) for q,k in kept if q in ('LC49','LC99')},
                         {('LC49','prorl',1033),('LC99','base',218),('LC99','prorl',302)})
        self.assertEqual({(e[0],e[2]) for e in a.evidence if e[1]=='counting'},kept)
        removed=[r for r in a.rows('edges') if (r['prompt'],r['key']) in set(replay)-kept]
        self.assertEqual(len(removed),6)
        self.assertTrue(all(float(r['log_d'] or '-inf') < np.log(min(a.cfg['thresholds'])) for r in removed))
        for eps in a.cfg['thresholds']:
            row=self.results['C6']['counting.'+str(eps)]
            self.assertEqual(sum(row[:4]),287)
            self.assertEqual(row[0]+row[2],0)
        # Frozen position exclusions must never transfer to unseen runs.
        raw=Analysis(ROOT/'data',paper=False).run()
        self.assertEqual(raw['C6']['prefixes'],[199,90,103,0,96])
        self.assertEqual(raw['C7']['prorl.arms'][0],37)
        for group in ('4','C4'):
            self.assertEqual(raw[group],self.results[group])
        self.assertEqual(raw['5']['root'],self.results['5']['root'])

    def test_interventions(self):
        for m in ('base','prorl'):
            r=self.results['C7']
            self.assertLessEqual(abs(r[m+'.primary.arrival'][0]),100*r[m+'.reach'][1])
            self.assertLessEqual(abs(r[m+'.supplement.replace'][0]),100*r[m+'.reach'][1])
        self.assertEqual(r['prorl.arms'],[36,576,15,15,73,36])
        self.assertEqual(self.results['C5']['posthoc.overlap'],[18,4])
        self.assertEqual(self.results['7_4']['prorl.posthoc.funnel'][2],35)

    def test_clean_standalone_and_damage_detection(self):
        with tempfile.TemporaryDirectory() as t:
            copy=Path(t)/'CPU review'
            copy.mkdir()
            for n in ['analysis_rg.py','checks_rg.py','reproduce.py','SHA256SUMS']:
                shutil.copyfile(ROOT/n,copy/n)
            for d in ['data','reference']:
                shutil.copytree(ROOT/d,copy/d)
            args=[sys.executable,'-B',str(copy/'reproduce.py')]
            def run():
                return subprocess.run(args,cwd=t,capture_output=True,text=True)
            first=run()
            self.assertEqual(first.returncode,0,first.stderr)
            p=copy/'reproduced'
            self.assertEqual(len(list(p.glob('table_*.csv'))),14)
            before={f.name:f.read_bytes() for f in p.iterdir()}
            self.assertEqual(run().returncode,0)
            self.assertEqual(before,{f.name:f.read_bytes() for f in p.iterdir()})
            with (copy/'data/sites.csv').open('ab') as f:
                f.write(b'bad')
            damaged=run()
            self.assertNotEqual(damaged.returncode,0)
            self.assertIn('Checksum failed',damaged.stderr)


if __name__=='__main__':
    unittest.main()
