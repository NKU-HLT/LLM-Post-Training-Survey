"""No weights, model libraries, network or visible devices required."""
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase, main, mock

import run
import os, shutil, gzip
from resume import inspect as inspect_run
import compare_run as bridge
from study import CFG, load, sha


class Offline(TestCase):
    def test_sources(self):
        run.audit()
        for line in (run.REF/'core.sha256').read_text().splitlines():
            h, name = line.split()
            self.assertEqual(h,sha(run.ENGINE/name))
        for script in run.HERE.rglob('*.py'):
            compile(script.read_bytes(),str(script),'exec')

    def test_seed_schedule(self):
        from study import SEEDS, PANEL, seed
        self.assertEqual(set(SEEDS), {c['id'] for c in PANEL})
        values = []
        for record in SEEDS.values():
            for m in run.MODELS:
                for phase, size in CFG['draws'].items():
                    self.assertEqual(len(record[m][phase]), size)
                    values.extend(record[m][phase])
                for branch in record[m]['probe'].values():
                    self.assertEqual(len(branch), CFG['continuations'])
                    values.extend(branch)
        self.assertEqual(len(values), 12368)
        self.assertEqual(len(set(values)), len(values))
        self.assertEqual(seed('base', PANEL[0], 'A', 0), 442379559130737022)
        args = ('base', PANEL[0], 'probe', 0, ['synthetic', 'free'])
        self.assertEqual(seed(*args), seed(*args))
        self.assertNotIn(seed(*args), values)

    def test_execution_requires_opt_in(self):
        for stage in (*run.GPU,'fetch'):
            cmd = [sys.executable,'-B',str(run.HERE/'run.py'),stage]
            r = subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual(r.returncode,2)
            self.assertIn('--execute-gpu',r.stderr)

    def test_identity_boundaries(self):
        original = load(run.REF/'engineering.json')
        run.verify_archived_acceptance(original)
        with self.assertRaises(ValueError):
            run.verify_acceptance(original)
        self.assertNotEqual(run.CODE, run.ARCHIVE_CODE)
        self.assertNotEqual(run.LOCK, run.ARCHIVE_LOCK)
        self.assertEqual(run.public_inputs()['lock'], run.LOCK)
        original['checks']['base']['lock'] = run.LOCK
        with self.assertRaises(ValueError):
            run.verify_archived_acceptance(original)

    def test_corrupt_acceptance(self):
        rec = load(run.REF/'engineering.json')
        rec['checks']['base']['flip'] = 1
        with self.assertRaises(ValueError):
            run.verify_archived_acceptance(rec)
        long = load(run.REF/'prorl.json')
        long['stages']['action']['same'] = False
        with self.assertRaises(ValueError):
            run.validate_long(long,'prorl',code=run.ARCHIVE_CODE)

    def test_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            models = root/'fake'
            work = root/'new'
            hashes = {}
            for m,name,_ in run.artifacts():
                p = models/m/name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(name)
                hashes.setdefault(m,{})[name] = sha(p)
            with self.assertRaises(ValueError):
                run.initialize(work,models)
            self.assertFalse(work.exists())
            with mock.patch.dict(CFG,artifacts=hashes):
                run.initialize(work,models)
                with self.assertRaises(FileExistsError):
                    run.initialize(work,models)
            self.assertFalse((work/'engine/checks/gpu_acceptance.json').exists())
            self.assertEqual(run.environment(work/'engine')['CUDA_VISIBLE_DEVICES'],'')
            with self.assertRaises(FileNotFoundError):
                run.execute(work,'select')
            (work/'engine/study.py').write_text('changed')
            with self.assertRaises(ValueError):
                run.verify_engine(work/'engine')

    def test_device_mapping(self):
        devices=run.device_map('2,5')
        with mock.patch.dict(os.environ,CUDA_VISIBLE_DEVICES='2,5'):
            run.allocation(devices)
            with self.assertRaises(ValueError):
                run.allocation(run.DEVICES)
        for spec in ('2,2','2','x,5','01,5'):
            with self.assertRaises(ValueError):
                run.device_map(spec)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            shutil.copytree(run.ENGINE/'checks',root/'checks')
            target=root/run.long_script(root,devices)
            self.assertIn("['2', '5']",target.read_text())
            compile(target.read_text(),str(target),'exec')
            self.assertEqual(sha(root/'checks/longbench.py'),run.STRESS)

    def test_partial_recovery(self):
        from study import freeze, seed, PANEL
        from pipeline import file
        tok=mock.Mock()
        tok.decode.return_value='x'
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            freeze(out/'identity.json',{'id':1})
            path=file(out,PANEL[0],'base','explore')
            rows=[dict(ids=[1,CFG['eos']],forced=0,logp=[-.1,-.1],stopped=True,text='x',
                       seed=seed('base',PANEL[0],'explore',i)) for i in range(8)]
            freeze(path,rows)
            inspect_run(out,tok,{'id':1})
            with self.assertRaises(ValueError):
                inspect_run(out,tok,{'id':2})
            with self.assertRaisesRegex(ValueError,'Invalid partial shard'):
                path.write_bytes(b'broken')
                inspect_run(out,tok,{'id':1})

    def test_length_and_values(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b = (Path(folder)/x for x in ('a','b'))
            a.write_text('val,log_d\n1,0.4\n')
            b.write_text('val,log_d\n1,0.4000000000000002\n')
            self.assertIsNone(bridge.match_csv(a,b))
            b.write_text('val,log_d\n1,0.4\n2,0.1\n')
            for p,q in ((a,b),(b,a)):
                self.assertEqual(bridge.match_csv(p,q),'length')
            b.write_text('val,log_d\n2,0.4\n')
            self.assertIn('val',bridge.match_csv(a,b))

    def test_changed_draws_never_get_old_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root/'export'
            fp = load(run.REF/'payloads.json')
            fp['base_A'] = 'different'
            with mock.patch.object(bridge,'catalog',return_value={}), \
                 mock.patch.object(bridge,'verify_run',return_value=(fp,{})), \
                 mock.patch.object(bridge,'rows',return_value={k:[] for k in bridge.COLUMNS}), \
                 mock.patch.object(bridge,'match_csv',return_value=None), \
                 mock.patch.object(bridge.shutil,'copyfile'), \
                 mock.patch.object(bridge,'attach_review') as labels:
                with mock.patch('builtins.print'):
                    self.assertEqual(bridge.bridge(root,dest),2)
                labels.assert_not_called()
                self.assertFalse(load(dest/'comparison.json')['archived_review_attached'])


if __name__=='__main__':
    main()
