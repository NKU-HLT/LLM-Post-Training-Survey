"""Stage the public RG100 engine outside this distribution. Linux, Python 3.10+."""
import argparse
import re
import contextlib
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENGINE = HERE / 'engine'
REF = HERE / 'reference'
sys.path.insert(0, str(ENGINE))
from study import CFG, MODELS, PANEL, LOCK, load, check, digest, freeze, sha, seed
from pipeline import code_id, require
from acceptance import combine

DEVICES = {'base': '0', 'prorl': '1'}
GPU = ('accept', 'explore', 'replay', 'evaluate', 'probe')
CODE = '7aba176abc13e5dbe7373995d4d918a883299651f2ec8cbe8fb15c564843b9b8'
ARCHIVE_CODE = 'fac8e01f8400da45d079c0972ca0fc9a7a3f59439a2784e69a07aff1d42f1e29'
ARCHIVE_LOCK = '9169e696829f77c0f8ae1d08a7e307723c14ce8424b34373a60357d13d7dabfe'
ARCHIVE_IDENTITY = 'edb5fe8bd5f25f9e69b518bc517616c1945716eb966b18b6c9f204a46deb3ebe'
STRESS = 'bc37267326440cc6e74e231828de55c06b2ec6e4a8629a5a2d8e28df5e85f8f1'


def verify_engine(root):
    check(digest({p.name: sha(p) for p in root.glob('*.py')}) == CODE, 'engine changed')
    check(sha(root/'checks/longbench.py') == STRESS, 'stress test changed')
    for name in ('panel.json', 'protocol.json', 'PROTOCOL.md', 'seeds.json', 'SHA256SUMS'):
        check(sha(root/'design'/name) == sha(ENGINE/'design'/name), name)


def device_map(spec):
    parts=spec.split(',')
    check(len(parts)==2 and len(set(parts))==2 and all(re.fullmatch(r'0|[1-9][0-9]*',x) for x in parts),
          'provide two distinct numeric devices, e.g. --devices 2,3')
    return dict(zip(MODELS,parts))


def allocation(devices):
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        check(set(devices.values())<=set(visible.split(',')), 'requested GPU outside CUDA_VISIBLE_DEVICES')


def long_script(root,devices):
    # Only the standalone stress harness has a fixed device allow-list.
    # Keep the original file. Create a separately named, auditable adapter for remapped cards.
    if set(devices.values())==set(DEVICES.values()):
        return 'checks/longbench.py'
    src=(root/'checks/longbench.py').read_text()
    old="in ['0','1'],'single device'"
    check(src.count(old)==1,'unexpected stress harness')
    text=src.replace(old, "in "+repr(list(devices.values()))+",'single device'")
    path=root/'checks/longbench_devices.py'
    if not path.exists():
        with path.open('x') as f:
            f.write(text)
    check(path.read_text()==text,'stale device adapter')
    return 'checks/'+path.name


def validate_long(result, model, devices=DEVICES, *, code=CODE):
    check((result['model'], result['card'], result['code']) ==
          (model, devices[model], code), 'long-run identity')
    check(len(result['lengths']) == 16 and max(result['lengths']) >= 2048
          and result['zeros'] == result['flips'] == 0
          and result['max_log'] <= CFG['log_tol'], 'long replay')
    for stage in ('prefix', 'action'):
        s = result['stages'][stage]
        check(s['same'] and s['max_log'] <= CFG['log_tol'], stage)
    for arm in ('free', 'original', 'reference'):
        check(result['arms'][arm]['max_log'] <= CFG['log_tol'], arm)


def verify_acceptance(record, devices=DEVICES):
    check(device_map(','.join(devices[m] for m in MODELS))==devices,'device IDs')
    check(record == combine(record['checks']) and record['devices'] == devices
          and (record['batch'], record['context']) == (16, 8448), 'engineering seal')


def public_inputs():
    original = load(REF/'inputs.json')
    check(original['lock'] == ARCHIVE_LOCK, 'archived design')
    return dict(original, lock=LOCK)


def verify_archived_acceptance(record):
    # Check the original identities before applying the public engineering tests.
    def adapt(item):
        check((item['lock'], item['code']) == (ARCHIVE_LOCK, ARCHIVE_CODE),
              'unexpected collection identity')
        return dict(item, lock=LOCK, code=CODE)
    public = adapt(record)
    public['checks'] = {m: adapt(x) for m, x in record['checks'].items()}
    verify_acceptance(public)


def audit():
    verify_engine(ENGINE)
    for name in ('panel.json', 'protocol.json'):
        check(sha(ENGINE/'design'/name) == sha(HERE.parent/'data'/name), 'CPU design ' + name)
    check(code_id() == CODE and public_inputs()['lock'] == LOCK, 'design')
    check(len(PANEL) == 100 and len({c['stratum'] for c in PANEL}) == 7, 'panel')
    check(len({seed(m,c,k,i) for m in MODELS for c in PANEL
               for k,n in CFG['draws'].items() for i in range(n)}) == 8000, 'seed reuse')
    verify_archived_acceptance(load(REF/'engineering.json'))
    for m in MODELS:
        validate_long(load(REF/(m+'.json')), m, code=ARCHIVE_CODE)


def artifacts():
    for m, files in CFG['artifacts'].items():
        for name, expected in files.items():
            yield m, name, expected


def fetch(folder):
    """Use pinned Hub snapshots. Only called on explicit network opt-in."""
    from huggingface_hub import hf_hub_download
    folder.mkdir(parents=True, exist_ok=True)
    for m, name, expected in artifacts():
        repo, rev = CFG['models'][m]
        path = folder/m/name
        if not path.exists():
            hf_hub_download(repo, filename=name, revision=rev, local_dir=str(folder/m))
        check(sha(path) == expected, 'wrong model artifact ' + str(path))


def initialize(work, models, devices=DEVICES):
    # Only six named inputs are visible to Transformers, even if the user has a full snapshot.
    for m, name, expected in artifacts():
        check(sha(models/m/name) == expected, 'model artifact ' + m + '/' + name)
    work.mkdir(parents=True, exist_ok=False)
    root = work/'engine'
    for src in [*ENGINE.glob('*.py'), *(ENGINE/'design').glob('*'), ENGINE/'checks/longbench.py']:
        dst = root/src.relative_to(ENGINE)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    target = work/'rg_matched/models'
    for m, name, _ in artifacts():
        (target/m).mkdir(parents=True, exist_ok=True)
        (target/m/name).symlink_to((models/m/name).resolve(strict=True))
    freeze(target/'revisions.json', CFG['models'])
    freeze(work/'workspace.json', dict(code=CODE, lock=LOCK, devices=devices))
    verify_engine(root)


def environment(root, model=None, devices=DEVICES):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=devices[model] if model else '', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    for key, rel in [('TMPDIR','tmp'), ('XDG_CACHE_HOME','cache'), ('MPLCONFIGDIR','cache/mpl'),
                     ('HF_HOME','cache/hf'), ('CUDA_CACHE_PATH','cache/cuda'),
                     ('TORCH_EXTENSIONS_DIR','cache/extensions')]:
        (root/rel).mkdir(parents=True, exist_ok=True)
        env[key] = str(root/rel)
    if model:
        home = env.setdefault('CUDA_HOME', '/usr/local/cuda-12.8')
        env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None,[home+'/lib64',env.get('LD_LIBRARY_PATH')]))
    return env


def execute(work, stage):
    root = work/'engine'
    checks = root/'checks'
    out = root/'runs/formal'
    info=load(work/'workspace.json')
    devices=device_map(','.join(info['devices'][m] for m in MODELS))
    if stage in GPU:
        allocation(devices)
    check(load(work/'workspace.json') == dict(code=CODE, lock=LOCK, devices=devices), 'workspace')
    verify_engine(root)

    def cpu(*args):
        subprocess.run([sys.executable, '-B', *args], cwd=root, env=environment(root), check=True)

    def pair(label, commands):
        with contextlib.ExitStack() as stack:
            jobs = {}
            for m in commands:
                log = stack.enter_context((work/(label+'-'+m+'.log')).open('a'))
                print(label, m, log.name, flush=True)
                jobs[m] = stack.enter_context(subprocess.Popen(
                    [sys.executable,'-B','-u', *commands[m]], cwd=root, env=environment(root,m,devices),
                    stdout=log, stderr=subprocess.STDOUT))
            codes = {m:p.wait() for m,p in jobs.items()}
            check(not any(codes.values()), f'{label} failed {codes}, inspect logs before resuming')

    if stage == 'status':
        return cpu('pipeline.py','status')
    if stage == 'check':
        cpu('-c', 'from study import *; freeze(ROOT/"checks"/"inputs.json",preflight())')
        check(load(checks/'inputs.json') == public_inputs(), 'input IDs')
        cpu('-m','unittest','test_cpu','test_graph')
        cpu('test_scale.py')
        return freeze(checks/'cpu_pass.json', dict(code=CODE, lock=LOCK))

    check(load(checks/'cpu_pass.json') == dict(code=CODE, lock=LOCK), 'run check first')
    check(load(checks/'inputs.json') == public_inputs(), 'input IDs')
    if stage == 'accept':
        cpu('-c', 'from study import *; check(preflight()==load(ROOT/"checks"/"inputs.json"),"inputs")')
        check(not out.exists(), 'use a new workspace to repeat acceptance after exploration')
        smoke = checks/('engineering_'+CODE[:16]+'_16_8448')
        missing = [m for m in MODELS if not (smoke/(m+'.json')).exists()]
        if missing:
            pair('smoke', {m:['acceptance.py','--model',m,'--execute-gpu'] for m in missing})
        verify_acceptance(combine({m:load(smoke/(m+'.json')) for m in MODELS}),devices)
        # Stress reports contain wall times. Reuse completed immutable reports on resume.
        for m in MODELS:
            path = checks/'long_run'/(m+'.json')
            if path.exists():
                validate_long(load(path),m,devices)
        missing = [m for m in MODELS if not (checks/'long_run'/(m+'.json')).exists()]
        if missing:
            pair('long', {m:[long_script(root,devices),m,'--engineering-only'] for m in missing})
    for m in MODELS:
        validate_long(load(checks/'long_run'/(m+'.json')),m,devices)
    if stage == 'accept':
        cpu('acceptance.py','--seal')
    verify_acceptance(load(checks/'gpu_acceptance.json'),devices)
    if stage == 'accept':
        return
    if stage=='recover':
        check((out/'identity.json').exists(),'no formal run to recover')
    if out.exists():
        cpu(str(HERE/'resume.py'),str(work))
    if stage=='recover':
        print('Recovery checks complete. No generation requested.')
        return
    if stage in ('select','analyze'):
        cpu('-c', 'from study import *; check(preflight()==load(ROOT/"checks"/"inputs.json"),"inputs")')
        return cpu('pipeline.py', stage)
    if stage == 'probe':
        for phase in ('A','B'):
            require(out,phase)
    pair(stage,{m:['pipeline.py',stage,'--model',m,'--execute-gpu'] for m in MODELS})


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['audit','fetch','init','status','recover','check','select','analyze',*GPU])
    p.add_argument('--work',type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--devices',help='init only, Base and ProRL GPU indices (default 0,1)')
    p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--download',action='store_true')
    a = p.parse_args()
    if a.devices is not None and a.stage!='init':
        p.error('devices are assigned once during init')
    if (a.stage in GPU) != a.execute_gpu or (a.stage=='fetch') != a.download:
        p.error('GPU stages require --execute-gpu. Only fetch accepts and requires --download.')
    if (a.stage in ('init','fetch')) != bool(a.models) or (a.stage not in ('audit','fetch')) != bool(a.work):
        p.error('init needs --models and --work, fetch needs --models, audit needs neither, other stages need --work')
    for path in (a.work,a.models):
        if path and path.resolve().is_relative_to(HERE.parent):
            p.error('keep models and run workspaces outside the reproduction package')
    if sys.flags.optimize or os.environ.get('PYTHONOPTIMIZE'):
        p.error('Do not disable assertions during reproduction')
    audit()
    if a.stage == 'audit':
        print('PASS public code, protocol, CPU panel, 8000 seeds and reference engineering records')
    elif a.stage == 'fetch':
        fetch(a.models.resolve())
    elif a.stage == 'init':
        devices=device_map('0,1' if a.devices is None else a.devices)
        allocation(devices)
        initialize(a.work.resolve(),a.models.resolve(),devices)
    else:
        work = a.work.resolve(strict=True)
        with (work/'workspace.json').open() as lock:
            if a.stage != 'status':
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(work,a.stage)


if __name__ == '__main__':
    main()
