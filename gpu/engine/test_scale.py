"""Isolated CPU simulation with synthetic labels and short sequences, no experiment data."""
import os
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
    raise SystemExit('CPU only')
from test_cpu import Fake,testcase
from study import MODELS,PANEL,get_tokenizer,freeze,load
from pipeline import execute_case,file,select_all,catalog
from report import analyze
from tempfile import TemporaryDirectory
from pathlib import Path

if __name__=='__main__':
    tok=get_tokenizer()
    simulator=Fake(tok)
    cases=[dict(testcase(),id=f'SIM{i}',stratum=c['stratum']) for i,c in enumerate(PANEL)]
    with TemporaryDirectory() as td:
        out=Path(td)
        freeze(out/'identity.json',dict(mode='synthetic'))
        for c in cases:
            for m in MODELS:
                freeze(file(out,c,m,'explore'),execute_case(simulator,tok,out,c,m,'explore'))
        assert select_all(out,tok,cases)==17600
        manifest=catalog(out)
        for c in cases:
            for m in MODELS:
                for stage in ('A','B','replay','probe'):
                    freeze(file(out,c,m,stage),execute_case(simulator,tok,out,c,m,stage,manifest[c['id']]))
        report=analyze(out,manifest,tok,cases)
        assert report['task']['0.001']['counts']['shared']==200
        assert report['base']['eligible_all']['eligible']==100
        assert report['delta_rate']['mean']==0
        assert report['task']['0.001']['D_shared']['value']==0
        assert len(load(out/'details'/'indices.json.gz'))==10000
        print('PASS synthetic only: 100 cases, 17600 streams, 10000 paired resamples')
