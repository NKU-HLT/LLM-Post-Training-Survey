"""Analyze a new paired run or its exported observation directory without original judgments."""
import argparse
import json
import os
from pathlib import Path
from compare_run import (audit, check, catalog, verify_run, export_observations, HERE,
                         ENGINE, COLUMNS, sha, reproduce)


def analyze(source, dest):
    source, dest = source.resolve(strict=True), dest.resolve()
    check(not dest.is_relative_to(source) and not dest.is_relative_to(HERE.parent),
          'choose a new directory outside the run and the package')
    audit()
    raw = (source/'identity.json').exists()
    dest.mkdir(parents=True,exist_ok=False)
    if raw:
        spec = catalog(source)
        fingerprints,_ = verify_run(source,dest)
        data = dest/'data'
        data.mkdir()
        export_observations(source,data,spec)
    else:
        data = source
        fingerprints = None
    for name in ('panel.json','protocol.json'):
        check(sha(data/name)==sha(ENGINE/'design'/name), 'not the frozen design: '+name)
    files = [name+'.csv' for name in COLUMNS]+['panel.json','protocol.json','indices.json.gz']
    report = dict(mode='analyze-new',raw_checked=raw,archived_labels_used=False,
                  input_hashes={f:sha(data/f) for f in files},raw_hashes=fingerprints,
                  omitted=['manual or AI review','archived LC49/LC99 exclusions','LC31 influence','archived worked example'])
    analysis = reproduce.Analysis(data,paper=False)
    result = analysis.run()
    reproduce.tables(result,dest,paper=False)
    reproduce.save_csv(dest/'edge_classifications.csv',
        'prompt level key token replay visits_only base_lower base_upper prorl_lower prorl_upper'.split(),
        analysis.evidence)
    for name,content in [('results',result),('provenance',report)]:
        (dest/(name+'.json')).write_text(json.dumps(content,indent=2,allow_nan=False,
                                                   default=lambda x:x.item())+'\n')
    print('Fresh estimates only. No paper comparison or original review labels.')
    print('Sites',len(analysis.sites),'edges',len(analysis.evidence),'paired resamples',len(analysis.I))


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    analyze(args.source,args.destination)
