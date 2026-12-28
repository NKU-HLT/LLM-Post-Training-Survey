"""Run from any directory with python -B reproduce.py [--out DIR]."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from collections import Counter
import argparse, csv, hashlib, json, re
from analysis_rg import Analysis, require, MODELS, BLOCKS

ROOT=Path(__file__).resolve().parent


def validate_inputs():
    files=(ROOT/'SHA256SUMS').read_text().splitlines()
    for row in files:
        h,name=row.split(maxsplit=1)
        p=ROOT/name
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==h,'Checksum failed: '+name)
    return len(files)


def display(x,want):
    if x is None:
        return 'null'
    if isinstance(x,str):
        return x
    if re.fullmatch(r'-?\d+',want):
        return str(int(x)) if x==int(x) else str(x)
    target=Decimal(want.lstrip('~'))
    # Stabilize binary noise at decimal ties (e.g., 18.125), then round only for display.
    value=Decimal(format(x,'.14g'))
    return str(value.quantize(target,rounding=ROUND_HALF_UP))


def compare(out,ref):
    section=None
    checked=[]
    for line in ref.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        if line.startswith('['):
            section=line[1:-1]
            continue
        key,*values=line.split()
        raw=out[section][key]
        raw=raw if isinstance(raw,list) else [raw]
        require(len(raw)==len(values),f'{section}.{key}: unexpected row length')
        for i,(x,expect) in enumerate(zip(raw,values),1):
            if expect=='_':
                continue
            got=display(x,expect)
            ok=got==expect if x is None or isinstance(x,str) else Decimal(got)==Decimal(expect.lstrip('~'))
            checked.append([section,key,i,expect,got,x,'PASS' if ok else 'FAIL'])
    require(bool(checked),'empty reference')
    return checked


def save_csv(p,head,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(head)
        w.writerows(rows)


def tables(out,folder,*,paper=True):
    def save(name,head,rows):
        save_csv(folder/(name+'.csv'),head.split(),rows)
    save('table_4','budget Base_pct ProRL_pct delta_pp low_pp high_pp',
         [[k,*v] for k,v in out['4'].items()])
    save('table_5','level pairs entry exit shared below D_shared',
         [[k,*v[:-1],v[-1] if v[-1] is not None else 'undefined'] for k,v in out['5'].items()])
    for n,h in [('C1','explore A B continuations total'),('C2','no_match not_single later consistent inconsistent unaligned'),
                ('C3','paths tokens max_abs_d_logP max_abs_d_logR')]:
        if n=='C1' and paper:
            h+=' generated_continuations excluded_continuations total_generated'
        if n=='C2' and paper:
            h+=' review_excluded'
        save('table_'+n,'model '+h,[[m,*out[n][m],*(out[n][m+'.generated'] if n=='C1' and paper else [])] for m in MODELS])
    d=out['C4']
    save('table_C4','model tokens p25 p50 p75 p95 parsed truncated conflicting main strict permissive changed',
         [[m,*d[m+'.tokens'],*d[m+'.checks']] for m in MODELS])
    save('table_C4_coverage','pair n00 n10 n01 n11',
         [[k,*d[k]] for k in ['A.models','B.models','base.A_B','prorl.A_B']])
    save('covered_prompts','model draws_per_prompt covered_prompts median_successes prompts_1_to_3 prompts_26_to_32',
         [[m,32,d[m+'.covered_rare_frequent'][0],d[m+'.posthoc.covered_median'],
           *d[m+'.covered_rare_frequent'][1:]] for m in MODELS])
    d=out['C5']
    save('table_C5','block model visits passes reach_pct success_mass_pct conditional_pct',
         [[b,m,*d[b+'.'+m]] for b in BLOCKS for m in MODELS])
    save('table_C5_decomposition','block scope n estimate_pp low_pp high_pp',
         [[b,k,100 if k=='full' else d[b+'.n'],*d[b+'.'+k]] for b in BLOCKS for k in ('full','joint','reach','success')])
    d=out['C6']
    save('table_C6','within_threshold level entry exit shared below prompts_entry prompts_exit prompts_shared prompts_below visits_shared visits_unresolved',
         [[str(e),k,*d[k+'.'+str(e)]] for e in (0.0001,0.001,0.01) for k in ['root','counting']])
    d=out['C7']
    save('table_C7','model sites per_arm free observed benchmark excluded wins ties losses median_reach mean_reach median_depth',
         [[m,*d[m+'.arms'],*d[m+'.wins_ties_losses'],*d[m+'.reach']] for m in MODELS])
    save('table_C7_contrasts','model contrast mean_pp boot_lo_pp boot_hi_pp fixed_lo_pp fixed_hi_pp',
         [[m,k,*d[m+'.'+k],*(d[m+'.'+k.replace('primary','fixed')] if k.startswith('primary') else ['',''])]
          for m in MODELS for k in ('primary.local','primary.arrival','supplement.replace','posthoc.free')])
    d=out['C8']
    save('table_C8','rule base_success prorl_success delta_pp low_pp high_pp joint_n reach_pp conditional_pp',
         [[r,*d[r]] for r in ['frozen','screened','reasoning','expanded']])
    save('table_C8_sites','model selection n local_pp low_pp high_pp',
         [[m,'reviewed' if paper else 'unreviewed',out['C7'][m+'.arms'][0],*out['C7'][m+'.primary.local']] for m in MODELS]+
         [[m,'matched_position',*d[m+'.matched']] for m in MODELS])
    if paper:
        save('section_7_4','model full zero_A excluded wins ties losses low_reach low_reach_wins',
             [[m,*out['7_4'][m+'.posthoc.funnel'],*out['7_4'][m+'.posthoc.low_reach']] for m in MODELS])
        save('appendix_C9','prompt model depth observed benchmark pm pb within_occupancy population_occupancy free_ok observed_ok benchmark_ok base_eval_ok prorl_eval_ok',
              [out['C9']['case']])
    else:
        save('screen_before_review','model full zero_A excluded low_reach low_reach_wins',
             [[m,*out['7_4'][m+'.pre_review_funnel'],*out['7_4'][m+'.low_reach']] for m in MODELS])
    save('figure_2','panel metric Base ProRL',
         [['a',k,*v[:2]] for k,v in out['4'].items()]+
         [['b',k,*[out['C5']['consistent.'+m][j] for m in MODELS]] for k,j in [('reach_pct',2),('conditional_pct',4),('joint_pct',3)]])
    save('figure_2c','root_measured root_shared selected_prefixes prompts base_only both prorl_only',
         [[out['5']['root'][0],out['5']['root'][3],*out['C6']['prefixes']]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'reproduced')
    p.add_argument('--verify-only',action='store_true',help='check all inputs and calculations without output files')
    args=p.parse_args()
    n=validate_inputs()
    analysis=Analysis(ROOT/'data')
    results=analysis.run()
    checks=compare(results,ROOT/'reference/paper.txt')
    # Check the post hoc medians separately from the original reference fields.
    for m,expected in [('base',3),('prorl',32)]:
        require(results['C4'][m+'.posthoc.covered_median']==expected,
                f'{m}: unexpected median success count on covered prompts')
    bad=[r for r in checks if r[-1]=='FAIL']
    report=[f'Inputs verified: {n}',f'Paper checks: {len(checks)-len(bad)}/{len(checks)}',
            ' '.join(f'{k}={v}' for k,v in Counter(c[0] for c in checks).items()),
            f'Paired bootstrap index matches: {len(analysis.I)}',
            'Post hoc median checks on covered prompts: 2/2',
            'Reference comparison uses manuscript precision. Full estimates are in results.json.',
            *[str(r) for r in bad], 'FAIL' if bad else 'PASS']
    if not args.verify_only:
        dest=args.out.resolve()
        for reserved in ('reference','data','tests'):
            require(not dest.is_relative_to(ROOT/reserved),'Output inside reserved path')
        require(dest!=ROOT,'Choose a separate output directory')
        dest.mkdir(parents=True,exist_ok=True)
        existing=list(dest.iterdir())
        require(not existing or (any((dest/n).is_file() for n in ('rg100_output.txt','.rg100_output')) and not any(x.is_symlink() for x in existing)),
                'Choose an empty output directory or a prior result directory')
        (dest/'rg100_output.txt').write_text('RG100 CPU analysis\n')
        (dest/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
        save_csv(dest/'verification.csv',['part','metric','position','reference','rounded','computed','status'],checks)
        save_csv(dest/'edge_classifications.csv','prompt level key token replay visits_only base_lower base_upper prorl_lower prorl_upper'.split(),analysis.evidence)
        tables(results,dest)
        (dest/'verification.txt').write_text('\n'.join(report)+'\n')
    print('\n'.join(report))
    if bad:
        raise SystemExit(1)


if __name__=='__main__':
    main()
