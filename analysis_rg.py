"""Numerical reconstruction from per-draw and per-edge observations. No reference results imported."""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from math import comb, sqrt, exp, log
import csv, gzip, json
import numpy as np
from checks_rg import validate, validate_review, REVIEW_EXCLUSIONS, EXCLUDED_PREFIXES

MODELS = ('base','prorl')
BLOCKS = ('consistent','inconsistent','unidentified')
ARMS = ('free','observed','benchmark')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(None)
def exact(x,n,alpha=.05):
    """Two-sided Clopper-Pearson. Invert the binomial tails without SciPy."""
    def lower(k):
        if not k:
            return 0.
        lo,hi=0.,1.
        for _ in range(65):
            p=(lo+hi)/2
            tail=sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k,n+1))
            if tail<alpha/2:
                lo=p
            else:
                hi=p
        return (lo+hi)/2
    return lower(x),1-lower(n-x)


def normal(mean,variance):
    half=1.96*sqrt(variance)
    return [100*(mean-half),100*(mean+half)]


def interval(values):
    defined=values[np.isfinite(values)]
    return np.percentile(defined,[2.5,97.5]).tolist() if defined.size else [None,None]


def passk(counts,k):
    return np.array([1-comb(32-int(c),k)/comb(32,k) for c in counts])


def visit_label(bounds, eps):
    (lo0,hi0),(lo1,hi1)=bounds
    if hi0<eps<=lo1:
        return 'entry'
    if hi1<eps<=lo0:
        return 'exit'
    if min(lo0,lo1)>=eps:
        return 'shared'
    if max(hi0,hi1)<eps:
        return 'below'
    return 'unresolved'


def four_way(a,b):
    counter=Counter(zip(a>0,b>0))
    return [counter[key] for key in [(0,0),(1,0),(0,1),(1,1)]]


class Analysis:
    def __init__(self,data,*,paper=True):
        self.paper=paper
        self.data=Path(data)
        self.cfg=json.loads((self.data/'protocol.json').read_bytes())
        self.panel=json.loads((self.data/'panel.json').read_bytes())
        self.ids={p['id']:i for i,p in enumerate(self.panel)}
        self.target={p['id']:p['count'] for p in self.panel}
        self.I=np.array(json.loads(gzip.decompress((self.data/'indices.json.gz').read_bytes())),int)
        rng=np.random.default_rng(self.cfg['bootstrap_seed'])
        require(self.I.shape==(self.cfg['bootstrap'],100) and len(self.ids)==100,'panel size')
        for name in sorted({p['stratum'] for p in self.panel}):
            ix=[i for i,p in enumerate(self.panel) if p['stratum']==name]
            expected=rng.choice(ix,(len(self.I),len(ix)))
            require(np.array_equal(self.I[:,ix],expected),'paired index mismatch: '+name)
        self.out=defaultdict(dict)
        self.ev=self.rows('evaluation')
        self.sites=self.rows('sites')
        self.cont=self.rows('continuations')
        self.edges=self.rows('edges')
        self.evidence=[]

    def rows(self,name):
        with (self.data/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))

    def estimate(self,x,scale=100):
        """Return mean, lower, upper. Missing sites stay missing in each replicate."""
        x=np.asarray(x,dtype=float)
        require(x.shape==(100,),'unpaired statistic')
        if not np.any(np.isfinite(x)):
            return [None]*3
        draws=x[self.I]
        keep=np.isfinite(draws).any(axis=1)
        return [float(np.nanmean(x)*scale),*interval(np.nanmean(draws[keep],axis=1)*scale)]

    def run(self):
        validate(self,MODELS,ARMS)
        self.original_sites, self.original_cont = self.sites, self.cont
        self.replay = self.rows('replay')
        if self.paper:
            self.apply_position_review()
        self.allocation()
        self.answers()
        self.blocks()
        self.support()
        self.interventions()
        if self.paper:
            self.paper_checks()
            self.audit()
        return dict(self.out)

    def apply_position_review(self):
        """After full raw integrity checks, filter the paired replay and linked probes only."""
        keys = {(q, m, k) for q, m, _, k in REVIEW_EXCLUSIONS}
        excluded = [r for r in self.replay if (r['prompt'], r['key']) in EXCLUDED_PREFIXES]
        require(len(excluded) == 2 and {(r['prompt'],r['source'],r['key']) for r in excluded} == keys,
                'review does not match the archived source paths')
        self.replay = [r for r in self.replay if r not in excluded]
        self.edges = [r for r in self.edges if (r['prompt'],r['key']) not in EXCLUDED_PREFIXES]
        affected = {(r['model'],r['prompt']) for r in self.sites
                    if (r['prompt'],r['model'],r['draw'],r['key']) in REVIEW_EXCLUSIONS}
        require(affected == {('prorl','LC99')}, 'intervention site mismatch')
        # validate() enforces at most one site per (model, prompt).
        self.sites = [r for r in self.sites if (r['model'],r['prompt']) not in affected]
        self.cont = [r for r in self.cont if (r['model'],r['prompt']) not in affected]
        require(len(self.original_cont)-len(self.cont)==48, 'expected three excluded arms')
        self.out['C8']['position_review'] = [len(self.replay)+len(excluded),len(excluded),len(self.replay)]

    def allocation(self):
        selection=self.rows('selection')
        replay=self.replay if self.paper else self.rows('replay')
        if self.paper:
            for q,m,draw,key in REVIEW_EXCLUSIONS:
                r, = [x for x in selection if (x['prompt'],x['model'],x['draw'])==(q,m,draw)]
                require(r['reason']=='selected', 'position was not selected')
                r['reason']='review_excluded'

        for m in MODELS:
            e=[x for x in selection if x['model']==m]
            ev=Counter(x['phase'] for x in self.ev if x['model']==m)
            draws=[len(e),ev['A'],ev['B'],sum(x['model']==m for x in self.cont)]
            self.out['C1'][m]=draws+[sum(draws)]
            if self.paper:
                raw=sum(x['model']==m for x in self.original_cont)
                self.out['C1'][m+'.generated']=[raw,raw-draws[-1],sum(draws[:3])+raw]
            why=Counter(x['block'] if x['reason']=='selected' else x['reason'] for x in e)
            self.out['C2'][m]=[why[k] for k in ('unidentified','not_single_digit','later_eligible','correct','incorrect','unaligned')]
            if self.paper:
                self.out['C2'][m].append(why['review_excluded'])
            r=[x for x in replay if x['source']==m]
            require(len(r)==why['correct']+why['incorrect'],'candidate mismatch')
            worst=max((float(x['max_log']) for x in r), default=None)
            require(worst is None or worst<=self.cfg['log_tol'],'replay drift')
            self.out['C3'][m]=[len(r),sum(int(x['depth'])+1 for x in r),worst,max((float(x['reach_gap']) for x in r),default=None)]
        self.out['C1']['all_draws']=sum(self.out['C1'][m][-1] for m in MODELS)
        if self.paper:
            self.out['C1']['all_generated']=sum(self.out['C1'][m+'.generated'][-1] for m in MODELS)

    def answers(self):
        hits=np.zeros((2,2,100),int)
        self.hits=hits
        for m,model in enumerate(MODELS):
            rows=[r for r in self.ev if r['model']==model]
            require(len({(r['prompt'],r['phase'],r['draw']) for r in rows})==len(rows)==3200,'evaluation IDs')
            for r in rows:
                hits[m,('A','B').index(r['phase']),self.ids[r['prompt']]]+=int(r['ok'])
            a,b=hits[m]
            lengths=np.array([int(r['length']) for r in rows])
            d=self.out['C4']
            d[model+'.tokens']=[int(lengths.sum()),*np.percentile(lengths,[25,50,75,95])]
            d[model+'.checks']=[sum(int(x[k]) for x in rows) for k in ('parsed','truncated','conflict','ok','strict','loose','changed')]
            d[model+'.A_B']=four_way(a,b)
            # Section 4.5.2: pool A and B, then select covered prompts separately for each checkpoint.
            counts=a+b
            covered=counts[counts>0]
            d[model+'.covered_rare_frequent']=[len(covered),int((covered<=3).sum()),int((covered>=26).sum())]
            d[model+'.posthoc.covered_median']=float(np.median(covered)) if len(covered) else None
            d[model+'.switches']=int(((a>0)!=(b>0)).sum())
        for i,name in enumerate(('A','B')):
            d[name+'.models']=four_way(*hits[:,i])
        n=hits.sum(axis=1)
        d['jointly_covered']=int(((n>0).all(axis=0)).sum())
        d['token_ratio']=d['prorl.tokens'][0]/d['base.tokens'][0]
        delta={}
        for k in [1,8,16]:
            base,pro=[passk(z,k) for z in n]
            delta[k]=pro-base
            self.out['4']['pass@'+str(k)]=[base.mean()*100,pro.mean()*100,*self.estimate(delta[k])]
        self.out['appendix_C2']['fixed_pass1_ci']=normal(delta[1].mean(),np.sum(n/32*(1-n/32))/31/100**2)
        d['posthoc.change_16_minus_1']=self.estimate(delta[16]-delta[1])
        star=np.array([p['target']=='starfish' for p in self.panel])
        for tag,mask in [('starfish',star),('other',~star)]:
            d[tag]=[mask.sum(),32*mask.sum(),*n[:,mask].sum(axis=1),*self.estimate(np.where(mask,delta[1],np.nan))]

    def blocks(self):
        for rule in ('frozen','screened','reasoning','expanded'):
            x=np.zeros((2,100,3,2),int)
            for r in self.ev:
                b=2 if not r[rule] else int(int(r[rule])!=self.target[r['prompt']])
                x[MODELS.index(r['model']),self.ids[r['prompt']],b]+=[1,int(r['ok'])]
            require(np.all(x[:,:,:,0].sum(2)==32),'block coverage')
            a=x.sum(axis=1)
            for b,name in enumerate(BLOCKS):
                visits,passed=x[:,:,b].transpose(2,0,1)
                both=(visits>0).all(axis=0)
                mean_r=visits.mean(axis=0)/32
                q=np.divide(passed,visits,where=visits>0,out=np.full((2,100),np.nan))
                gap=(passed[1]-passed[0])/32
                dt=(visits[1]-visits[0])/32*q.mean(0)
                dq=(q[1]-q[0])*mean_r
                require(np.allclose((dt+dq)[both],gap[both]),'Eq. 11')
                if rule=='frozen':
                    d=self.out['C5']
                    for i,m in enumerate(MODELS):
                        v,s=a[i,b]
                        d[name+'.'+m]=[v,s,v/32,s/32,100*s/v if v else None]
                    d[name+'.n']=both.sum()
                    for tag,z in [('full',gap),('joint',np.where(both,gap,np.nan)),('reach',dt),('success',dq)]:
                        d[name+'.'+tag]=self.estimate(z)
                    d[name+'.net_counts']=[(passed[1]-passed[0]).sum(),(passed[1]-passed[0])[both].sum(),
                        ((visits[0]==0)&(visits[1]>0)).sum(),(visits.sum(axis=0)==0).sum()]
                if b==0:
                    if rule=='frozen':
                        self.out['C5']['posthoc.overlap']=[sum(both[self.ids[r['prompt']]] for r in self.sites
                                                              if r['model']==m) for m in MODELS]
                    self.out['C8'][rule]=[*passed.sum(1),*self.estimate(gap),both.sum(),np.nanmean(dt)*100 if both.any() else None,np.nanmean(dq)*100 if both.any() else None]
                    self.out['C8'][rule+'.unidentified']=a[:,2,0].tolist()
            if rule=='frozen':
                self.out['C5']['block_tv']=self.estimate(abs(x[1,:,:,0]-x[0,:,:,0]).sum(1)/64,1)
                self.out['C5']['pass_difference']=a[1,:,1].sum()-a[0,:,1].sum()


    def support(self):
        grouped=defaultdict(dict)
        histories={}
        for r in self.edges:
            key=(r['prompt'],r['key'],r['token'])
            grouped[key][r['model']]=r
            if key[1]!='root':
                histories.setdefault(key[:2],{})[r['model']]=bool(r['log_R'])
        require(len(grouped)*2==len(self.edges),'incomplete edge pairs')
        shared_paths=Counter(tuple(h[m] for m in MODELS) for h in histories.values())
        d=self.out['C6']
        d['prefixes']=[len(histories),len({k[0] for k in histories}),shared_paths[True,False],
                       shared_paths[True,True],shared_paths[False,True]]
        alpha=.05/(2*len(grouped))
        main=self.cfg['primary_threshold']
        for level in ['root','counting']:
            pairs=[rows for (_,key,_),rows in grouped.items() if (key=='root')==(level=='root')]
            ids=np.array([self.ids[p['base']['prompt']] for p in pairs],dtype=int)
            logs=np.array([[float(p[m]['log_d'] or '-inf') for p in pairs] for m in MODELS])
            bounds=np.array([[exact(int(p[m]['hits']),32,alpha) for p in pairs] for m in MODELS]).reshape(2,len(pairs),2)
            # Classify using logs, even when a positive probability underflows in ordinary arithmetic.
            x,y=np.exp(logs)
            for eps in self.cfg['thresholds']:
                a,b=logs>=log(eps)
                masks=[~a&b,a&~b,a&b,~a&~b]
                counts=[z.sum() for z in masks]
                nprompts=[len(set(ids[z])) for z in masks]
                resolved=(bounds[:,:,0]>=eps)|(bounds[:,:,1]<eps)
                confirmed=np.all(bounds[:,:,0]>=eps,axis=0)
                d[f'{level}.{eps}']=counts+nprompts+[confirmed.sum(),(~resolved.all(0)).sum()]
                if eps!=main:
                    continue
                entry,exit_,h,below=masks

                def totals(z):
                    return np.bincount(ids,weights=z,minlength=100)
                for tag,z in [('M_entry',(y-x)*entry),('M_exit',(x-y)*exit_),('M_shared',abs(x-y)*h)]:
                    d[level+'.'+tag]=self.estimate(totals(z),1)
                c0,c1=totals(x*h),totals(y*h)
                d[level+'.shared_mass']=[c0.mean(),c1.mean()]
                tv=None
                if h.any():
                    tv=.5*abs(x[h]/sum(x[h])-y[h]/sum(y[h])).sum()
                    # Resample prompts as units. Multiplicity also multiplies each retained edge.
                    weights=np.zeros(self.I.shape,dtype=int)
                    np.add.at(weights,(np.arange(len(weights))[:,None],self.I),1)
                    norm0=(weights*c0).sum(1)
                    norm1=(weights*c1).sum(1)
                    ok=(norm0>0)&(norm1>0)
                    dist=np.zeros(ok.sum())
                    for u,v,j in zip(x[h],y[h],ids[h]):
                        dist+=.5*weights[ok,j]*abs(u/norm0[ok]-v/norm1[ok])
                    d[level+'.D_shared']=[tv,*interval(dist)]
                    d[level+'.undefined']=int((~ok).sum())
                else:
                    d[level+'.D_shared']=[None,None,None]
                    d[level+'.undefined']=len(self.I)
                self.out['5'][level]=[len(pairs),*counts,tv]
                if level=='root':
                    within=[]
                    for i in range(100):
                        mask=h&(ids==i)
                        if mask.sum()>1:
                            within.append(.5*abs(x[mask]/c0[i]-y[mask]/c1[i]).sum())
                    d['within']=[len(within),np.median(within) if within else None]
                    d['effective']=[sum(a),sum(b)]
                    d['minimum']=[min(z[z>0]) for z in (x,y)]
                    for m,z in zip(MODELS,(x,y)):
                        words=Counter()
                        for pair,v in zip(pairs,z):
                            words[pair[m]['root_word'] or 'ID_'+pair[m]['token']]+=v
                        word,value=words.most_common(1)[0]
                        d[m+'.top_token']=[word,value]
                else:
                    d['max_prorl']=max(y,default=None)
                    for m in MODELS:
                        reason=Counter(p[m]['reason'] for p in pairs)
                        d[m+'.reasons']=[reason[k] for k in ('first','history','masked','low','effective')]
                        d[m+'.hits']=sum(int(p[m]['hits']) for p in pairs)
                for j,p in enumerate(pairs):
                    e=p['base']
                    label=next(l for l,mask in zip(('entry','exit','shared','below'),masks) if mask[j])
                    self.evidence.append([e['prompt'],level,e['key'],e['token'],label,
                        visit_label(bounds[:,j],eps),*bounds[:,j,:].flatten()])

    def paper_checks(self):
        # These observations are specific to the archived run, never gates on a new study.
        replay=self.replay
        require(len(replay)==len({(x['prompt'],x['key']) for x in replay}),'paper prefix overlap')
        rows=[r for r in self.evidence if r[1]=='counting']
        zeros={(r['prompt'],r['key'],r['token']):r['first_zero'] for r in self.edges if r['model']=='prorl'}
        require(all(zeros[q,k,t]=='0' for q,_,k,t,v,*_ in rows if v=='exit'),'paper exit cause')
        require(len(rows)==287 and len(replay)==197,'reviewed position/edge count')

    def interventions(self):
        outcomes=defaultdict(list)
        for row in self.cont:
            outcomes[row['model'],row['prompt'],row['arm']].append(int(row['ok']))
        require(len(outcomes)==3*len(self.sites) and all(len(v)==16 for v in outcomes.values()),'arms')
        example=min(self.sites,default=None,key=lambda r:(self.ids[r['prompt']],MODELS.index(r['model'])))
        for i,m in enumerate(MODELS):
            sites=[s for s in self.sites if s['model']==m]
            idx=np.array([self.ids[s['prompt']] for s in sites],dtype=int)
            require(len(idx)==len(set(idx)),'duplicate sites')
            q=np.array([[sum(outcomes[m,s['prompt'],arm]) for s in sites] for arm in ARMS])/16
            f,o,b=q
            R=np.exp([float(s['logR']) for s in sites])
            pm,pb=[np.array([float(s[k]) for s in sites]) for k in ('pm','pb')]
            depth=np.array([int(s['depth']) for s in sites])
            local=b-o
            arrival=R*(b-f)
            replacement=R*pm*local
            def stat(values,mask=None):
                z=np.full(100,np.nan)
                if mask is None:
                    mask=np.ones(len(idx),bool)
                z[idx[mask]]=values[mask]
                return self.estimate(z)
            def fixed(diff,control,factor):
                var=(b*(1-b)+control*(1-control))*factor**2/15
                return normal(diff.mean(),var.sum()/len(idx)**2) if sites else [None,None]
            def put(k,v,part='C7'):
                self.out[part][m+'.'+k]=v
            put('arms',[len(idx),16*len(idx),*(q*16).sum(1).astype(int),(pb==0).sum()])
            put('ineligible',len(self.ids)-len(idx))
            put('wins_ties_losses',[(local>0).sum(),(local==0).sum(),(local<0).sum()])
            put('reach',[np.median(R),R.mean(),np.median(depth)] if sites else [None]*3)
            put('primary.local',stat(local))
            put('primary.arrival',stat(arrival))
            put('supplement.replace',stat(replacement))
            put('posthoc.free',stat(b-f))
            put('fixed.local',fixed(local,o,1))
            put('fixed.arrival',fixed(arrival,f,R))
            put('boundary',int(((b*(1-b)==0)&(o*(1-o)==0)).sum()))
            a0=self.hits[i,0]==0
            selected=a0[idx]
            put('zero_A',[a0.sum(),16*a0.sum(),self.hits[i,1,a0].sum(),selected.sum(),*stat(local,selected)])
            matched=np.array([s['offset']==s['expanded_offset'] for s in sites],bool)
            earlier=np.array([int(s['expanded_offset'])<int(s['offset']) for s in sites],bool)
            same=np.array([s['observed_value']==s['expanded_value'] for s in sites],bool)
            put('matched',[matched.sum(),*stat(local,matched)],'C8')
            put('earlier',[earlier.sum(),(earlier&same).sum()],'C8')
            for segment in ['final','reasoning']:
                mask=np.array([s['segment']==segment for s in sites],bool)
                put(segment,[mask.sum(),*(q[:,mask]*16).sum(1).astype(int),
                             local[mask].mean()*100 if mask.any() else None],'C8')
            excluded=selected&(pb==0)
            if not self.paper:
                put('pre_review_funnel',[len(idx),selected.sum(),excluded.sum()],'7_4')
                put('low_reach',[(R<self.cfg['primary_threshold']).sum(),
                    ((R<self.cfg['primary_threshold'])&(local>0)).sum()],'7_4')
                continue
            self.paper_sites(m,sites,selected,excluded,R,depth,pm,pb,idx,q,stat,put,example)

    def paper_sites(self,m,sites,selected,excluded,R,depth,pm,pb,idx,q,stat,put,example):
        f,o,b=q
        local=b-o
        arrival=R*(b-f)
        post=excluded
        low=R<self.cfg['primary_threshold']
        put('posthoc.funnel',[len(idx),selected.sum(),post.sum(),
            (local[post]>0).sum(),(local[post]==0).sum(),(local[post]<0).sum()],'7_4')
        put('posthoc.low_reach',[low.sum(),(low&(local>0)).sum()],'7_4')
        put('bound_pp',R.mean()*100,'7_4')
        if m=='prorl':
            j=next(j for j,s in enumerate(sites) if s['prompt']=='LC31')
            put('LC31',[depth[j],R[j],pm[j],*(q[:,j]*16).astype(int),arrival[j]/arrival.sum()*100])
            put('LC31.exact_ci',[100*x for n in (b[j],o[j]) for x in exact(int(n*16),16)])
            keep=np.arange(len(R))!=j
            put('posthoc.exclude31',[keep.sum(),*stat(b-f,keep),*stat(arrival,keep)])
        else:
            put('two_largest_percent',100*np.sort(arrival)[-2:].sum()/arrival.sum())
        if m==example['model']:
            j=sites.index(example)
            occ=R[j]*pm[j]
            self.out['C9']['case']=[example['prompt'],m,depth[j],int(example['observed_value']),
                self.target[example['prompt']],pm[j],pb[j],occ,occ/len(self.panel),
                *(q[:,j]*16).astype(int),*self.hits[:,:,idx[j]].sum(1)]
            self.out['C9']['exact_ci']=[100*v for v in exact(int(b[j]*16),16)]


    def audit(self):
        d=self.out['C8']
        answers=self.rows('answers')
        counts=self.rows('counts')
        locked=json.loads((self.data/'locked.json').read_text())
        def key(r):
            return r['model'],r['prompt'],r['phase'],r['index']
        def ids(rows):
            return set(map(key,rows))
        actual={(r['model'],r['prompt'],r['phase'],r['draw']):r for r in self.ev}
        actual.update({(r['model'],r['prompt'],'probe_'+r['arm'],r['draw']):r for r in self.original_cont})
        validate_review(self,locked,answers,counts,actual)
        for r in answers+counts:
            require(locked[r['blind_id']].split(':')[0]==r['ai_review'],'locked label')
            require(key(r) in actual,'missing draw')
        d['audit']=[len(answers),len(counts),len(ids(answers)&ids(counts)),len(ids(answers)|ids(counts))]
        d['answers']=[sum(r['phase'] in ('A','B') for r in answers),
                      sum(r['phase'].startswith('probe') for r in answers),
                      sum(int(r['pass_blind'])==int(actual[key(r)]['ok']) for r in answers),
                      sum(int(r['pass_blind']) for r in answers),
                      *(sum(r['note'].split(':')[0]==s for r in answers) for s in ['unique','incomplete','conflict'])]
        matched=[r for r in counts if actual[key(r)]['frozen']]
        d['counts']=[len(matched),sum(r['ai_review_block']==r['auto_block'] for r in matched),
                     sum(r['ai_review']==actual[key(r)]['frozen'] for r in matched),
                     sum(r['ai_review']==actual[key(r)]['expanded'] for r in counts)]
        flagged=Counter(r['reason'] for r in self.rows('flagged') if r['phase']!='explore')
        d['flagged']=[flagged['subtotal'],flagged['newline']]
        reviews=self.rows('probe_review')
        d['site_audit']=[len(reviews),sum(r['local_reading']=='plausible_unit' for r in reviews),
                        sum(r['local_reading']=='quantity' for r in reviews)]
        d['earlier_total']=[sum(d[m+'.earlier'][i] for m in MODELS) for i in range(2)]
        misidentified=[s for s in self.original_sites if s['model']=='prorl' and s['prompt']=='LC99']
        site,=misidentified
        d['LC99']=[int(site['draw'])+1,int(site['depth']),int(site['observed_value']),self.target['LC99'],
                   *(sum(int(r['ok']) for r in self.original_cont if r['model']=='prorl' and r['prompt']=='LC99'
                         and r['arm']==k) for k in ARMS)]
        d['conflicts_last_box_pass']=sum(r['note'].split(':')[-1]==r['reference']
                                         for r in answers if r['note'].startswith('conflict:'))
        for m in MODELS:
            missing=[r for r in counts if r['model']==m and not actual[key(r)]['frozen']]
            d[m+'.missing']=[len(missing),sum(r['reference']==r['ai_review'] for r in missing)]
            draws=[r for r in self.cont if r['model']==m and r['arm']=='benchmark']
            d[m+'.recognition']=[len(draws),*(sum(int(r[k]) for r in draws)
                                            for k in ('detected','question_filter','digit_extended'))]
            d[m+'.late']=sum(r['model']==m and bool(r['frozen']) and not r['reasoning'] for r in self.ev)
        d['expanded.net']=d['expanded'][1]-d['expanded'][0]

