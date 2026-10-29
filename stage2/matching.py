import numpy as np
import pandas as pd
import stage1_electrothermal_simulation as s1
from .config import SETTINGS as S,RESULTS,save_table
from .metrics_ext import make_map,evaluate,reference,METRICS

def bootstrap_mean(values,seed=None):
    a=np.asarray(values,dtype=float); a=a[np.isfinite(a)]
    if not len(a): return np.nan,np.nan
    rng=np.random.default_rng(S['bootstrap_seed'] if seed is None else seed)
    means=np.mean(rng.choice(a,size=(S['bootstrap_reps'],len(a)),replace=True),axis=1)
    return tuple(np.percentile(means,[2.5,97.5]))

def spread(spec):
    n=make_map(spec); mask=s1.make_active_region_mask(n.shape,exclude_lr=2)
    return float(np.std(np.log(s1.doping_to_sigma(n)[mask])))

def match_cv(seed,target):
    spec=dict(id=f'matched_{seed}',family='random',mode='random',seed=seed,cv=0.)
    lo=0.; hi=1.; achieved=0.; steps=0
    for _ in range(30):
        spec['cv']=hi; achieved=spread(spec)
        if achieved>=target: break
        hi*=2
    if achieved<target or not np.isfinite(achieved):
        return {**spec,'target_s_lnsigma':target,'achieved_s_lnsigma':achieved,
                'matching_relative_error':abs(achieved-target)/target,'matched':False,'match_iterations':steps,
                'matching_status':'bracket_failed'}
    for steps in range(1,81):
        mid=(lo+hi)/2; spec['cv']=mid; achieved=spread(spec)
        error=abs(achieved-target)/target
        if error<.005: break # fixed numerical tolerance, not selected from outcome
        if achieved<target: lo=mid
        else: hi=mid
    return {**spec,'target_s_lnsigma':target,'achieved_s_lnsigma':achieved,
            'matching_relative_error':error,'matched':error<S['match_tolerance'],
            'match_iterations':steps,'matching_status':'ok' if error<S['match_tolerance'] else 'iteration_limit'}

def run():
    rows=[]; ref=reference(); target=spread(ref)
    rm,_=evaluate(ref,scheme=S['boundary_scheme'])
    rows.append({**rm,'comparison':'A','role':'reference','matched':True})
    for seed in S['match_A_seeds']:
        spec=match_cv(seed,target); met,_=evaluate(spec,scheme=S['boundary_scheme'])
        rows.append({**met,'comparison':'A','role':'matched_random'})
    for i,seed in enumerate(S['mixed_seeds']):
        mixed=dict(id=f'm_{seed}',family='mixed',mode='mixed',seed=seed,cv=.3,w=8,l=20,ratio=.05)
        met,_=evaluate(mixed,scheme=S['boundary_scheme'])
        rows.append({**met,'comparison':'B','role':'reference','matched':True,'pair_id':seed})
        spec=match_cv(S['match_B_seeds'][i],spread(mixed)); met,_=evaluate(spec,scheme=S['boundary_scheme'])
        rows.append({**met,'comparison':'B','role':'matched_random','pair_id':seed})
    df=save_table(rows,'matching')
    before=pd.read_csv(RESULTS/'tables/stage1_all_structures.csv')  # v2: halfcell, consistent heat
    summary=[]
    metrics=['heat_frac_top1','C_q_p999','C_J_p999','C_q_p99','C_J_p99','dT_over_P']
    rng_seed=S['bootstrap_seed']
    for phase in ['before','after']:
        if phase=='before':
            refA=before[before.id==ref['id']]
            randA=before[before.family=='random']
            mixB=before[before.family=='mixed'].copy(); mixB['pair_id']=mixB.seed
            randB=before[(before.family=='random')&(before.seed<20)].copy(); randB['pair_id']=randB.seed
            shared=True
        else:
            refA=df[(df.comparison=='A')&(df.role=='reference')]
            randA=df[(df.comparison=='A')&(df.role=='matched_random')&df.matched]
            mixB=df[(df.comparison=='B')&(df.role=='reference')]
            randB=df[(df.comparison=='B')&(df.role=='matched_random')&df.matched]
            shared=False
        for metric in metrics:
            x=float(refA[metric].iloc[0]); r=randA[metric].to_numpy(float)
            p025,p50,p975=np.percentile(r,[2.5,50,97.5])
            summary.append(dict(comparison='A',phase=phase,scheme=S['boundary_scheme'],metric=metric,
                reference_value=x,n_random=len(r),random_p2_5=p025,random_p50=p50,random_p97_5=p975,
                reference_percentile_rank=float(np.mean(r<x)),reference_above_p97_5=bool(x>p975),
                random_s_lnsigma_median=float(np.median(randA.s_lnsigma)),
                reference_s_lnsigma=float(refA.s_lnsigma.iloc[0]),shared_noise=False))
            m=mixB.set_index('pair_id')[metric]; rr=randB.set_index('pair_id')[metric]
            common=m.index.intersection(rr.index); d=(m.loc[common]-rr.loc[common]).to_numpy(float)
            rng=np.random.default_rng(rng_seed)
            meds=np.median(rng.choice(d,size=(S['bootstrap_reps'],len(d)),replace=True),axis=1)
            lo,hi=np.percentile(meds,[2.5,97.5])
            summary.append(dict(comparison='B',phase=phase,scheme=S['boundary_scheme'],metric=metric,
                n_pairs=len(d),n_diff_positive=int((d>0).sum()),diff_median=float(np.median(d)),
                diff_median_ci_low=lo,diff_median_ci_high=hi,ci_excludes_zero_above=bool(lo>0),
                mixed_median=float(m.median()),random_median=float(rr.median()),
                bootstrap_reps=S['bootstrap_reps'],bootstrap_seed=rng_seed,shared_noise=shared))
    save_table(summary,'structure_comparison')
    return df
