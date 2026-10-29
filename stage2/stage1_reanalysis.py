"""v2 re-analysis of the Stage 1 design (factorial bottleneck set).

Primary tables use the halfcell scheme with control-volume-consistent Joule heat.
The Stage 1 scheme is kept only as a reproduction check against the original code.
"""
import numpy as np
import pandas as pd
import stage1_electrothermal_simulation as s1
from .config import save_table,SETTINGS as S
from .metrics_ext import instances,evaluate,geometry,METRICS,EXTRA,PAIRED_METRICS

SCHEME=S['boundary_scheme']

def by_width(df,metrics=METRICS):
    """Auxiliary only: width groups pool other design variables (length, ratio)."""
    rows=[]
    for w,g in df.groupby('w'):
        for m in metrics:
            rows.append(dict(w=w,metric=m,n=len(g),mean=g[m].mean(),sd=g[m].std(ddof=1),
                sample_kind='design_instances_not_seeds'))
    return pd.DataFrame(rows)

def paired_cases(b,metrics=PAIRED_METRICS):
    """One row per (metric, length, ratio): values at w = 4, 8, 12 um and adjacent ratios."""
    rows=[]
    for m in metrics:
        p=b.pivot_table(index=['l','ratio'],columns='w',values=m)
        for (l,r),row in p.iterrows():
            x4,x8,x12=row[4],row[8],row[12]
            rows.append(dict(metric=m,l=l,ratio=r,x_w4=x4,x_w8=x8,x_w12=x12,
                r_4_8=x4/x8,r_8_12=x8/x12,monotone_4_gt_8_gt_12=bool(x4>x8>x12)))
    return pd.DataFrame(rows)

def paired_summary(cases):
    rows=[]
    for m,g in cases.groupby('metric',sort=False):
        rows.append(dict(metric=m,n_pairs=len(g),n_monotone=int(g.monotone_4_gt_8_gt_12.sum()),
            r_4_8_min=g.r_4_8.min(),r_4_8_median=g.r_4_8.median(),r_4_8_max=g.r_4_8.max(),
            r_8_12_min=g.r_8_12.min(),r_8_12_median=g.r_8_12.median(),r_8_12_max=g.r_8_12.max(),
            non_monotone_cases=';'.join(f'l{int(a)}_r{b}' for a,b in
                g.loc[~g.monotone_4_gt_8_gt_12,['l','ratio']].itertuples(index=False,name=None))))
    return pd.DataFrame(rows)

def run():
    # 1. Reproduction check of the untouched Stage 1 code.
    base=dict(nx=121,ny=61,N0=1e16,contact_sigma_ratio=1.,dx=1e-6,dy=1e-6)
    sweep=s1.run_bottleneck_sweep(**base,neck_width_um_list=S['widths'],neck_length_um_list=S['lengths'])
    save_table(sweep,'stage1_original_sweep')
    random,_=s1.run_ensemble(**base,n_runs=30,cv=.5)
    mixed,_=s1.run_mixed_ensemble(**base,n_runs=20,cv=.3,barrier_width=20,channel_width=8,low_dop_ratio=.05)
    save_table(random,'stage1_original_random'); save_table(mixed,'stage1_original_mixed')
    legacy=save_table([evaluate(spec,scheme='stage1')[0] for spec in instances()],'stage1_all_structures_stage1scheme')
    lb=legacy[legacy.family=='bottleneck']
    for m in METRICS[:-1]:
        assert np.allclose(lb[m].to_numpy(),sweep[m].to_numpy(),rtol=1e-10,atol=1e-10),m
    # 2. Primary data: halfcell, consistent heat.
    all_df=save_table([evaluate(spec,scheme=SCHEME)[0] for spec in instances()],'stage1_all_structures')
    b=all_df[all_df.family=='bottleneck'].copy()
    save_table(b,'bottleneck_all_cases')
    save_table(by_width(b,PAIRED_METRICS),'bottleneck_by_width_aux')
    cases=paired_cases(b); cases.insert(0,'grid','121x61')
    save_table(cases,'paired_width_cases')
    summ=paired_summary(cases); summ.insert(0,'grid','121x61')
    # 3. Heat-distribution impact (halfcell with Stage 1 face-to-node heat vs consistent heat).
    specs=[x for x in instances() if x['family']=='bottleneck']
    old=pd.DataFrame([evaluate(x,scheme=SCHEME,q_dist='stage1')[0] for x in specs])
    impact=[]
    for m in ['C_J_p99','C_q_p99','heat_frac_top1','C_q_p999','C_J_p999','dT_max','dT_over_P','P_phys','power_consistency_rel']:
        for w in S['widths']:
            a=old.loc[old.w==w,m].mean(); c=b.loc[b.w==w,m].mean()
            impact.append(dict(w=w,metric=m,mean_v1_heat=a,mean_v2_heat=c,relative_change=c/a-1 if a else np.nan))
    save_table(impact,'q_distribution_impact')
    # 4. Within-width correlations (n = 9 design instances each; no p-values).
    corr=[]
    for label,g in [('all',b)]+[(str(int(w)),g) for w,g in b.groupby('w')]:
        corr.append(dict(width=label,n=len(g),r_CJp99_Cqp99=g.C_J_p99.corr(g.C_q_p99),
            r_CJp999_Cqp999=g.C_J_p999.corr(g.C_q_p999),r_CJp999_heatfrac=g.C_J_p999.corr(g.heat_frac_top1)))
    save_table(corr,'within_width_correlation')
    # 5. Percentile sensitivity.
    pct=paired_summary(paired_cases(b,[f'C_{n}_{s}' for s in ['p95','p99','p999'] for n in ['J','q']]))
    save_table(pct,'percentile_sensitivity')
    # 6. Contact sensitivity (paired monotonicity per contact ratio).
    contact=[]
    for cr in S['contact_ratios']:
        data=b if cr==1 else pd.DataFrame([evaluate(x,scheme=SCHEME,contact_ratio=cr)[0] for x in specs])
        ps=paired_summary(paired_cases(data,['heat_frac_top1','C_q_p999','C_J_p999','C_q_p99','C_J_p99','dT_over_P']))
        ps.insert(0,'contact_ratio',cr); contact.append(ps)
    save_table(pd.concat(contact),'contact_sensitivity')
    # 7. Grid convergence (halfcell) and paired analysis per grid.
    grid=[]; gsum=[summ]
    for nx,ny in S['grids']:
        dx,dy=geometry(nx,ny)
        rows=[]
        for spec in specs:
            m,_=evaluate(spec,nx,ny,scheme=SCHEME)
            rows.append({**m,'nx':nx,'ny':ny,'dx_m':dx,'dy_m':dy,'channel_cells':s1.um_to_cells(spec['w'],dy)})
        grid.extend(rows)
        if (nx,ny)!=(121,61):
            g=pd.DataFrame(rows); c=paired_cases(g); s=paired_summary(c)
            c.insert(0,'grid',f'{nx}x{ny}'); s.insert(0,'grid',f'{nx}x{ny}')
            cases=pd.concat([cases,c]); gsum.append(s)
    gd=pd.DataFrame(grid).sort_values(['id','nx'])
    for m in METRICS+EXTRA+['heat_frac_top1','P_phys']:
        if m in gd: gd[m+'_relative_change']=gd.groupby('id')[m].pct_change()
    save_table(gd,'grid_convergence')
    save_table(cases,'paired_width_cases')
    save_table(pd.concat(gsum),'paired_width_analysis')
    return all_df
