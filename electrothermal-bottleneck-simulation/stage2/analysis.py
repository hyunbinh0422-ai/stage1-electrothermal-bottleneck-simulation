"""v2 RQ4 analysis: raw feedback (no uniform subtraction), group slopes, sign resolution.

K is a through-origin least-squares slope of delta_fb against beta, per instance, using up to
`fit_points` eligible points with the smallest beta. Groups are summarised by the instance
mean of K and its bootstrap 95% interval (instances resampled). The uniform structure is a
reference, not a baseline to subtract.
"""
import numpy as np
import pandas as pd
from .config import RESULTS,save_table,SETTINGS as S,MATERIAL_CONSTANTS as MC
from .coupled import FEEDBACK
from .matching import bootstrap_mean

LINEARITY_LIMIT=.2

def instance_fits(df,eligible):
    rows=[]
    d=df.assign(_ok=eligible.to_numpy())
    for ident,g in d.groupby('id',sort=False):
        sel=g[g._ok & g.converged].sort_values('beta').head(S['fit_points'])
        enough=len(sel)==S['fit_points']
        x=sel.beta.to_numpy()
        for metric in FEEDBACK:
            y=sel['delta_fb_'+metric].to_numpy()
            k=float(x@y/(x@x)) if enough else np.nan
            ratio=y/x if enough else np.array([])
            spread=(float(np.ptp(ratio)/abs(ratio.mean())) if enough and abs(ratio.mean())>1e-15 else np.nan)
            rows.append(dict(id=ident,family=g.family.iloc[0],w=g.w.iloc[0],l=g.l.iloc[0],
                channel_area_fraction=g.coupled_channel_area_fraction.iloc[0],metric=metric,
                n_eligible=int((g._ok & g.converged).sum()),n_used=len(sel),K=k,linearity_spread=spread,
                beta_points=';'.join(f'{b:.6g}' for b in x),status='fit' if enough else 'insufficient_valid_points'))
    return pd.DataFrame(rows)

def groups(fits):
    out=[(f,g) for f,g in fits.groupby('family',sort=False)]
    b=fits[fits.family=='bottleneck']
    out+=[(f'bottleneck_w{int(w)}',g) for w,g in b.groupby('w')]
    small=b.channel_area_fraction<S['channel_area_threshold']
    out.append(('bottleneck_excl_channel_area_lt_1pct',b[~small]))
    out.append(('bottleneck_w4_excl_channel_area_lt_1pct',b[(b.w==4)&~small]))
    return out

def summarise(fits,label_extra=None):
    rows=[]
    for label,g in groups(fits):
        for metric,vals in g.groupby('metric',sort=False):
            used=vals.dropna(subset=['K'])
            lo,hi=bootstrap_mean(used.K) if len(used)>1 else ((used.K.iloc[0],used.K.iloc[0]) if len(used) else (np.nan,np.nan))
            resolved=bool(len(used)>1 and (lo>0 or hi<0))
            spreads=used.linearity_spread.dropna()
            row=dict(group=label,metric=metric,n_total=len(vals),n_fit=len(used),
                K_mean=used.K.mean() if len(used) else np.nan,K_sd=used.K.std(ddof=1) if len(used)>1 else np.nan,
                ci_low=lo,ci_high=hi,frac_K_positive=float((used.K>0).mean()) if len(used) else np.nan,
                sign_resolved=resolved if len(used)>1 else None,
                sign=('positive' if lo>0 else 'negative' if hi<0 else 'unresolved') if len(used)>1 else ('reference' if len(used) else 'not_evaluable'),
                linearity_median=spreads.median() if resolved or label=='uniform' else np.nan,
                linearity_max=spreads.max() if resolved or label=='uniform' else np.nan,
                frac_linearity_pass=float((spreads<=LINEARITY_LIMIT).mean()) if (resolved or label=='uniform') and len(spreads) else np.nan,
                sample_kind=('design_instances' if label.startswith('bottleneck') else
                    'deterministic_reference' if label=='uniform' else 'seed_instances'),
                bootstrap_seed=S['bootstrap_seed'],bootstrap_reps=S['bootstrap_reps'],
                status='estimated' if len(used) else 'not_evaluable')
            if label_extra: row.update(label_extra)
            rows.append(row)
    return pd.DataFrame(rows)

def gates(summary):
    rows=[]
    for metric in FEEDBACK:
        a=summary[(summary.group=='bottleneck')&(summary.metric==metric)]
        for rnd in ['random_A','random_B']:
            b=summary[(summary.group==rnd)&(summary.metric==metric)]
            known=len(a) and len(b) and np.isfinite(a.K_mean.iloc[0]) and np.isfinite(b.K_mean.iloc[0])
            rows.append(dict(metric=metric,comparison='bottleneck_vs_'+rnd,
                bottleneck_sign=a['sign'].iloc[0] if len(a) else None,random_sign=b['sign'].iloc[0] if len(b) else None,
                intervals_disjoint=bool(a.ci_low.iloc[0]>b.ci_high.iloc[0] or b.ci_low.iloc[0]>a.ci_high.iloc[0]) if known else None,
                status='evaluated' if known else 'not_evaluable_missing_valid_points'))
    return pd.DataFrame(rows)

def run():
    df=pd.read_csv(RESULTS/'tables/coupled_results.csv')
    df['eligible']=df.eligible.astype(str).str.lower().eq('true')
    df['converged']=df.converged.astype(str).str.lower().eq('true')
    # Field flag is recomputed from the stored hot-region field and the CURRENT constant, so
    # setting E_lowfield_limit_kV_cm only needs `--part analysis`. The intrinsic flag depends on
    # the temperature fields and is taken from the coupled run (rerun `--part coupled` after
    # supplying the n_i constants).
    limit=MC['E_lowfield_limit_kV_cm']['value']
    intrinsic_false=(df['intrinsic_flag'].astype(str).str.lower().eq('false') if 'intrinsic_flag' in df else pd.Series(False,index=df.index))
    if limit is not None:
        df['field_flag']=df.E_hot_for_flag_kV_cm>limit
        df['eligible']=(~df.field_flag)&intrinsic_false
    else:
        # v2-A: no fixed field limit. The field effect scales like the thermal effect (both ~V^2),
        # so it is modelled explicitly in fieldcoupled.py; this table is the low-field
        # (thermal-only) reference, screened only by the intrinsic-carrier flag.
        df['eligible']=df.converged&intrinsic_false
    # Primary analysis: validity flags from MATERIAL_CONSTANTS (both must be known and False).
    fits=instance_fits(df,df.eligible)
    save_table(fits,'linearity_check')
    summary=summarise(fits)
    save_table(summary,'Ks_by_structure')
    save_table(gates(summary),'hypothesis_gates')
    # Hypothetical field-threshold sweep (intrinsic flag ignored). NOT a decision basis.
    sweep=[]
    for limit in S['hypothetical_E_limits_kV_cm']+[None]:
        ok=df.converged & ((df.E_hot_for_flag_kV_cm<=limit) if limit is not None else True)
        f=instance_fits(df,pd.Series(ok,index=df.index) if limit is not None else df.converged)
        sm=summarise(f,dict(hypothetical_threshold=True,
            E_limit_kV_cm=limit if limit is not None else 'none',intrinsic_flag_ignored=True))
        sweep.append(sm)
    save_table(pd.concat(sweep,ignore_index=True),'threshold_sweep')
    return summary


def run_field():
    """Thermal feedback in the presence of the field effect (dth_*), per high-field variant."""
    df=pd.read_csv(RESULTS/'tables/field_coupled_results.csv')
    for c in ['eligible','converged']:
        df[c]=df[c].astype(str).str.lower().eq('true')
    df['coupled_channel_area_fraction']=df.channel_area_fraction
    for m in FEEDBACK: df['delta_fb_'+m]=df['dth_'+m]
    allsum=[]; allgate=[]; allfit=[]
    for variant,g in df.groupby('variant',sort=False):
        g=g.reset_index(drop=True)
        f=instance_fits(g,g.eligible); f.insert(0,'variant',variant); allfit.append(f)
        sm=summarise(f.drop(columns='variant')); sm.insert(0,'variant',variant); allsum.append(sm)
        gt=gates(sm.drop(columns='variant')); gt.insert(0,'variant',variant); allgate.append(gt)
    save_table(pd.concat(allfit,ignore_index=True),'linearity_check_thermal_given_field')
    ks=save_table(pd.concat(allsum,ignore_index=True),'Ks_thermal_given_field')
    save_table(pd.concat(allgate,ignore_index=True),'hypothesis_gates_thermal_given_field')
    # Size of the field effect itself (not a slope: reported per Delta T_ref).
    eff=[]
    for (variant,fam,dt),g in df.groupby(['variant','family','deltaT_ref'],sort=False):
        row=dict(variant=variant,family=fam,deltaT_ref=dt,beta=g.beta.iloc[0],n=len(g),
                 hot_sigma_ratio_mean=g.E_hot_sigma_ratio.mean())
        for m in ['heat_frac_top1','C_q_p999','C_J_p999','I_phys']:
            row['dE_'+m+'_mean']=g['dE_'+m].mean(); row['dth_'+m+'_mean']=g['dth_'+m].mean()
        eff.append(row)
    save_table(eff,'field_effect_summary')
    # Side-by-side: thermal-only K (low-field) vs thermal-given-field K.
    lf=pd.read_csv(RESULTS/'tables/Ks_by_structure.csv')[['group','metric','K_mean','ci_low','ci_high','sign']]
    comp=[]
    for variant,g in ks.groupby('variant',sort=False):
        z=g[['group','metric','K_mean','ci_low','ci_high','sign']].merge(lf,on=['group','metric'],suffixes=('_given_field','_lowfield'))
        z.insert(0,'variant',variant); comp.append(z)
    save_table(pd.concat(comp,ignore_index=True),'K_lowfield_vs_given_field')
    return ks
