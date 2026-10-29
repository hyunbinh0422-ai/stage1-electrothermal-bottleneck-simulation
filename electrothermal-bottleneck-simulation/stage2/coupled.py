import numpy as np
import pandas as pd
import stage1_electrothermal_simulation as s1
from .config import SETTINGS as S,MATERIAL_CONSTANTS as MC,RESULTS,save_table
from .metrics_ext import instances,evaluate,make_map,reference,extended,geometry,map_kwargs,METRICS

FEEDBACK=['heat_frac_top1','C_q_p999','C_J_p999','C_J_p99','C_q_p99','I_phys','P_phys']
OUTPUT_METRICS=FEEDBACK+['C_T','dT_max','Tmax','max_E_kV_cm','E_global_max_kV_cm','E_hot_max_kV_cm',
    'E_hot_median_kV_cm','channel_area_fraction','p99_inside_channel','I_total','P_heat_raw']

def alpha_eff(n,step=.01):
    return -(np.log(s1.doping_to_sigma(n,300+step))-np.log(s1.doping_to_sigma(n,300-step)))/(np.log(300+step)-np.log(300-step))

def intrinsic_density(t):
    keys=['ni_prefactor_cm3_K_power','ni_temperature_power','Eg0_eV','Eg_a_eV_K','Eg_b_K','kB_eV_K']
    if MC['ni_model']['value']!='varshni_prefactor' or any(MC[k]['value'] is None for k in keys):
        return np.nan
    a,p,eg0,ea,eb,kb=[MC[k]['value'] for k in keys]
    eg=eg0-ea*t*t/(t+eb)
    return a*t**p*np.exp(-eg/(2*kb*t))

def intrinsic_ratio_max(t_field,n_map):
    """max over nodes of n_i(T_node)/N_node; NaN when the n_i model is not supplied."""
    ni=intrinsic_density(np.asarray(t_field,dtype=float))
    if not np.all(np.isfinite(ni)): return np.nan
    return float(np.max(ni/n_map))

def validity(unc,met,raw,unc_raw):
    """v2 flags. Field: maximum |E| over the top-1% heat nodes (E_hot_max), not the global
    maximum, which sits in low-doped regions that carry little current. Intrinsic: node-wise
    n_i(T)/N using the hotter of the uncoupled and coupled temperature at each node."""
    limit=MC['E_lowfield_limit_kV_cm']['value']
    hot=max(unc['E_hot_max_kV_cm'],met['E_hot_max_kV_cm'])
    ratio=intrinsic_ratio_max(np.maximum(raw['T'],unc_raw['T']),raw['N_map'])
    field=None if limit is None else bool(hot>limit)
    intrinsic=None if not np.isfinite(ratio) else bool(ratio>=S['intrinsic_ratio_limit'])
    return dict(field_flag=field,intrinsic_flag=intrinsic,E_hot_for_flag_kV_cm=hot,
        E_global_for_report_kV_cm=max(unc['E_global_max_kV_cm'],met['E_global_max_kV_cm']),
        intrinsic_ratio_max=ratio,validity_known=field is not None and intrinsic is not None,
        field_limit_kV_cm=limit,eligible=field is False and intrinsic is False)

def solve(spec,deltaT_ref,scheme=None,tol=None,temperature_dependent=True,fixed_current=False):
    scheme=S['boundary_scheme'] if scheme is None else scheme
    tol=S['tolerance'] if tol is None else tol
    n=make_map(spec)
    unit,_=evaluate(spec,scheme=scheme,N=n)
    voltage=np.sqrt(deltaT_ref/unit['dT_max'])
    unc,uraw=evaluate(spec,scheme=scheme,voltage=voltage,N=n)
    target_error=abs(unc['dT_max']/deltaT_ref-1)
    history=[]; t=uraw['T'].copy(); converged=False; met=unc; raw=uraw
    error=''; iterations=0
    for iterations in range(1,S['max_iterations']+1):
        try:
            met,raw=evaluate(spec,scheme=scheme,voltage=voltage,N=n,
                             T_sigma=t if temperature_dependent else 300.)
            if fixed_current:
                voltage*=unc['I_total']/met['I_total']
                met,raw=evaluate(spec,scheme=scheme,voltage=voltage,N=n,
                                T_sigma=t if temperature_dependent else 300.)
            next_t=t+S['omega']*(raw['T']-t)
            residual=np.max(np.abs(next_t-t))/max(np.max(next_t-300.),1e-300)
            history.append(dict(id=spec['id'],deltaT_ref=deltaT_ref,iteration=iterations,
                residual=residual,Tmax=next_t.max(),V=voltage,tolerance=tol))
            if not np.all(np.isfinite(next_t)): error='nonfinite_temperature'; break
            t=next_t
            if residual<tol:
                converged=True
                # Final fields use the final relaxed temperature, followed by thermal consistency solve.
                met,raw=evaluate(spec,scheme=scheme,voltage=voltage,N=n,
                                 T_sigma=t if temperature_dependent else 300.)
                if fixed_current:
                    voltage*=unc['I_total']/met['I_total']
                    met,raw=evaluate(spec,scheme=scheme,voltage=voltage,N=n,T_sigma=t if temperature_dependent else 300.)
                break
        except (ValueError,FloatingPointError,RuntimeError) as exc:
            error=f'{type(exc).__name__}: {exc}'; break
    if not converged and not error: error='iteration_limit'
    row={**spec,'deltaT_ref':deltaT_ref,'V':voltage,'V_uncoupled':np.sqrt(deltaT_ref/unit['dT_max']),
         'beta':float(alpha_eff(S['N0'])*deltaT_ref/300.),'iterations':iterations,'converged':converged,
         'error':error,'boundary_scheme':scheme,'tolerance':tol,'fixed_current':fixed_current,
         'target_relative_error':target_error,'N_low':float(n.min()),**validity(unc,met,raw,uraw),
         'excess_is_supplementary':True}
    row['eligible']=row['eligible'] and converged
    row['constitutive_temperature_residual']=float(np.max(np.abs(raw['T']-t))/max(met['dT_max'],1e-300))
    for name in OUTPUT_METRICS:
        row['unc_'+name]=unc[name]; row['coupled_'+name]=met[name]
    for name in FEEDBACK:
        row['delta_fb_'+name]=(met[name]-unc[name])/unc[name]
    return row,history

def run(fixed_current=False):
    specs=[x for x in instances() if x['family'] in ('uniform','bottleneck','mixed')]
    matching=pd.read_csv(RESULTS/'tables/matching.csv')
    for _,r in matching[matching.role=='matched_random'].iterrows():
        specs.append(dict(id=r['id'],family='random_'+r['comparison'],mode='random',
            seed=int(r.seed),cv=float(r.cv),matched=bool(r.matched),comparison=r.comparison))
    rows=[]; history=[]
    for i,spec in enumerate(specs):
        for dt in S['deltaT_refs']:
            row,h=solve(spec,dt,fixed_current=fixed_current)
            if spec.get('matched') is False: row['eligible']=False
            rows.append(row); history.extend(h)
        if i%10==0: print(f'Coupled: {i+1}/{len(specs)} instances',flush=True)
    df=pd.DataFrame(rows)
    for metric in FEEDBACK:
        u=df[df.family=='uniform'].set_index('deltaT_ref')['delta_fb_'+metric]
        df['excess_delta_fb_'+metric]=df['delta_fb_'+metric]-df.deltaT_ref.map(u)
    suffix='_fixed_current' if fixed_current else ''
    save_table(df,'coupled_results'+suffix); save_table(history,'picard_history'+suffix)
    alpha=[]
    n=make_map(reference())
    for label,value in [('N0',S['N0']),('N_channel',n[30,60]),('N_low',n.min())]:
        alpha.append(dict(location=label,N_cm3=value,alpha_eff=float(alpha_eff(value))))
    save_table(alpha,'alpha_eff')
    save_table([dict(N_cm3=n,alpha_eff=float(alpha_eff(n))) for n in np.logspace(13,19,100)],'alpha_curve')
    regression=[]
    for spec in specs:
        if spec['family'] not in ('uniform','bottleneck'): continue
        row,_=solve(spec,10.,temperature_dependent=False)
        regression.append(dict(id=spec['id'],scheme=S['boundary_scheme'],
            max_metric_relative_difference=max(abs(row['delta_fb_'+m]) for m in FEEDBACK),
            temperature_relative_difference=abs(row['coupled_dT_max']/row['unc_dT_max']-1)))
        # Separate legacy-scheme regression against original Stage 1 fields and metrics.
        met,raw=evaluate(spec,scheme='stage1')
        original,original_raw=s1.run_simulation(nx=121,ny=61,contact_sigma_ratio=1.,**map_kwargs(spec))
        differences=[abs(met[m]-original[m])/max(abs(original[m]),1e-300) for m in METRICS if m!='dT_over_P']
        frozen,_=solve(spec,10.,scheme='stage1',temperature_dependent=False)
        differences.extend(abs(frozen['delta_fb_'+m]) for m in FEEDBACK)
        regression.append(dict(id=spec['id'],scheme='stage1',max_metric_relative_difference=0.,
            temperature_relative_difference=np.max(np.abs(original_raw['T']-raw['T']))/met['dT_max']))
        regression[-1]['max_metric_relative_difference']=max(differences)
    save_table(regression,'coupled_regression')
    normal,_=solve(reference(),10.,tol=1e-6)
    tight,_=solve(reference(),10.,tol=1e-8)
    checks=[]
    for m in OUTPUT_METRICS:
        a=normal['coupled_'+m]; b=tight['coupled_'+m]
        checks.append(dict(metric=m,tolerance_1e6=a,tolerance_1e8=b,
            relative_difference=abs(a-b)/max(abs(b),1e-300),
            same_four_significant_digits=format(a,'.4g')==format(b,'.4g')))
    save_table(checks,'picard_tolerance_check')
    return df
