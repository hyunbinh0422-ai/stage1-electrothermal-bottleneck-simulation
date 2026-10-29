"""Field-dependent (velocity-saturation) mobility coupled with temperature.

mu(N, T, E) = mu_LF(N, T) / (1 + (mu_LF(N, T) * |E| / vsat(T))**b(T))**(1/b)

For each instance and Delta T_ref (same applied voltage V as the low-field analysis, so beta is
unchanged) three self-consistent states are compared:
  LF : low-field mobility at 300 K (the uncoupled state of coupled.py)
  E  : field-dependent mobility, temperature fixed at 300 K everywhere (incl. vsat, b)
  ET : field-dependent mobility and temperature, both self-consistent (vsat, b at local T)
Thermal feedback in the presence of the field effect: dth(X) = (X_ET - X_E) / X_E.
Field effect alone: dE(X) = (X_E - X_LF) / X_LF.
"""
import numpy as np
import pandas as pd
import stage1_electrothermal_simulation as s1
from .config import SETTINGS as S,MATERIAL_CONSTANTS as MC,RESULTS,save_table
from .metrics_ext import instances,evaluate,make_map,reference
from .coupled import FEEDBACK,intrinsic_ratio_max

FIELD_OUTPUT=FEEDBACK+['C_T','dT_max','Tmax','E_hot_max_kV_cm','E_hot_median_kV_cm','E_global_max_kV_cm']

def hf_params(T,variant):
    T=np.asarray(T,dtype=float)
    if variant=='scharf_klanner_b1':
        # Primary: measured <100> electron parameters, 0-50 kV/cm (Scharf & Klanner 2015, Table 1(b)).
        vsat=MC['hf_sk_vsat_300_cm_s']['value']*(T/300.)**MC['hf_sk_vsat_T_exponent']['value']
        return vsat,np.full_like(T,MC['hf_sk_beta']['value'])
    vsat=MC['hf_vsat_prefactor_cm_s']['value']*T**MC['hf_vsat_T_exponent']['value']
    if variant=='jacoboni':
        b=MC['hf_beta_jacoboni_prefactor']['value']*T**MC['hf_beta_jacoboni_T_exponent']['value']
    elif variant=='caughey_thomas_b2':
        b=np.full_like(T,MC['hf_beta_caughey_thomas']['value'])
    else:
        raise ValueError('unknown high-field variant')
    return vsat,b

def sigma_hf(n,T,E_V_m,variant):
    """Bulk conductivity (S/m) with field-dependent mobility. E in V/m at nodes."""
    T=np.broadcast_to(np.asarray(T,dtype=float),n.shape)
    mu_lf=s1.mu_n_masetti_phosphorus(n,T=T)                  # cm^2/(V s)
    vsat,b=hf_params(T,variant)                                # cm/s, 1
    x=mu_lf*(np.asarray(E_V_m)/100.)/vsat                      # (cm^2/Vs)(V/cm)/(cm/s)
    factor=(1.+x**b)**(-1./b)
    return s1.doping_to_sigma(n,T)*factor

def node_field(raw):
    return np.hypot(raw['Ex'],raw['Ey'])

def solve_state(spec,n,voltage,variant,thermal,start_E,start_T,tol=None,omega=None):
    """Picard iteration on the node field (and temperature if thermal) with under-relaxation."""
    tol=S['field_tolerance'] if tol is None else tol
    omega=S['omega'] if omega is None else omega
    e=start_E.copy(); t=start_T.copy() if thermal else np.full_like(n,S['T0'])
    converged=False; it=0; resid=(np.nan,np.nan)
    for it in range(1,S['max_iterations']+1):
        sig=sigma_hf(n,t,e,variant)
        met,raw=evaluate(spec,scheme=S['boundary_scheme'],voltage=voltage,N=n,sigma_bulk=sig)
        e_new=node_field(raw)
        re=float(np.max(np.abs(e_new-e))/max(np.max(e_new),1e-300))
        e=e+omega*(e_new-e)
        rt=0.
        if thermal:
            t_new=raw['T']; rt=float(np.max(np.abs(t_new-t))/max(np.max(t_new-S['T0']),1e-300))
            t=t+omega*(t_new-t)
        resid=(re,rt)
        if not (np.all(np.isfinite(e)) and np.all(np.isfinite(t))): break
        if re<tol and rt<tol:
            converged=True; break
    sig=sigma_hf(n,t,e,variant)
    met,raw=evaluate(spec,scheme=S['boundary_scheme'],voltage=voltage,N=n,sigma_bulk=sig)
    consistency=float(np.max(np.abs(node_field(raw)-e))/max(np.max(e),1e-300))
    return met,raw,dict(iterations=it,converged=converged,residual_E=resid[0],residual_T=resid[1],
                        field_self_consistency=consistency)

def solve(spec,deltaT_ref,variant,tol=None):
    n=make_map(spec)
    unit,_=evaluate(spec,scheme=S['boundary_scheme'],N=n)
    voltage=float(np.sqrt(deltaT_ref/unit['dT_max']))
    lf,lraw=evaluate(spec,scheme=S['boundary_scheme'],voltage=voltage,N=n)
    e0=node_field(lraw)
    me,re_,ie=solve_state(spec,n,voltage,variant,False,e0,lraw['T'],tol)
    mt,rt_,it=solve_state(spec,n,voltage,variant,True,node_field(re_),lraw['T'],tol)
    alpha=-(np.log(s1.doping_to_sigma(S['N0'],300.01))-np.log(s1.doping_to_sigma(S['N0'],299.99)))/(np.log(300.01)-np.log(299.99))
    ratio=intrinsic_ratio_max(np.maximum(rt_['T'],lraw['T']),n)
    row={**spec,'variant':variant,'deltaT_ref':deltaT_ref,'V':voltage,'beta':float(alpha*deltaT_ref/300.),
         'E_iterations':ie['iterations'],'E_converged':ie['converged'],'E_self_consistency':ie['field_self_consistency'],
         'ET_iterations':it['iterations'],'ET_converged':it['converged'],'ET_self_consistency':it['field_self_consistency'],
         'intrinsic_ratio_max':ratio,
         'intrinsic_flag':None if not np.isfinite(ratio) else bool(ratio>=S['intrinsic_ratio_limit']),
         'channel_area_fraction':lf['channel_area_fraction']}
    row['converged']=bool(ie['converged'] and it['converged'])
    row['eligible']=bool(row['converged'] and row['intrinsic_flag'] is False)
    for m in FIELD_OUTPUT:
        row['LF_'+m]=lf[m]; row['E_'+m]=me[m]; row['ET_'+m]=mt[m]
    for m in FEEDBACK:
        row['dE_'+m]=(me[m]-lf[m])/lf[m]
        row['dth_'+m]=(mt[m]-me[m])/me[m]
    # Mean mobility reduction factor by the field in the top-1% heat region (E state).
    mask=re_['active_mask_electrical']; q=re_['q']; hot=mask&(q>=np.percentile(q[mask],99))
    row['E_hot_sigma_ratio']=float(np.mean(re_['sigma_bulk'][hot]/s1.doping_to_sigma(n)[hot]))
    return row

def specs():
    out=[x for x in instances() if x['family'] in ('uniform','bottleneck','mixed')]
    matching=pd.read_csv(RESULTS/'tables/matching.csv')
    for _,r in matching[matching.role=='matched_random'].iterrows():
        out.append(dict(id=r['id'],family='random_'+r['comparison'],mode='random',
            seed=int(r.seed),cv=float(r.cv),matched=bool(r.matched),comparison=r.comparison))
    return out

def run():
    rows=[]; sp=specs()
    for variant in S['hf_variants']:
        for i,spec in enumerate(sp):
            for dt in S['deltaT_refs']:
                row=solve(spec,dt,variant)
                if spec.get('matched') is False: row['eligible']=False
                rows.append(row)
            if i%20==0: print(f'Field-coupled {variant}: {i+1}/{len(sp)}',flush=True)
    df=save_table(rows,'field_coupled_results')
    # Tolerance check on the reference case.
    checks=[]
    for variant in S['hf_variants']:
        a=solve(reference(),10.,variant); b=solve(reference(),10.,variant,tol=1e-8)
        for m in FEEDBACK:
            for p in ['dE_','dth_']:
                x=a[p+m]; y=b[p+m]
                checks.append(dict(variant=variant,quantity=p+m,tol_1e6=x,tol_1e8=y,abs_difference=abs(x-y),
                    same_three_significant_digits=format(x,'.3g')==format(y,'.3g') or abs(x-y)<1e-6))
    save_table(checks,'field_tolerance_check')
    return df
