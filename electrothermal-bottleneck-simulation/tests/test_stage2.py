import numpy as np
import pytest
import stage1_electrothermal_simulation as s1
from stage2.solvers import solve_elliptic,potential_bc,thermal_bc

@pytest.mark.parametrize('scheme',['stage1','halfcell'])
def test_uniform_linear(scheme):
    c=np.ones((16,31))*10
    v=solve_elliptic(c,None,4e-6,4e-6,potential_bc(),scheme)
    assert np.max(np.abs(v-np.linspace(1,0,31)[None,:]))<1e-13

def test_stage1_regression():
    n=s1.make_doping_map(121,61,mode='bottleneck',N0=1e16,
                          neck_width=8,neck_length=20,neck_doping_ratio=.05)
    c=s1.doping_to_sigma(n)
    v=s1.solve_potential(c)
    assert np.max(np.abs(v-solve_elliptic(c,None,1e-6,1e-6,potential_bc())))<1e-10
    q=s1.compute_fields_consistent(v,c)[-1]; k=np.full_like(c,148.)
    t=s1.solve_temperature(q,k)
    assert np.max(np.abs(t-solve_elliptic(k,q,1e-6,1e-6,thermal_bc())))<1e-10

def test_array_temperature():
    n=np.array([[1e14,1e16],[1e17,1e18]])
    t=np.array([[300.,310.],[350.,400.]])
    actual=s1.doping_to_sigma(n,t)
    expected=np.array([[s1.doping_to_sigma(n[j,i],t[j,i]) for i in range(2)] for j in range(2)])
    np.testing.assert_array_equal(actual,expected)

def test_halfcell_mms_and_energy():
    from stage2.verification import energy
    from stage2.metrics_ext import evaluate,reference
    met,raw=evaluate(reference(),scheme='halfcell')
    assert abs(energy(raw,'halfcell')['relative_error'])<1e-8
    # Independent constant-source analytic 1D parabola: u=q/k*(Ly*y-y^2/2).
    ny,nx=31,61; h=2e-6; ly=(ny-1)*h; k=148.; source=1e12
    actual=solve_elliptic(np.full((ny,nx),k),np.full((ny,nx),source),h,h,thermal_bc(0.),'halfcell')
    y=np.arange(ny)*h; exact=source/k*(ly*y-y*y/2)
    assert np.max(np.abs(actual-exact[:,None]))<1e-10

def test_cached_thermal_operator():
    from stage2.solvers import solve_thermal_rise
    q=np.random.default_rng(902).uniform(1e9,1e12,(31,61))
    expected=solve_elliptic(np.full(q.shape,148.),q,2e-6,2e-6,thermal_bc(0.),'halfcell')
    np.testing.assert_allclose(solve_thermal_rise(q,148.,2e-6,2e-6),expected,rtol=1e-12,atol=1e-12)

def test_matching_independent_seeds():
    from stage2.matching import match_cv,spread
    from stage2.metrics_ext import reference
    m=match_cv(1000,spread(reference()))
    assert m['matched'] and m['matching_relative_error']<.01
    assert m['seed']==1000

def test_coupled_target_regression_and_unknown_validity():
    from stage2.coupled import solve,FEEDBACK
    from stage2.metrics_ext import reference
    r,h=solve(reference(),10.,temperature_dependent=False)
    assert r['converged']
    assert r['target_relative_error']<1e-9
    assert max(abs(r['delta_fb_'+m]) for m in FEEDBACK)<1e-10
    assert abs(r['coupled_dT_max']/r['unc_dT_max']-1)<1e-10
    # v2-A: n_i constants are set (intrinsic flag known); no fixed field limit (field is modelled
    # in fieldcoupled.py), so the field flag stays unknown and the coupled.py row is not 'eligible'.
    assert r['field_flag'] is None and r['intrinsic_flag'] is False
    assert not r['eligible']

def test_picard_tolerance():
    from stage2.coupled import solve,OUTPUT_METRICS
    from stage2.metrics_ext import reference
    a,_=solve(reference(),10.,tol=1e-6)
    b,_=solve(reference(),10.,tol=1e-8)
    assert a['converged'] and b['converged']
    for m in OUTPUT_METRICS:
        assert format(a['coupled_'+m],'.4g')==format(b['coupled_'+m],'.4g'),m

def test_failure_is_retained(monkeypatch):
    from stage2.config import SETTINGS
    from stage2.coupled import solve
    from stage2.metrics_ext import reference
    monkeypatch.setitem(SETTINGS,'max_iterations',1)
    r,h=solve(reference(),100.)
    assert not r['converged'] and not r['eligible'] and r['error']=='iteration_limit'
    assert len(h)==1 and np.isfinite(r['coupled_C_q_p99'])

def test_conflicting_dirichlet_corner():
    bc=potential_bc(); bc['top']=('dirichlet',5.)
    with pytest.raises(ValueError,match='Conflicting'):
        solve_elliptic(np.ones((4,5)),None,1.,1.,bc)

def test_original_bytes():
    import hashlib
    from stage2.config import ROOT,STAGE1_SHA256
    assert hashlib.sha256((ROOT/'stage1_electrothermal_simulation.py').read_bytes()).hexdigest()==STAGE1_SHA256

def test_mms_orders(tmp_path,monkeypatch):
    from stage2 import config,verification
    monkeypatch.setattr(config,'RESULTS',tmp_path)
    monkeypatch.setitem(config.SETTINGS,'mms_grids',[[61,31],[121,61]])
    result=verification.mms().groupby(['problem','scheme']).tail(1)
    for _,r in result.iterrows():
        target=2 if r.scheme=='halfcell' else 1
        assert abs(r.p_L2-target)<.06
        assert abs(r.p_Linf-target)<.06

def test_analysis_known_linear_data(tmp_path,monkeypatch):
    import pandas as pd
    from stage2 import config,analysis
    from stage2.coupled import FEEDBACK
    monkeypatch.setattr(config,'RESULTS',tmp_path)
    monkeypatch.setattr(analysis,'RESULTS',tmp_path)
    (tmp_path/'tables').mkdir()
    rows=[]
    for family,k in [('uniform',.6),('bottleneck',2.),('random_A',-.5),('random_B',-.25)]:
        for seed in range(2):
            for beta in [.01,.03,.1,.3]:
                rows.append(dict(id=f'{family}{seed}',family=family,w=8,l=20,eligible=beta<.3,converged=True,
                    beta=beta,E_hot_for_flag_kV_cm=10*beta,coupled_channel_area_fraction=.02,intrinsic_flag=beta>=.3,
                    **{'delta_fb_'+m:k*beta*(1+.01*seed) for m in FEEDBACK}))
    pd.DataFrame(rows).to_csv(tmp_path/'tables/coupled_results.csv',index=False)
    ks=analysis.run()
    b=ks[(ks.group=='bottleneck')&(ks.metric=='C_q_p999')].iloc[0]
    assert abs(b.K_mean-2.01)<1e-12 and b.n_fit==2 and b['sign']=='positive'
    u=ks[(ks.group=='uniform')&(ks.metric=='C_q_p999')].iloc[0]
    assert abs(u.K_mean-.603)<1e-12   # raw value: uniform is NOT subtracted
    gates=pd.read_csv(tmp_path/'tables/hypothesis_gates.csv')
    assert gates.intervals_disjoint.all()
    fits=pd.read_csv(tmp_path/'tables/linearity_check.csv')
    assert (fits.n_used==3).all()
    sweep=pd.read_csv(tmp_path/'tables/threshold_sweep.csv')
    assert sweep.hypothetical_threshold.all()
    # E limit 1 kV/cm keeps beta 0.01, 0.03, 0.1 only -> 3 points.
    z=sweep[(sweep.E_limit_kV_cm.astype(str)=='1.0')&(sweep.group=='bottleneck')&(sweep.metric=='C_q_p999')].iloc[0]
    assert z.n_fit==2


# ---------------- v2 tests ----------------
V2_SPECS=[dict(id='uniform',family='uniform',mode='uniform',seed=None),
          dict(id='b_w4_l10_r0.05',family='bottleneck',mode='bottleneck',seed=None,w=4,l=10,ratio=.05),
          dict(id='b_w12_l30_r0.2',family='bottleneck',mode='bottleneck',seed=None,w=12,l=30,ratio=.2),
          dict(id='r_3',family='random',mode='random',seed=3,cv=.5),
          dict(id='m_2',family='mixed',mode='mixed',seed=2,cv=.3,w=8,l=20,ratio=.05)]

@pytest.mark.parametrize('spec',V2_SPECS,ids=[s['id'] for s in V2_SPECS])
def test_halfcell_joule_heat_equals_electrical_power(spec):
    from stage2.metrics_ext import evaluate
    from stage2.verification import energy
    for voltage in [1.,7.3]:
        met,raw=evaluate(spec,scheme='halfcell',voltage=voltage)
        iv=met['I_phys']*voltage
        assert abs(met['P_phys']-iv)/iv<1e-10
        e=energy(raw,'halfcell')
        assert abs(e['Q_sink']-e['P_injected'])/e['P_injected']<1e-10
        assert abs(e['Q_sink']+e['omitted_dirichlet_heat']-iv)/iv<1e-10

def test_stage1_scheme_unchanged_by_v2():
    from stage2.metrics_ext import evaluate
    spec=V2_SPECS[1]
    met,_=evaluate(spec,scheme='stage1')
    orig,_=s1.run_simulation(nx=121,ny=61,mode='bottleneck',contact_width=2,contact_sigma_ratio=1.,
        N0=1e16,neck_width=4,neck_length=10,neck_doping_ratio=.05)
    for m in ['C_J_p99','C_q_p99','heat_frac_top1','dT_max','P_heat_raw']:
        assert abs(met[m]-orig[m])<=1e-10*abs(orig[m])

@pytest.mark.parametrize('w,l',[(4,10),(8,20),(12,30)])
def test_channel_mask_matches_doping_map(w,l):
    from stage2.metrics_ext import channel_mask,make_map
    spec=dict(id='x',family='bottleneck',mode='bottleneck',seed=None,w=w,l=l,ratio=.05)
    cm=channel_mask(spec); n=make_map(spec)
    assert cm.sum()==w*l
    assert np.allclose(n[cm],n.max())
    # Nodes of the barrier columns outside the channel are low-doped.
    cols=np.where(cm.any(axis=0))[0]
    assert np.all(n[~cm.any(axis=1)][:,cols]<n.max())

def test_paired_cases_logic():
    import pandas as pd
    from stage2.stage1_reanalysis import paired_cases,paired_summary
    rows=[]
    for l in [10,20]:
        for w,val in zip([4,8,12],[3.,2.,1.] if l==20 else [1.,2.,0.5]):
            rows.append(dict(l=l,ratio=.1,w=w,X=val))
    c=paired_cases(pd.DataFrame(rows),['X']); s=paired_summary(c)
    assert s.n_monotone.iloc[0]==1 and s.n_pairs.iloc[0]==2
    assert np.isclose(c[c.l==20].r_4_8.iloc[0],1.5)
    assert s.non_monotone_cases.iloc[0]=='l10_r0.1'

def test_instance_slope_through_origin():
    import pandas as pd
    from stage2.analysis import instance_fits
    from stage2.coupled import FEEDBACK
    beta=np.array([.01,.03,.1,.3,1.])
    d=pd.DataFrame(dict(id='a',family='bottleneck',w=4,l=10,coupled_channel_area_fraction=.02,beta=beta,converged=True))
    for m in FEEDBACK: d['delta_fb_'+m]=-.07*beta
    f=instance_fits(d,pd.Series(True,index=d.index))
    assert np.allclose(f.K,-.07) and (f.n_used==3).all()
    assert np.allclose(f.linearity_spread,0)

def test_validity_uses_hot_region_field(monkeypatch):
    from stage2 import coupled
    unc=dict(E_hot_max_kV_cm=2.,E_global_max_kV_cm=9.); met=dict(E_hot_max_kV_cm=2.5,E_global_max_kV_cm=9.5)
    raw=dict(T=np.full((3,3),310.),N_map=np.full((3,3),1e16)); uraw=dict(T=np.full((3,3),305.))
    v=coupled.validity(unc,met,raw,uraw)
    assert v['field_flag'] is None and v['eligible'] is False
    monkeypatch.setitem(coupled.MC['E_lowfield_limit_kV_cm'],'value',3.)
    v=coupled.validity(unc,met,raw,uraw)
    assert v['field_flag'] is False and v['E_hot_for_flag_kV_cm']==2.5
    monkeypatch.setitem(coupled.MC['E_lowfield_limit_kV_cm'],'value',2.2)
    assert coupled.validity(unc,met,raw,uraw)['field_flag'] is True


# ---------------- v2-A field-dependent mobility tests ----------------
def test_sigma_hf_formula_known_points():
    from stage2.fieldcoupled import sigma_hf,hf_params
    n=np.array([1e16]); mu=float(s1.mu_n_masetti_phosphorus(n)[0])
    vsat,_=hf_params(300.,'caughey_thomas_b2')
    E=float(vsat/mu)*100.   # V/m such that mu*E/vsat = 1
    lf=float(s1.doping_to_sigma(n)[0])
    assert np.isclose(float(sigma_hf(n,300.,E,'caughey_thomas_b2')[0]),lf/np.sqrt(2),rtol=1e-12)
    assert np.isclose(float(sigma_hf(n,300.,0.,'jacoboni')[0]),lf,rtol=1e-14)
    v,b=hf_params(300.,'jacoboni')
    assert np.isclose(float(v),1.53e9*300**-.87) and np.isclose(float(b),2.57e-2*300**.66)
    v,b=hf_params(np.array([300.,330.]),'scharf_klanner_b1')
    assert np.allclose(v,[1.03e7,1.03e7*1.1**-.226]) and np.allclose(b,1.)
    # beta = 1: 1/mu = 1/mu_LF + E/vsat (Trofimenkoff form) exactly.
    E=2e5; sig=float(sigma_hf(n,300.,E,'scharf_klanner_b1')[0])
    mu_expected=1/(1/mu+(E/100)/1.03e7)
    assert np.isclose(sig,lf*mu_expected/mu,rtol=1e-12)

@pytest.mark.parametrize('variant',['scharf_klanner_b1','caughey_thomas_b2','jacoboni'])
def test_field_state_uniform_bar_analytic(variant):
    from stage2.fieldcoupled import solve_state,sigma_hf
    from stage2.metrics_ext import evaluate,make_map
    u=dict(id='uniform',family='uniform',mode='uniform',seed=None); n=make_map(u)
    V=30.; lf,raw=evaluate(u,scheme='halfcell',voltage=V,N=n)
    # Start from a deliberately wrong field so the iteration has to work.
    m,_,info=solve_state(u,n,V,variant,False,0.5*np.hypot(raw['Ex'],raw['Ey']),raw['T'])
    E=V/120e-6; exact=float(sigma_hf(np.array([1e16]),300.,E,variant)[0])*E*60e-6
    # Picard stops at a relative field update of 1e-6 (SETTINGS['field_tolerance']).
    assert info['converged'] and abs(m['I_phys']/exact-1)<1e-6

def test_field_disabled_limit_matches_low_field(monkeypatch):
    from stage2 import fieldcoupled
    from stage2.metrics_ext import reference
    # Very large vsat -> no velocity saturation -> E state equals LF state, ET equals T-only coupling.
    monkeypatch.setitem(fieldcoupled.MC['hf_vsat_prefactor_cm_s'],'value',1e30)
    r=fieldcoupled.solve(reference(),3.,'caughey_thomas_b2')
    assert r['converged']
    assert max(abs(r['dE_'+m]) for m in ['heat_frac_top1','C_q_p999','C_J_p999','I_phys'])<1e-12
    from stage2.coupled import solve as tsolve
    t,_=tsolve(reference(),3.)
    for m in ['heat_frac_top1','C_q_p999','C_J_p999','I_phys']:
        assert abs(r['dth_'+m]-t['delta_fb_'+m])<1e-6
