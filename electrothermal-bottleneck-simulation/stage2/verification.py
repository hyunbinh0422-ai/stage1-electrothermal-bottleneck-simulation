import numpy as np
import pandas as pd
import sympy as sp
import stage1_electrothermal_simulation as s1
from .config import SETTINGS as S,save_table
from .solvers import solve_elliptic,potential_bc,thermal_bc,volume_weights
from .metrics_ext import instances,evaluate,METRICS
from .stage1_reanalysis import by_width

def regression():
    rows=[]
    for spec in instances():
        if spec['family'] not in ['uniform','bottleneck']: continue
        _,raw=evaluate(spec)
        c=raw['sigma_eff']; q=raw['q']; k=np.full_like(c,148.)
        vp=s1.solve_potential(c); tp=s1.solve_temperature(q,k)
        rows.append(dict(id=spec['id'],potential_abs_error=np.max(np.abs(vp-raw['V'])),
                         temperature_abs_error=np.max(np.abs(tp-raw['T']))))
    return save_table(rows,'solver_regression')

def mms():
    x,y=sp.symbols('x y',real=True)
    lx=sp.Rational(120,10**6); ly=sp.Rational(60,10**6)
    X=x/lx; Y=y/ly
    v=(1-X)+sp.Rational(3,10)*sp.sin(sp.pi*X)*sp.cos(sp.pi*Y)
    sigma=sp.Integer(200)*(1+sp.Rational(1,2)*sp.cos(2*sp.pi*X)*sp.cos(sp.pi*Y))
    t=300+10*sp.sin(sp.pi*Y/2)*(1+sp.Rational(3,10)*sp.cos(sp.pi*X))
    k=148*(1+sp.Rational(1,5)*sp.cos(sp.pi*X)*sp.cos(sp.pi*Y))
    problems=[('potential',v,sigma),('temperature_constant',t,sp.Integer(148)),('temperature_variable',t,k)]
    rows=[]; formulas=[]
    for name,u,c in problems:
        f=-sp.diff(c*sp.diff(u,x),x)-sp.diff(c*sp.diff(u,y),y)
        formulas.append(dict(problem=name,solution=str(u),coefficient=str(c),source=str(f)))
        if name=='potential':
            assert sp.simplify(sp.diff(u,y).subs(y,0))==0
            assert sp.simplify(sp.diff(u,y).subs(y,ly))==0
        else:
            for axis,value in [(x,0),(x,lx),(y,ly)]:
                assert sp.simplify(sp.diff(u,axis).subs(axis,value))==0
        uf=sp.lambdify((x,y),u,'numpy'); cf=sp.lambdify((x,y),c,'numpy'); ff=sp.lambdify((x,y),f,'numpy')
        for scheme in ['stage1','halfcell']:
            prev=None
            for nx,ny in S['mms_grids']:
                dx=float(lx)/(nx-1); dy=float(ly)/(ny-1)
                xx,yy=np.meshgrid(np.linspace(0,float(lx),nx),np.linspace(0,float(ly),ny))
                exact=np.broadcast_to(uf(xx,yy),xx.shape); coef=np.broadcast_to(cf(xx,yy),xx.shape)
                src=np.broadcast_to(ff(xx,yy),xx.shape)
                bc=potential_bc() if name=='potential' else thermal_bc()
                if name=='potential': bc.update(left=('dirichlet',exact[:,0]),right=('dirichlet',exact[:,-1]))
                else: bc['bottom']=('dirichlet',exact[0,:])
                numerical=solve_elliptic(coef,src,dx,dy,bc,scheme)
                err=numerical-exact
                l2=np.sqrt(np.mean(err**2)); linf=np.max(np.abs(err))
                rows.append(dict(problem=name,scheme=scheme,nx=nx,ny=ny,h_m=dx,L2=l2,Linf=linf,
                    p_L2=np.log2(prev[0]/l2) if prev else np.nan,
                    p_Linf=np.log2(prev[1]/linf) if prev else np.nan))
                prev=(l2,linf)
    save_table(formulas,'mms_formulas')
    return save_table(rows,'mms_convergence')

def energy(raw,scheme,dx=1e-6,dy=1e-6):
    q=raw['q']; t=raw['T']; w=volume_weights(q.shape,scheme)
    wx=np.ones(q.shape[1])
    if scheme=='halfcell': wx[[0,-1]]=.5
    kface=s1.harmonic_mean(np.full(q.shape[1],S['thermal_k']),np.full(q.shape[1],S['thermal_k']))
    sink=np.sum(kface*(t[1,:]-t[0,:])/dy*wx)*dx
    total=np.sum(q*w)*dx*dy; injected=np.sum(q[1:,:]*w[1:,:])*dx*dy
    physical=volume_weights(q.shape,'halfcell')
    physical_wx=np.ones(q.shape[1]); physical_wx[[0,-1]]=.5
    physical_sink=np.sum(kface*(t[1,:]-t[0,:])/dy*physical_wx)*dx
    physical_injected=np.sum(q[1:,:]*physical[1:,:])*dx*dy
    return dict(P_total=total,P_injected=injected,Q_sink=sink,
        relative_error=(sink-injected)/injected,
        weights='unit_all_nodes' if scheme=='stage1' else 'half_edges_quarter_corners',
        P_total_raw=q.sum()*dx*dy,P_total_physical=np.sum(q*physical)*dx*dy,
        P_injected_physical=np.sum(q[1:,:]*physical[1:,:])*dx*dy,
        Q_sink_physical=physical_sink,
        physical_weight_relative_error=(physical_sink-physical_injected)/physical_injected,
        physical_sink_vs_raw_total_relative_error=(physical_sink-q.sum()*dx*dy)/(q.sum()*dx*dy),
        physical_sink_vs_raw_injected_relative_error=(physical_sink-q[1:,:].sum()*dx*dy)/(q[1:,:].sum()*dx*dy),
        omitted_dirichlet_heat=np.sum(q[0,:]*w[0,:])*dx*dy)

def run():
    reg=regression(); mm=mms(); erows=[]; brows=[]
    for scheme in ['stage1','halfcell']:
        for spec in instances():
            met,raw=evaluate(spec,scheme=scheme)
            e=energy(raw,scheme); iv=met['I_phys']*1.
            erows.append({**spec,'scheme':scheme,**e,'I_times_V':iv,'P_phys':met['P_phys'],
                'power_consistency_rel':met['power_consistency_rel'],
                'sink_plus_bottom_vs_IV_rel':(e['Q_sink']+e['omitted_dirichlet_heat'])/iv-1})
            if spec['family']=='bottleneck': brows.append({**met,'scheme':scheme})
    en=save_table(erows,'energy_balance')
    bs=pd.DataFrame(brows)
    half=by_width(bs[bs.scheme=='halfcell']); orig=by_width(bs[bs.scheme=='stage1'])
    save_table(half,'bottleneck_by_width_halfcell')
    change=half.merge(orig,on=['w','metric'],suffixes=('_halfcell','_stage1'))
    change['relative_change']=change.mean_halfcell/change.mean_stage1-1
    save_table(change,'boundary_scheme_impact')
    save_table([dict(selected='halfcell',reason='finite_volume_control_volumes',
        energy_max_abs_relative_error=en.loc[en.scheme=='halfcell','relative_error'].abs().max(),
        max_abs_core_metric_change=change.relative_change.abs().max())],'boundary_decision')
    print('Solver regression maxima:',reg[['potential_abs_error','temperature_abs_error']].max().to_dict(),flush=True)
    print('Finest MMS orders:',mm.groupby(['problem','scheme']).tail(1)[['problem','scheme','p_L2','p_Linf']].to_string(index=False),flush=True)
    print('Energy max abs relative errors:',en.groupby('scheme').relative_error.agg(lambda v:v.abs().max()).to_dict(),flush=True)
    print('Power consistency (sink+bottom vs I*V):',en.groupby('scheme').sink_plus_bottom_vs_IV_rel.agg(lambda v:v.abs().max()).to_dict(),flush=True)
    print('Boundary max abs relative metric change:',change.relative_change.abs().max(),flush=True)
    return reg,mm,en
