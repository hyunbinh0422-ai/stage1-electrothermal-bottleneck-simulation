import numpy as np
import stage1_electrothermal_simulation as s1
from .config import SETTINGS as S
from .solvers import solve_elliptic,potential_bc,thermal_bc,volume_weights,solve_thermal_rise

METRICS=['C_J_p99','C_q_p99','heat_frac_top1','C_T','dT_max','P_heat_raw','dT_over_P']
# v2 primary-analysis metrics (heat_frac_top1 is the primary concentration metric).
PAIRED_METRICS=['heat_frac_top1','C_q_p999','C_J_p999','C_q_p99','C_J_p99','dT_over_P','dT_max','C_T']
EXTRA=['C_J_p95','C_q_p95','C_J_p999','C_q_p999','C_J','C_q','A_hot_ratio','A_hotT_ratio',
       'G_eff','s_lnsigma','max_E_kV_cm','power_rel_err']

def instances():
    yield dict(id='uniform',family='uniform',mode='uniform',seed=None)
    for w in S['widths']:
        for l in S['lengths']:
            for r in S['ratios']:
                yield dict(id=f'b_w{w}_l{l}_r{r}',family='bottleneck',mode='bottleneck',seed=None,w=w,l=l,ratio=r)
    for seed in S['random_seeds']:
        yield dict(id=f'r_{seed}',family='random',mode='random',seed=seed,cv=.5)
    for seed in S['mixed_seeds']:
        yield dict(id=f'm_{seed}',family='mixed',mode='mixed',seed=seed,cv=.3,w=8,l=20,ratio=.05)

def reference():
    return dict(id='b_w8_l20_r0.05',family='bottleneck',mode='bottleneck',seed=None,w=8,l=20,ratio=.05)

def geometry(nx=121,ny=61):
    return S['Lx']/(nx-1),S['Ly']/(ny-1)

def map_kwargs(spec,nx=121,ny=61):
    dx,dy=geometry(nx,ny)
    kw=dict(mode=spec['mode'],N0=S['N0'],seed=spec.get('seed'))
    if spec['mode'] in ('random','mixed'):
        kw.update(cv=spec['cv'],corr_len=S['corr_len_um']*1e-6/dx)
    if spec['mode']=='bottleneck':
        kw.update(neck_width=s1.um_to_cells(spec['w'],dy),neck_length=s1.um_to_cells(spec['l'],dx),neck_doping_ratio=spec['ratio'])
    if spec['mode']=='mixed':
        kw.update(barrier_width=s1.um_to_cells(spec['l'],dx),channel_width=s1.um_to_cells(spec['w'],dy),low_dop_ratio=spec['ratio'])
    return kw

def make_map(spec,nx=121,ny=61):
    return s1.make_doping_map(nx,ny,**map_kwargs(spec,nx,ny))

def channel_mask(spec,nx=121,ny=61):
    """Nodes of the high-doping channel inside the barrier, using the exact index
    arithmetic of stage1 make_doping_map (barrier mode, one channel). None if no channel."""
    if spec.get('mode') not in ('bottleneck','mixed'):
        return None
    dx,dy=geometry(nx,ny)
    bw=s1.um_to_cells(spec['l'],dx); cw=s1.um_to_cells(spec['w'],dy)
    cx=nx//2; x0=max(0,cx-bw//2); x1=min(nx,cx+bw//2)
    cy=ny//2; y0=max(0,cy-cw//2); y1=min(ny,cy+cw//2)
    m=np.zeros((ny,nx),dtype=bool); m[y0:y1,x0:x1]=True
    return m

def q_halfcell(v,sig,dx,dy):
    """Joule heat consistent with halfcell control volumes.

    Each face carries heat sigma_f*E_f^2 times the area it represents (faces lying on a
    Neumann/Dirichlet boundary row or column represent half an area). The face heat is
    split equally between its two nodes, and the node density is that heat divided by
    the node control-volume area (1/2 on edges, 1/4 at corners). Hence
    sum(q * control_volume) = sum over faces of sigma_f E_f^2 * face_area, which equals
    the electrical power I*V of the halfcell potential solution.
    """
    sx,ex,_,sy,ey,_=s1._compute_face_fields(v,sig,dx,dy)
    ny,nx=v.shape
    wrow=np.ones(ny); wrow[[0,-1]]=.5      # x-faces on bottom/top rows: half height
    wcol=np.ones(nx); wcol[[0,-1]]=.5      # y-faces on left/right columns: half width
    hx=sx*ex**2*dx*dy*wrow[:,None]         # (ny, nx-1) heat per face [W/m]
    hy=sy*ey**2*dx*dy*wcol[None,:]         # (ny-1, nx)
    heat=np.zeros((ny,nx))
    heat[:,:-1]+=.5*hx; heat[:,1:]+=.5*hx
    heat[:-1,:]+=.5*hy; heat[1:,:]+=.5*hy
    return heat/(volume_weights((ny,nx),'halfcell')*dx*dy)

def extended(raw,dx,dy,voltage=1.,scheme='stage1'):
    n=raw['N_map']; sig=raw['sigma_eff']; v=raw['V']; q=raw['q']; t=raw['T']
    mask=raw['active_mask_electrical']; tm=raw['active_mask_thermal']
    out={**s1.compute_metrics(raw['Jmag'],q,mask=mask),**s1.compute_temperature_metrics(t,mask=tm)}
    for name,arr in [('J',raw['Jmag']),('q',q)]:
        out[f'C_{name}_p999']=float(np.percentile(arr[mask],99.9)/max(arr[mask].mean(),1e-12))
    _,ex,jx,_,ey,_=s1._compute_face_fields(v,sig,dx,dy)
    e_node=np.hypot(raw['Ex'],raw['Ey'])
    out['max_E_kV_cm']=float(max(e_node.max(),np.abs(ex).max(),np.abs(ey).max())/1e5)
    out['E_global_max_kV_cm']=out['max_E_kV_cm']
    # Field where heat is actually generated: top 1% q nodes of the active region.
    hot=mask&(q>=np.percentile(q[mask],99))
    out['E_hot_max_kV_cm']=float(e_node[hot].max()/1e5)
    out['E_hot_median_kV_cm']=float(np.median(e_node[hot])/1e5)
    # Preserve Stage 1's unweighted sum as the requested G_eff definition.
    out['I_total']=float(jx[:,-1].sum()*dy)
    ileft=float(jx[:,0].sum()*dy)
    electrical_power=abs(voltage)*abs((ileft+out['I_total'])/2)
    out['power_rel_err']=abs(electrical_power-q.sum()*dx*dy)/max(electrical_power,1e-18)
    wy=np.ones(n.shape[0]); wy[[0,-1]]=.5
    out['I_total_halfcell']=float(np.sum(jx[:,-1]*wy)*dy)
    out['s_lnsigma']=float(np.std(np.log(s1.doping_to_sigma(n)[mask]),ddof=0))
    out['N_low']=float(n.min()); out['N_channel']=float(n[n.shape[0]//2,n.shape[1]//2])
    out['P_heat_raw']=float(q.sum()*dx*dy)
    out['P_weighted']=float(np.sum(q*volume_weights(q.shape,scheme))*dx*dy)
    # Physical (scheme-consistent) current and power. stage1: unit weights; halfcell: control volumes.
    out['I_phys']=out['I_total_halfcell'] if scheme=='halfcell' else out['I_total']
    out['P_phys']=out['P_weighted']
    out['G_eff']=out['I_phys']/voltage
    out['power_consistency_rel']=abs(out['P_phys']-out['I_phys']*voltage)/max(abs(out['I_phys']*voltage),1e-300)
    out['dT_over_P']=out['dT_max']/out['P_phys']
    cm=raw.get('channel_mask')
    if cm is not None:
        out['channel_area_fraction']=float((cm&mask).sum()/mask.sum())
        thr=np.percentile(q[mask],99)
        top=mask&(q>=thr)
        out['p99_inside_channel']=float((top&cm).sum()/max(top.sum(),1))
    else:
        out['channel_area_fraction']=np.nan; out['p99_inside_channel']=np.nan
    return out

def evaluate(spec,nx=121,ny=61,scheme='stage1',contact_ratio=1.,voltage=1.,N=None,T_sigma=300.,q_dist='auto',sigma_bulk=None):
    """q_dist: 'auto' uses the scheme-consistent heat ('halfcell' heat for the halfcell scheme);
    'stage1' forces the original Stage 1 face-to-node distribution (v1 behaviour, for comparison)."""
    dx,dy=geometry(nx,ny); cw=s1.um_to_cells(S['contact_width_um'],dx,min_cells=0)
    n=make_map(spec,nx,ny) if N is None else N
    # sigma_bulk (optional) overrides the low-field sigma(N, T) map, e.g. with field-dependent mobility.
    bulk=s1.doping_to_sigma(n,T_sigma) if sigma_bulk is None else np.asarray(sigma_bulk,dtype=float)
    sig=s1.apply_contact_layers(bulk,cw,contact_ratio)
    v=solve_elliptic(sig,None,dx,dy,potential_bc(voltage),scheme)
    ex,ey,jx,jy,j,q=s1.compute_fields_consistent(v,sig,dx,dy)
    if q_dist not in ('auto','stage1'): raise ValueError('q_dist must be auto or stage1')
    if scheme=='halfcell' and q_dist=='auto':
        q=q_halfcell(v,sig,dx,dy)
    k=np.full_like(n,S['thermal_k'])
    # Solve temperature rise in halfcell to avoid absolute-temperature cancellation.
    t=(solve_thermal_rise(q,S['thermal_k'],dx,dy)+S['T0'] if scheme=='halfcell' else
       solve_elliptic(k,q,dx,dy,thermal_bc(S['T0']),scheme))
    raw=dict(N_map=n,sigma_bulk=bulk,sigma_eff=sig,V=v,Ex=ex,Ey=ey,Jx=jx,Jy=jy,Jmag=j,q=q,T=t,
        active_mask_electrical=s1.make_active_region_mask(n.shape,exclude_lr=max(1,cw)),
        active_mask_thermal=s1.make_active_region_mask(n.shape,exclude_lr=max(1,cw),exclude_tb=1),
        channel_mask=channel_mask(spec,nx,ny))
    return {**spec,**extended(raw,dx,dy,voltage,scheme),'q_dist':('halfcell' if scheme=='halfcell' and q_dist=='auto' else 'stage1')},raw
