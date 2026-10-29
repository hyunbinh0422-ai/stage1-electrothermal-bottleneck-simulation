import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
from .config import RESULTS,SETTINGS as S,save_table
from .metrics_ext import evaluate,reference,instances
from .matching import bootstrap_mean

def read(name): return pd.read_csv(RESULTS/'tables'/f'{name}.csv')

def save(fig,name):
    dest=RESULTS/'figures'; dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(dest/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)

RATIO_COLORS={.05:'C0',.1:'C1',.2:'C2'}
LENGTH_STYLES={10:':',20:'--',30:'-'}
FAMILY_COLORS={'bottleneck':'C0','mixed':'C3','random_A':'C1','random_B':'C2'}

def fig3():
    m=read('mms_convergence')
    fig,axs=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for ax,(problem,g) in zip(axs,m.groupby('problem',sort=False)):
        for scheme,z in g.groupby('scheme'):
            ax.loglog(z.h_m*1e6,z.L2,'o-',label=scheme)
        h=np.array([.5,4.]); anchor=g.L2.max()
        for p in [1,2]: ax.loglog(h,anchor*(h/4)**p,'--',label=f'slope {p}',alpha=.6)
        ax.set(xlabel='Grid spacing (um)',ylabel='Node RMS error (V)' if problem=='potential' else 'Node RMS error (K)',title=problem.replace('_',' '))
        ax.xaxis.set_major_locator(FixedLocator([.5,1,2,4]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(fontsize=7)
    save(fig,'fig3_mms_convergence')

def fig4():
    maps=[]; metrics=[]; store={}
    for w in S['widths']:
        spec={**reference(),'w':w,'id':f'figure_w{w}'}
        met,raw=evaluate(spec,scheme=S['boundary_scheme']); metrics.append(met)
        maps.append([raw['Jmag'],raw['q'],raw['T']-300])
        for name in ['Jmag','q','T','N_map']: store[f'{name}_w{w}']=raw[name]
    (RESULTS/'arrays').mkdir(parents=True,exist_ok=True)
    np.savez_compressed(RESULTS/'arrays/figure_maps.npz',**store)
    save_table(metrics,'figure_map_metrics')
    fig,axs=plt.subplots(3,3,figsize=(11,8),layout='constrained')
    for r,label in enumerate(['|J| (A/m^2)','q (W/m^3)','Temperature rise (K)']):
        low=min(z[r].min() for z in maps); high=max(z[r].max() for z in maps)
        for col,w in enumerate(S['widths']):
            ax=axs[r,col]; ax.grid(False)
            im=ax.imshow(maps[col][r],origin='lower',extent=[0,120,0,60],vmin=low,vmax=high,aspect='equal')
            ax.set(xlabel='x (um)',ylabel='y (um)')
            if r==0: ax.set_title(f'w = {w} um')
        fig.colorbar(im,ax=list(axs[r,:]),label=label,shrink=.8)
    fig.suptitle(f"V = 1 V; L = 20 um; ratio = 0.05; {S['boundary_scheme']}")
    save(fig,'fig4_bottleneck_maps')

def fig5():
    b=read('bottleneck_all_cases')
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    rows=[]
    for ax,(metric,ylabel) in zip(axs,[('heat_frac_top1','Top-1% heat fraction (1)'),
                                       ('dT_over_P','Maximum temperature rise / P (K m/W)')]):
        for (l,r),g in b.groupby(['l','ratio']):
            g=g.sort_values('w')
            ax.plot(g.w,g[metric],LENGTH_STYLES[int(l)],color=RATIO_COLORS[r],lw=1.2)
            small=g.channel_area_fraction<S['channel_area_threshold']
            ax.scatter(g.w[~small],g[metric][~small],color=RATIO_COLORS[r],s=18,zorder=3)
            ax.scatter(g.w[small],g[metric][small],facecolors='white',edgecolors=RATIO_COLORS[r],s=24,zorder=3)
            for _,z in g.iterrows():
                rows.append(dict(metric=metric,w=z.w,l=l,ratio=r,value=z[metric],
                    open_marker=bool(z.channel_area_fraction<S['channel_area_threshold']),
                    open_marker_reason='channel_area_fraction < 0.01' if z.channel_area_fraction<S['channel_area_threshold'] else ''))
        ax.set(xlabel='Channel width w (um)',ylabel=ylabel); ax.set_xticks(S['widths'])
    handles=[Line2D([],[],color='k',ls=LENGTH_STYLES[l],label=f'L = {l} um') for l in S['lengths']]
    handles+=[Line2D([],[],color=c,marker='o',ls='',label=f'ratio = {r}') for r,c in RATIO_COLORS.items()]
    handles.append(Line2D([],[],color='gray',marker='o',mfc='white',ls='',label='channel area < 1%'))
    axs[1].legend(handles=handles,fontsize=7,loc='best')
    fig.suptitle('Paired width comparison: one line per (length, ratio); halfcell',fontsize=9)
    save(fig,'fig5_width_trend'); save_table(rows,'fig5_source')

def fig6():
    match=read('matching'); b=read('bottleneck_all_cases')
    fig,ax=plt.subplots(figsize=(6,4.5),layout='constrained')
    for (w,g),marker in zip(b.groupby('w'),['o','s','^']):
        ax.scatter(g.C_J_p999,g.C_q_p999,marker=marker,label=f'Bottleneck w={int(w)} um',color='C0')
    for (comp,role),g in match.groupby(['comparison','role']):
        if comp=='A' and role=='reference': continue
        color='C1' if comp=='A' else 'C2' if role=='matched_random' else 'C3'
        label='Random A (matched)' if comp=='A' else 'Random B (matched)' if role=='matched_random' else 'Mixed'
        ax.scatter(g.C_J_p999,g.C_q_p999,label=label,alpha=.7,color=color)
    ax.set(xlabel='C_J,p99.9 (1)',ylabel='C_q,p99.9 (1)'); ax.legend(fontsize=7)
    save(fig,'fig6_cj_vs_cq')

FEEDBACK_PANELS=[('heat_frac_top1','top-1% heat fraction'),('C_q_p999','C_q,p99.9'),('C_J_p999','C_J,p99.9')]

def _feedback_panel(ax,df,col,label,rows,tag):
    """Plot col/beta against beta (log x) per family, with bootstrap bands of the instance mean."""
    for family,color in FAMILY_COLORS.items():
        g=df[(df.family==family)&df.converged]
        xs=[];means=[];lows=[];highs=[]
        for beta,z in g.groupby('beta'):
            vals=z[col]/beta; lo,hi=bootstrap_mean(vals)
            xs.append(beta);means.append(vals.mean());lows.append(lo);highs.append(hi)
            rows.append(dict(panel=tag,family=family,quantity=col,beta=beta,mean_over_beta=vals.mean(),
                ci_low=lo,ci_high=hi,n=len(vals),n_eligible=int(z.eligible.sum())))
        ax.plot(xs,means,'-',color=color,label=family); ax.fill_between(xs,lows,highs,color=color,alpha=.15)
        inval=g[~g.eligible]; val=g[g.eligible]
        off=1+.04*list(FAMILY_COLORS).index(family)
        ax.scatter(inval.beta*off,inval[col]/inval.beta,facecolors='none',edgecolors=color,s=8,alpha=.2,lw=.6)
        ax.scatter(val.beta*off,val[col]/val.beta,color=color,s=6,alpha=.25)
    u=df[(df.family=='uniform')&df.converged].sort_values('beta')
    uvals=u[col]/u.beta
    for _,z in u.iterrows():
        rows.append(dict(panel=tag,family='uniform',quantity=col,beta=z.beta,mean_over_beta=z[col]/z.beta,n=1,n_eligible=int(z.eligible)))
    ax.axhline(0,color='gray',lw=.8); ax.set_ylim(-.35,.35)
    ax.text(.02,.97,f'uniform (off scale): {uvals.max():.2f} to {uvals.min():.2f}',transform=ax.transAxes,
            va='top',fontsize=7,bbox=dict(fc='white',ec='gray',lw=.5))
    ax.set_xscale('log'); ax.set(xlabel='beta (1)',ylabel=f'{label}: change / beta (1)')
    ax.legend(fontsize=7,loc='lower right')

def _bools(df):
    for c in ['eligible','converged']: df[c]=df[c].astype(str).str.lower().eq('true')
    return df

def fig7():
    """Low-field (thermal-only) feedback: Delta_fb / beta against beta (log x). Flat = proportional to beta."""
    df=_bools(read('coupled_results'))
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained'); rows=[]
    for ax,(metric,label) in zip(axs,FEEDBACK_PANELS):
        _feedback_panel(ax,df,'delta_fb_'+metric,label,rows,'lowfield')
    fig.suptitle('Thermal feedback with LOW-FIELD mobility (field effect not modelled); bands: bootstrap CI of instance mean; filled: eligible, open: not eligible',fontsize=8)
    save(fig,'fig7_feedback'); save_table(rows,'feedback_plot_summary')

def fig8():
    """Thermal feedback in the presence of velocity saturation, both high-field variants."""
    path=RESULTS/'tables/field_coupled_results.csv'
    if not path.exists(): return
    df=_bools(read('field_coupled_results'))
    variants=list(dict.fromkeys(df.variant))
    fig,axs=plt.subplots(len(variants),3,figsize=(13,3.8*len(variants)),layout='constrained',squeeze=False); rows=[]
    for r,variant in enumerate(variants):
        g=df[df.variant==variant]
        for c,(metric,label) in enumerate(FEEDBACK_PANELS):
            _feedback_panel(axs[r,c],g,'dth_'+metric,label,rows,variant)
            axs[r,c].set_title(f'{variant}: thermal feedback given field',fontsize=8)
    fig.suptitle('d_th = (X[field+T] - X[field only]) / X[field only], divided by beta',fontsize=8)
    save(fig,'fig8_feedback_given_field'); save_table(rows,'fig8_source')
    # Field effect alone (not a slope): mean dE per family against beta.
    fig,axs=plt.subplots(1,len(variants),figsize=(5.5*len(variants),3.8),layout='constrained',squeeze=False); rows=[]
    for c,variant in enumerate(variants):
        ax=axs[0,c]; g=df[(df.variant==variant)&df.converged]
        for family,color in list(FAMILY_COLORS.items())+[('uniform','k')]:
            z=g[g.family==family].groupby('beta').dE_heat_frac_top1.mean()
            ax.plot(z.index,z.values,'o-',color=color,label=family,ms=3)
            rows.extend(dict(variant=variant,family=family,beta=b,mean_dE_heat_frac_top1=v) for b,v in z.items())
        ax.set_xscale('log'); ax.axhline(0,color='gray',lw=.8)
        ax.set(xlabel='beta (1)',ylabel='field effect on top-1% heat fraction (1)',title=variant); ax.legend(fontsize=7)
    fig.suptitle('d_E = (X[field only] - X[low field]) / X[low field]; same applied voltage as the beta axis',fontsize=8)
    save(fig,'fig9_field_effect'); save_table(rows,'fig9_source')

def supp_p99_area():
    c=read('paired_width_cases'); b=read('bottleneck_all_cases')
    c=c[(c.grid=='121x61')&(c.metric=='C_q_p99')]
    area=b[b.w==4].set_index(['l','ratio']).channel_area_fraction
    c=c.assign(area_w4=[area.loc[(l,r)] for l,r in zip(c.l,c.ratio)])
    fig,ax=plt.subplots(figsize=(5.5,4),layout='constrained')
    ok=c.monotone_4_gt_8_gt_12.astype(bool)
    ax.scatter(c.area_w4[ok]*100,c.r_4_8[ok],color='C0',label='monotone (4 > 8 > 12)')
    ax.scatter(c.area_w4[~ok]*100,c.r_4_8[~ok],color='C3',marker='x',s=50,label='not monotone')
    ax.axvline(1,color='gray',ls='--'); ax.axhline(1,color='gray',lw=.8)
    ax.set(xlabel='Channel area of the w = 4 um case (% of active region)',ylabel='C_q,p99(w=4) / C_q,p99(w=8) (1)')
    ax.legend(fontsize=7)
    save(fig,'supp_p99_area'); save_table(c,'supp_p99_area_source')

def supp_field_location():
    met,raw=evaluate(reference(),scheme=S['boundary_scheme'])
    e=np.hypot(raw['Ex'],raw['Ey'])/1e5; q=raw['q']; mask=raw['active_mask_electrical']
    hot=mask&(q>=np.percentile(q[mask],99))
    fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
    im=ax.imshow(e,origin='lower',extent=[0,120,0,60],aspect='equal')
    ax.contour(np.linspace(0,120,e.shape[1]),np.linspace(0,60,e.shape[0]),hot.astype(float),levels=[.5],colors='w',linewidths=1)
    jy,ix=np.unravel_index(np.argmax(np.where(mask,e,-1)),e.shape)
    ax.plot(ix*120/(e.shape[1]-1),jy*60/(e.shape[0]-1),'r*',ms=12,label='max |E| (active region)')
    ax.set(xlabel='x (um)',ylabel='y (um)',title='|E| at V = 1 V; white contour: top-1% heat nodes; L 20, w 8, ratio 0.05')
    ax.legend(fontsize=7,loc='upper right'); fig.colorbar(im,ax=ax,label='|E| (kV/cm)')
    save(fig,'supp_field_location')
    save_table([dict(E_hot_max_kV_cm=met['E_hot_max_kV_cm'],E_global_max_kV_cm=met['E_global_max_kV_cm'],V=1.)],'supp_field_location_source')

def supp():
    history=read('picard_history'); h=history[(history.id==reference()['id'])&(history.deltaT_ref==10)]
    fig,ax=plt.subplots(figsize=(5,3.5),layout='constrained')
    ax.semilogy(h.iteration,h.residual,'o-'); ax.axhline(S['tolerance'],ls='--',color='gray')
    ax.set(xlabel='Picard iteration (1)',ylabel='Relative temperature update (1)')
    save(fig,'supp_picard_convergence')
    alpha=read('alpha_curve'); fig,ax=plt.subplots(figsize=(5,3.5),layout='constrained')
    ax.semilogx(alpha.N_cm3,alpha.alpha_eff); ax.set(xlabel='Donor concentration (cm^-3)',ylabel='alpha_eff (1)')
    save(fig,'supp_alpha_eff')

def run():
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    fig3(); fig4(); fig5(); fig6(); fig7(); fig8(); supp_p99_area(); supp_field_location(); supp()
