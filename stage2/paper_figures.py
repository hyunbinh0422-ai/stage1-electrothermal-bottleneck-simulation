"""Single-column (about 82 mm wide) versions of the thesis figures for the two-column HWP form.

Same data as stage2/figures.py (read from the result CSVs); only layout, size and labels differ.
Symbols follow the thesis text: F_1 = heat_frac_top1, C_{J,99.9} = C_J_p999, C_{q,99.9} = C_q_p999.
Run: python -m stage2.paper_figures  ->  results_stage2_v2/figures_paper/
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from .config import RESULTS, SETTINGS as S
from .metrics_ext import evaluate, reference
from .matching import bootstrap_mean
from .figures import read, _bools

W_IN = 3.25                      # column width in inches (about 82 mm)
OUT = RESULTS / 'figures_paper'
FAM = {'bottleneck': ('C0', 'Bottleneck'), 'mixed': ('C3', 'Mixed'),
       'random_A': ('C1', 'Random A'), 'random_B': ('C2', 'Random B')}
RATIO_COLORS = {.05: 'C0', .1: 'C1', .2: 'C2'}
LENGTH_STYLES = {10: ':', 20: '--', 30: '-'}
VARIANT_LABEL = {'scharf_klanner_b1': 'Scharf–Klanner ($b_E$ = 1, primary)',
                 'jacoboni': 'Jacoboni ($b_E$ ≈ 1.11)', 'caughey_thomas_b2': '$b_E$ = 2 (bounding)'}


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.5, 'axes.titlesize': 6.5,
                         'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
                         'legend.fontsize': 5.5, 'axes.linewidth': .6, 'lines.linewidth': 1.0,
                         'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'axes.grid': True, 'grid.alpha': .2, 'grid.linewidth': .4,
                         'mathtext.default': 'it', 'legend.handlelength': 1.6, 'legend.borderpad': .3,
                         'legend.labelspacing': .25})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=400, bbox_inches='tight', pad_inches=.02)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=.02)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1, Fig. 2 (drawings)
EDGE = '#333333'; FB = '#c0392b'; FE = '#d9730d'; GREY = '#4a4a4a'


def box(ax, x, y, w, h, title, sub=None, fc='white', ec=EDGE, tfs=6.8, sfs=5.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=fc, ec=ec, lw=.8))
    if sub:
        ax.text(x, y + .2 * h, title, ha='center', va='center', fontweight='bold', fontsize=tfs)
        ax.text(x, y - .2 * h, sub, ha='center', va='center', fontsize=sfs, color=GREY, linespacing=1.2)
    else:
        ax.text(x, y, title, ha='center', va='center', fontweight='bold', fontsize=tfs)


def arrow(ax, p, q, color=EDGE, rad=0.):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=color, lw=.9,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def fig1():
    fig, ax = plt.subplots(figsize=(W_IN, 2.55)); ax.axis('off')
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.85); ax.set_aspect('equal')
    cx, w, h = 2.45, 4.7, 1.25
    ys = [7.0, 5.15, 3.3, 1.45]
    box(ax, cx, ys[0], w, h, 'Nonuniform doping', 'bottleneck, random, mixed', tfs=6.5)
    box(ax, cx, ys[1], w, h, 'Current crowding', r'$\mathbf{J}=\sigma\mathbf{E}$;  metric $C_J$', tfs=6.5)
    box(ax, cx, ys[2], w, h, 'Joule heating', r'$q=|\mathbf{J}|^2/\sigma$;  $F_1$, $C_q$', tfs=6.5)
    box(ax, cx, ys[3], w, h, 'Temperature rise', r'$\nabla\cdot(k\nabla T)+q=0$', tfs=6.5)
    for a, b in zip(ys[:-1], ys[1:]): arrow(ax, (cx, a - h / 2), (cx, b + h / 2))
    fx, fw, fh = 8.1, 3.7, 1.45
    box(ax, fx, 2.2, fw, fh, 'Thermal feedback', 'mobility falls\nas $T$ rises', fc='#fbeaea', ec=FB, tfs=5.9)
    box(ax, fx, 5.9, fw, fh, 'Velocity saturation', 'mobility falls\nas $|E|$ rises', fc='#fdf0e3', ec=FE, tfs=5.9)
    arrow(ax, (cx + w / 2, ys[3] - .1), (fx - fw / 2, 2.2 - .35), color=FB)
    arrow(ax, (fx - fw / 2, 2.2 + .35), (cx + w / 2, ys[1] - .3), color=FB)
    ax.text(fx, .95, 'σ changes, current\nredistributes', ha='center', va='center', fontsize=5.3,
            color=FB, linespacing=1.15)
    arrow(ax, (cx + w / 2, ys[1] + .3), (fx - fw / 2, 5.9 - .3), color=FE)
    arrow(ax, (fx - fw / 2, 5.9 + .3), (cx + w / 2, ys[1] + .55), color=FE, rad=.25)
    save(fig, 'fig1_concept')


def fig2():
    fig, ax = plt.subplots(figsize=(W_IN, 3.55)); ax.axis('off')
    ax.set_xlim(0, 10); ax.set_ylim(.0, 10.9); ax.set_aspect('equal')
    cx, w, h, gap = 3.55, 5.3, 1.05, 1.42
    steps = [('1. Synthetic doping map', 'bottleneck (27), random, mixed'),
             ('2. Conductivity σ', 'Eqs. (1), (2); Eq. (6) with field'),
             ('3. Potential and current', r'$\nabla\cdot(\sigma\nabla V)=0$, half-cell FV'),
             ('4. Joule heat q', 'per control volume, total = $IV$'),
             ('5. Temperature T', r'$\nabla\cdot(k\nabla T)+q=0$, bottom 300 K'),
             ('6. Converged?', 'updates of $T$ and $E$ < 10$^{-6}$'),
             ('7. Metrics', '$F_1$, $C_J$, $C_q$, $C_T$, $\\Delta T_{max}/P$, $d_E$, $d_{th}$, $K$')]
    ys = [10.2 - i * gap for i in range(len(steps))]
    for (t, s), y in zip(steps, ys):
        box(ax, cx, y, w, h, t, s, fc='#eaf2fb' if t.startswith('6') else 'white', tfs=6.3, sfs=5.4)
    for a, b in zip(ys[:-1], ys[1:]): arrow(ax, (cx, a - h / 2), (cx, b + h / 2))
    ax.text(cx + .15, (ys[5] + ys[6]) / 2, 'yes', fontsize=5.4, va='center', color=GREY)
    lx = cx - w / 2 - .32
    ax.plot([cx - w / 2, lx, lx], [ys[5], ys[5], ys[1]], color=FB, lw=.9)
    arrow(ax, (lx, ys[1]), (cx - w / 2, ys[1]), color=FB)
    ax.text(lx - .2, (ys[1] + ys[5]) / 2, 'no: update σ (Picard, ω = 0.5)', rotation=90, ha='center',
            va='center', fontsize=5.4, color=FB)
    rx, rw, rh = 8.25, 3.4, 1.25
    ax.text(rx, 10.45, 'Three states\nat the same V', ha='center', va='center', fontweight='bold',
            fontsize=6.0, linespacing=1.1)
    st = [(9.05, 'LF', 'σ(N), 300 K', 'white', EDGE), (7.15, 'E', 'σ(N, E), 300 K', '#fdf0e3', FE),
          (5.25, 'E+T', 'σ(N, T, E)', '#fbeaea', FB)]
    for y, t, s, fc, ec in st: box(ax, rx, y, rw, rh, t, s, fc=fc, ec=ec, tfs=6.3, sfs=5.4)
    arrow(ax, (rx, st[0][0] - rh / 2), (rx, st[1][0] + rh / 2), color=FE)
    arrow(ax, (rx, st[1][0] - rh / 2), (rx, st[2][0] + rh / 2), color=FB)
    ax.text(rx + .12, (st[0][0] + st[1][0]) / 2, '$d_E$', fontsize=6, color=FE, va='center')
    ax.text(rx + .12, (st[1][0] + st[2][0]) / 2, '$d_{th}$', fontsize=6, color=FB, va='center')
    box(ax, rx, 3.05, rw, 1.75, 'Voltage', 'uncoupled $\\Delta T_{max}$\n= 1–100 K\n($\\beta$ = 0.008–0.83)',
        tfs=6.3, sfs=5.4)
    box(ax, rx, 1.12, rw, 1.25, 'Verification', 'MMS, energy,\nregression', tfs=6.3, sfs=5.4)
    save(fig, 'fig2_procedure')


# ---------------------------------------------------------------- data figures
def fig3():
    m = read('mms_convergence')
    fig, ax = plt.subplots(figsize=(W_IN, 2.1), layout='constrained')
    names = {'potential': ('o', 'potential'), 'temperature_constant': ('s', 'temperature, const. k'),
             'temperature_variable': ('^', 'temperature, variable k')}
    for (problem, scheme), z in m.groupby(['problem', 'scheme'], sort=False):
        mk, lab = names[problem]
        color = 'C3' if scheme == 'stage1' else 'C0'
        ax.loglog(z.h_m * 1e6, z.L2 / z.L2.max(), marker=mk, ls='-', color=color, ms=3, lw=.8,
                  label=f"{'Stage 1' if scheme == 'stage1' else 'Half-cell'}: {lab}")
    h = np.array([.5, 4.])
    for p, ls in [(1, ':'), (2, '--')]:
        ax.loglog(h, (h / 4) ** p, ls, color='gray', lw=.8, label=f'slope {p}')
    ax.set(xlabel='Grid spacing (µm)', ylabel='Node RMS error (normalized)')
    ax.xaxis.set_major_locator(FixedLocator([.5, 1, 2, 4]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc='lower right', ncol=1)
    save(fig, 'fig3_mms_convergence')


def fig4():
    maps = []
    for w in S['widths']:
        spec = {**reference(), 'w': w, 'id': f'figure_w{w}'}
        met, raw = evaluate(spec, scheme=S['boundary_scheme'])
        maps.append([raw['Jmag'] / 1e6, raw['q'] / 1e12, raw['T'] - 300])
    fig, axs = plt.subplots(3, 3, figsize=(W_IN, 2.15), layout='constrained')
    labels = ['|J| (MA/m²)', 'q (TW/m³)', 'ΔT (K)']
    for r, label in enumerate(labels):
        low = min(z[r].min() for z in maps); high = max(z[r].max() for z in maps)
        for c, w in enumerate(S['widths']):
            ax = axs[r, c]; ax.grid(False)
            im = ax.imshow(maps[c][r], origin='lower', extent=[0, 120, 0, 60], vmin=low, vmax=high,
                           aspect='equal', cmap='inferno' if r == 1 else 'viridis')
            ax.set_xticks([0, 60, 120]); ax.set_yticks([0, 30, 60])
            ax.tick_params(labelsize=5, length=1.5, pad=1)
            if r < 2: ax.set_xticklabels([])
            if c > 0: ax.set_yticklabels([])
            if r == 0: ax.set_title(f'w = {w} µm', fontsize=6, pad=2)
        cb = fig.colorbar(im, ax=list(axs[r, :]), shrink=.9, pad=.01, aspect=12)
        cb.set_label(label, fontsize=5.5); cb.ax.tick_params(labelsize=5, length=1.5)
    fig.supxlabel('x (µm)', fontsize=6); fig.supylabel('y (µm)', fontsize=6)
    save(fig, 'fig4_bottleneck_maps')


def fig5():
    b = read('bottleneck_all_cases')
    fig, axs = plt.subplots(2, 1, figsize=(W_IN, 3.3), layout='constrained', sharex=True)
    for ax, (metric, ylabel, scale) in zip(axs, [('heat_frac_top1', '$F_1$ (1)', 1),
                                                 ('dT_over_P', r'$\Delta T_{max}/P$ (10$^{-3}$ K·m/W)', 1e3)]):
        for (l, r), g in b.groupby(['l', 'ratio']):
            g = g.sort_values('w'); y = g[metric] * scale
            ax.plot(g.w, y, LENGTH_STYLES[int(l)], color=RATIO_COLORS[r], lw=.9)
            small = g.channel_area_fraction < S['channel_area_threshold']
            ax.scatter(g.w[~small], y[~small], color=RATIO_COLORS[r], s=9, zorder=3, lw=0)
            ax.scatter(g.w[small], y[small], facecolors='white', edgecolors=RATIO_COLORS[r], s=11, zorder=3,
                       lw=.7)
        ax.set_ylabel(ylabel); ax.set_xticks(S['widths'])
    axs[1].set_xlabel('Channel width w (µm)')
    handles = [Line2D([], [], color='k', ls=LENGTH_STYLES[l], lw=.9, label=f'L = {l} µm') for l in S['lengths']]
    handles += [Line2D([], [], color=c, marker='o', ms=3, ls='', label=f'ratio {r}') for r, c in RATIO_COLORS.items()]
    handles.append(Line2D([], [], color='gray', marker='o', ms=3, mfc='white', ls='', label='$A_{ch}$ < 1%'))
    axs[0].legend(handles=handles, loc='upper right', ncol=2)
    axs[0].text(.01, .04, '(a)', transform=axs[0].transAxes, fontweight='bold')
    axs[1].text(.01, .04, '(b)', transform=axs[1].transAxes, fontweight='bold')
    save(fig, 'fig5_width_trend')


def fig6():
    match = read('matching'); b = read('bottleneck_all_cases')
    fig, ax = plt.subplots(figsize=(W_IN, 2.35), layout='constrained')
    for (w, g), marker in zip(b.groupby('w'), ['o', 's', '^']):
        ax.scatter(g.C_J_p999, g.C_q_p999, marker=marker, s=10, color='C0', lw=0,
                   label=f'Bottleneck w = {int(w)} µm')
    for (comp, role), g in match.groupby(['comparison', 'role']):
        if comp == 'A' and role == 'reference': continue
        color = 'C1' if comp == 'A' else 'C2' if role == 'matched_random' else 'C3'
        label = 'Random A' if comp == 'A' else 'Random B' if role == 'matched_random' else 'Mixed'
        ax.scatter(g.C_J_p999, g.C_q_p999, label=label, alpha=.75, s=8, color=color, lw=0)
    ref = match[(match.comparison == 'A') & (match.role == 'reference')]
    ax.scatter(ref.C_J_p999, ref.C_q_p999, marker='*', s=40, color='k', label='Reference bottleneck', zorder=4)
    ax.set(xlabel='$C_{J,99.9}$ (1)', ylabel='$C_{q,99.9}$ (1)'); ax.legend(loc='upper left')
    save(fig, 'fig6_cj_vs_cq')


def _panel(ax, df, col, ylabel, show_legend, uniform_on_scale=False):
    for family, (color, label) in FAM.items():
        g = df[(df.family == family) & df.converged & df.eligible]
        xs, means, lows, highs = [], [], [], []
        for beta, z in g.groupby('beta'):
            vals = z[col] / beta
            lo, hi = bootstrap_mean(vals)
            xs.append(beta); means.append(vals.mean()); lows.append(lo); highs.append(hi)
        ax.plot(xs, means, 'o-', color=color, label=label, ms=2.2, lw=.9)
        ax.fill_between(xs, lows, highs, color=color, alpha=.15, lw=0)
    u = df[(df.family == 'uniform') & df.converged].sort_values('beta')
    uv = u[col] / u.beta
    ax.axhline(0, color='gray', lw=.6)
    ax.set_xscale('log'); ax.set_ylabel(ylabel)
    if uniform_on_scale:
        ax.plot(u.beta, uv, 's--', color='k', ms=2.2, lw=.8, label='Uniform')
    else:
        ax.text(.02, .95, f'uniform (off scale): {uv.min():+.2f} to {uv.max():+.2f}', transform=ax.transAxes,
                va='top', fontsize=5.3, bbox=dict(fc='white', ec='gray', lw=.4, pad=1.5))
    if show_legend: ax.legend(loc='lower right', ncol=2)


def _feedback_fig(df, prefix, name):
    """(a) top-1% heat fraction F1 (grid-converged slope), (b) total current I."""
    fig, axs = plt.subplots(2, 1, figsize=(W_IN, 3.2), layout='constrained', sharex=True)
    _panel(axs[0], df, prefix + 'heat_frac_top1', r'$F_1$: change / $\beta$', True)
    _panel(axs[1], df, prefix + 'I_phys', r'$I$: change / $\beta$', False, uniform_on_scale=True)
    lo, hi = axs[0].get_ylim(); m = max(abs(lo), abs(hi), .12); axs[0].set_ylim(-m, m)
    lo, hi = axs[1].get_ylim(); axs[1].set_ylim(min(lo, -.8), max(hi, .05))
    axs[1].legend(handles=[Line2D([], [], color='k', ls='--', marker='s', ms=2.2, lw=.8, label='Uniform')],
                  loc='lower right')
    for ax, tag in zip(axs, ['(a)', '(b)']):
        ax.text(.98, .95, tag, transform=ax.transAxes, ha='right', va='top', fontweight='bold')
    axs[1].set_xlabel(r'$\beta$ (1)')
    save(fig, name)


def fig7():
    df = _bools(read('coupled_results'))
    # Same screening as analysis.run(): converged and intrinsic-carrier check passed.
    df['eligible'] = df.converged & df.intrinsic_flag.astype(str).str.lower().eq('false')
    _feedback_fig(df, 'delta_fb_', 'fig7_feedback')


def fig8():
    df = _bools(read('field_coupled_results'))
    _feedback_fig(df[df.variant == 'scharf_klanner_b1'].copy(), 'dth_', 'fig8_feedback_given_field')


def fig9():
    df = _bools(read('field_coupled_results'))
    variants = list(dict.fromkeys(df.variant))
    fig, axs = plt.subplots(len(variants), 1, figsize=(W_IN, 3.3), layout='constrained', sharex=True, sharey=True)
    for ax, variant in zip(axs, variants):
        g = df[(df.variant == variant) & df.converged]
        for family, (color, label) in list(FAM.items()) + [('uniform', ('k', 'Uniform'))]:
            z = g[g.family == family].groupby('beta').dE_heat_frac_top1.mean() * 100
            ax.plot(z.index, z.values, 'o-', color=color, label=label, ms=2.2, lw=.9)
        ax.axhline(0, color='gray', lw=.6); ax.set_xscale('log')
        ax.text(.02, .92, VARIANT_LABEL.get(variant, variant), transform=ax.transAxes, va='top', fontsize=5.8)
    axs[0].legend(loc='center left', ncol=1, bbox_to_anchor=(0, .45))
    axs[-1].set_xlabel(r'$\beta$ (1)')
    fig.supylabel(r'Field effect $d_E$ on $F_1$ (%)', fontsize=6.5)
    save(fig, 'fig9_field_effect')


def run():
    style()
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8(); fig9()


if __name__ == '__main__':
    run()
