"""Grid sensitivity of the thermal-feedback slope K (primary velocity-saturation model).

Same procedure as fieldcoupled.solve() and analysis.instance_fits(), but on the three grids of
SETTINGS['grids'] for the w = 4, 8, 12 um bottlenecks with L = 20 um and ratio 0.05.
K is the through-origin slope of d_th against beta over Delta T_ref = 1, 3, 10 K.
Run: python -m stage2.grid_feedback  ->  tables/grid_feedback_K.csv, grid_feedback_points.csv
"""
import numpy as np
import pandas as pd
import stage1_electrothermal_simulation as s1
from .config import SETTINGS as S, save_table
from .metrics_ext import evaluate, make_map, reference
from .fieldcoupled import sigma_hf, node_field

VARIANT = 'scharf_klanner_b1'
METRICS = ['C_J_p999', 'heat_frac_top1', 'C_q_p999', 'I_phys']
DT_REFS = [1., 3., 10.]


def state(spec, n, nx, ny, voltage, thermal, e0, t0):
    e = e0.copy(); t = t0.copy() if thermal else np.full_like(n, S['T0'])
    for it in range(1, S['max_iterations'] + 1):
        sig = sigma_hf(n, t, e, VARIANT)
        met, raw = evaluate(spec, nx, ny, scheme=S['boundary_scheme'], voltage=voltage, N=n, sigma_bulk=sig)
        en = node_field(raw); re = float(np.max(np.abs(en - e)) / max(np.max(en), 1e-300))
        e = e + S['omega'] * (en - e); rt = 0.
        if thermal:
            tn = raw['T']; rt = float(np.max(np.abs(tn - t)) / max(np.max(tn - S['T0']), 1e-300))
            t = t + S['omega'] * (tn - t)
        if re < S['field_tolerance'] and rt < S['field_tolerance']:
            break
    sig = sigma_hf(n, t, e, VARIANT)
    met, raw = evaluate(spec, nx, ny, scheme=S['boundary_scheme'], voltage=voltage, N=n, sigma_bulk=sig)
    return met, raw, it


def solve(spec, nx, ny, dt):
    n = make_map(spec, nx, ny)
    unit, _ = evaluate(spec, nx, ny, scheme=S['boundary_scheme'], N=n)
    v = float(np.sqrt(dt / unit['dT_max']))
    lf, lraw = evaluate(spec, nx, ny, scheme=S['boundary_scheme'], voltage=v, N=n)
    me, re_, ie = state(spec, n, nx, ny, v, False, node_field(lraw), lraw['T'])
    mt, rt_, it = state(spec, n, nx, ny, v, True, node_field(re_), lraw['T'])
    alpha = -(np.log(s1.doping_to_sigma(S['N0'], 300.01)) - np.log(s1.doping_to_sigma(S['N0'], 299.99))) / (
        np.log(300.01) - np.log(299.99))
    row = dict(id=spec['id'], w=spec['w'], grid=f'{nx}x{ny}', deltaT_ref=dt, beta=float(alpha * dt / 300.),
               V=v, E_iterations=ie, ET_iterations=it)
    for m in METRICS:
        row['dE_' + m] = (me[m] - lf[m]) / lf[m]
        row['dth_' + m] = (mt[m] - me[m]) / me[m]
    return row


def run():
    rows = []
    for w in S['widths']:
        spec = {**reference(), 'w': w, 'id': f'b_w{int(w)}_l20_r0.05'}
        for nx, ny in S['grids']:
            for dt in DT_REFS:
                rows.append(solve(spec, nx, ny, dt))
                print(rows[-1]['id'], rows[-1]['grid'], dt, flush=True)
    pts = save_table(rows, 'grid_feedback_points')
    out = []
    for (ident, grid), g in pts.groupby(['id', 'grid'], sort=False):
        x = g.beta.to_numpy()
        r = dict(id=ident, w=g.w.iloc[0], grid=grid)
        for m in METRICS:
            y = g['dth_' + m].to_numpy(); r['K_' + m] = float(x @ y / (x @ x))
        out.append(r)
    k = pd.DataFrame(out)
    base = k[k.grid == '121x61'].set_index('id')
    for m in METRICS:
        k['rel_change_vs_121x61_' + m] = [(row['K_' + m] - base.loc[row['id'], 'K_' + m]) / abs(base.loc[row['id'], 'K_' + m])
                                          for _, row in k.iterrows()]
    save_table(k, 'grid_feedback_K')
    return k


if __name__ == '__main__':
    print(run().to_string())
