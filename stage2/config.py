from pathlib import Path
import warnings

ROOT = Path(__file__).resolve().parents[1]
RESULTS_V1 = ROOT / 'results_stage2'
RESULTS = ROOT / 'results_stage2_v2'
STAGE1_SHA256 = 'dfdf98f2f07749f38fd521ad1a99aeccd33296344793ed96da01639571a29fc3'
SETTINGS = dict(nx=121, ny=61, Lx=120e-6, Ly=60e-6, N0=1e16,
                T0=300., contact_width_um=2., contact_ratio=1.,
                widths=[4,8,12], lengths=[10,20,30], ratios=[.05,.1,.2],
                corr_len_um=5., random_seeds=list(range(30)), mixed_seeds=list(range(20)),
                match_A_seeds=list(range(1000,1030)), match_B_seeds=list(range(2000,2020)),
                deltaT_refs=[1.,3.,10.,30.,100.], omega=.5, tolerance=1e-6,
                max_iterations=200, bootstrap_reps=2000, bootstrap_seed=732019,
                boundary_scheme='halfcell', match_tolerance=.01,
                mms_grids=[[31,16],[61,31],[121,61],[241,121]],
                grids=[[61,31],[121,61],[241,121]], contact_ratios=[1,3,10,100],
                hypothetical_E_limits_kV_cm=[1.,2.,3.,5.,10.], fit_points=3,
                channel_area_threshold=.01, intrinsic_ratio_limit=.01,
                hf_variants=['scharf_klanner_b1','jacoboni','caughey_thomas_b2'], field_tolerance=1e-6)
# No unverified literature values are supplied. Unknown validity is NOT False.
MATERIAL_CONSTANTS = {
    'electron_charge_C': {'value':1.602176634e-19, 'source':'CODATA exact SI value (NIST), as in Stage 1'}, # source filled (see string)
    'thermal_k_W_mK': {'value':148., 'source':'Stage 1 value, cited there to Glassbrenner & Slack, Phys. Rev. 134, A1058 (1964) (not read here). Note: Ioffe NSM Si (ioffe.ru/SVA/NSM/Semicond/Si/thermal.html) lists 1.3 W/(cm K); Stage 1 kept 130 as a sensitivity case'}, # source filled (see string)
    'E_lowfield_limit_kV_cm': {'value':None, 'source':'intentionally unset: v2-A models the field effect explicitly (fieldcoupled.py) instead of using a fixed limit'}, # source filled (see string)
    'ni_model': {'value':'varshni_prefactor', 'source':'READ by Claude 2026-10-29: n_i = sqrt(Nc*Nv)*exp(-Eg/2kT), Ioffe NSM Si database (ioffe.ru/SVA/NSM/Semicond/Si/bandstr.html)'}, # source filled (see string)
    'ni_prefactor_cm3_K_power': {'value':float((6.2e15*3.5e15)**.5), 'source':'READ by Claude 2026-10-29: sqrt(Nc0*Nv0), Nc=6.2e15*T^1.5, Nv=3.5e15*T^1.5 cm^-3, Ioffe NSM Si'}, # source filled (see string)
    'ni_temperature_power': {'value':1.5, 'source':'READ by Claude 2026-10-29: Nc, Nv proportional to T^1.5, Ioffe NSM Si'}, # source filled (see string)
    'Eg0_eV': {'value':1.17, 'source':'READ by Claude 2026-10-29: Eg(T)=1.17-4.73e-4*T^2/(T+636), Ioffe NSM Si (original attributed to Thurmond 1975)'}, # source filled (see string)
    'Eg_a_eV_K': {'value':4.73e-4, 'source':'READ by Claude 2026-10-29: same as Eg0_eV'}, # source filled (see string)
    'Eg_b_K': {'value':636., 'source':'READ by Claude 2026-10-29: same as Eg0_eV'}, # source filled (see string)
    'kB_eV_K': {'value':8.617333262e-5, 'source':'CODATA exact value (k = 1.380649e-23 J/K divided by e)'}, # source filled (see string)
    # High-field (velocity saturation) mobility: mu = mu_LF / (1 + (mu_LF*E/vsat)^b)^(1/b).
    # Two variants are run because the exponent b is the dominant uncertainty.
    'hf_sk_vsat_300_cm_s': {'value':1.03e7, 'source':'READ by Claude 2026-10-29: Scharf & Klanner, Precision measurement of the carrier drift velocities in <100> silicon, JINST 10, C11008 (2015), DOI 10.1088/1748-0221/10/11/C11008, arXiv:1509.04183, Table 1(b): electrons, field range 0-50 kV/cm, 233-333 K, mu = 1/(1/mu0 + E/vsat) i.e. beta = 1'},
    'hf_sk_vsat_T_exponent': {'value':-.226, 'source':'same as hf_sk_vsat_300_cm_s (Table 1(b), alpha for vsat)'},
    'hf_sk_beta': {'value':1., 'source':'same as hf_sk_vsat_300_cm_s (Trofimenkoff form, beta = 1 for electrons)'},
    'hf_vsat_prefactor_cm_s': {'value':1.53e9, 'source':'READ by Claude 2026-10-29: Allpix Squared documentation, Jacoboni-Canali model (same URL as stage1_mobility): electrons v_m = 1.53e9*T^-0.87 cm/s, citing Jacoboni et al., Solid-State Electron. 20, 77 (1977), DOI 10.1016/0038-1101(77)90054-5, Table 5'},
    'hf_vsat_T_exponent': {'value':-.87, 'source':'READ by Claude 2026-10-29: same as hf_vsat_prefactor_cm_s'},
    'hf_beta_jacoboni_prefactor': {'value':2.57e-2, 'source':'READ by Claude 2026-10-29: Allpix Squared documentation, Jacoboni-Canali model: electrons beta = 2.57e-2*T^0.66 (about 1.11 at 300 K)'},
    'hf_beta_jacoboni_T_exponent': {'value':.66, 'source':'READ by Claude 2026-10-29: same as hf_beta_jacoboni_prefactor'},
    'hf_beta_caughey_thomas': {'value':2., 'source':'READ by Claude 2026-10-29: BOUNDING SENSITIVITY ONLY: beta = 2 is the value commonly attributed to Caughey & Thomas, Proc. IEEE 55(12), 2192 (1967) for electrons; original not read. Uses the Jacoboni vsat'},
    'stage1_mobility': {'value':{'mu0':68.5,'mu_max_300':1414.,'T_exponent':-2.5,
         'Cr':9.20e16,'alpha':.711,'mu1':56.1,'Cs':3.41e20,'beta':1.98},
         'source':'READ by Claude 2026-10-29: Allpix Squared documentation, carrier mobility, Masetti model (allpix-squared.docs.cern.ch/docs/06_models/02_carrier_mobility), identical values incl. mu_max(T) = 1414*(T/300)^-2.5; it cites Masetti et al., IEEE Trans. Electron Devices 30, 764 (1983), DOI 10.1109/T-ED.1983.21207'},
}
SETTINGS['thermal_k'] = MATERIAL_CONSTANTS['thermal_k_W_mK']['value']

def warn_materials():
    missing = [k for k,v in MATERIAL_CONSTANTS.items() if not v['source']]
    if missing:
        warnings.warn('SOURCE TODO: '+', '.join(missing), RuntimeWarning)

def save_table(rows, name):
    import pandas as pd
    dest = RESULTS / 'tables'
    dest.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(dest / (name+'.csv'), index=False)
    return df
