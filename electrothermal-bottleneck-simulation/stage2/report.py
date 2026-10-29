"""Generate the v2 facts-only gate report exclusively from saved result tables."""
import numpy as np
import pandas as pd
from .config import RESULTS,MATERIAL_CONSTANTS as MC,SETTINGS as S

def read(name): return pd.read_csv(RESULTS/'tables'/f'{name}.csv')
def fmt(v):
    if v is None or (isinstance(v,float) and np.isnan(v)) or (not isinstance(v,(str,bool,list,dict)) and pd.isna(v)): return '미정'
    if isinstance(v,(float,np.floating)): return f'{v:.6g}'
    return str(v).replace('|','/').replace('\n',' ')
def table(df):
    cols=[str(c) for c in df.columns]
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'
def section(title,source,df):
    return f'\n## {title}\n\nSource: `tables/{source}.csv`\n\n'+table(df)

def run():
    parts=['# STAGE 2 GATE REPORT (v2)\n',
           '단위: 총 전류 A/m, 총 줄열 W/m, 온도 K, 전계 kV/cm. 모든 숫자는 아래 CSV를 읽어 생성했다. 해석 문장은 쓰지 않는다.\n']
    gates=[]
    def gate(item,value,criterion,passed,file):
        gates.append(dict(item=item,value=value,criterion=criterion,
            status=('통과' if passed else '실패') if passed is not None else '판정 불가',source=file+'.csv'))
    r=read('solver_regression')
    for metric in ['potential_abs_error','temperature_abs_error']:
        v=r[metric].max(); gate('1차 풀이기 재현 '+metric,v,'< 1e-10',v<1e-10,'solver_regression')
    m=read('mms_convergence').groupby(['problem','scheme'],sort=False).tail(1)
    for _,row in m.iterrows():
        v=row.p_L2; gate(f'MMS {row.problem} {row.scheme} p_L2',v,'1.8 <= p <= 2.2',1.8<=v<=2.2,'mms_convergence')
    en=read('energy_balance'); h=en[en.scheme=='halfcell']
    v=h.power_consistency_rel.abs().max(); gate('halfcell 줄열 = I·V',v,'< 1e-10',v<1e-10,'energy_balance')
    v=h.relative_error.abs().max(); gate('halfcell 바닥 열유속 = 주입 열',v,'< 1e-10',v<1e-10,'energy_balance')
    v=h.sink_plus_bottom_vs_IV_rel.abs().max(); gate('halfcell 바닥 열유속 + 바닥 행 발열 = I·V',v,'< 1e-10',v<1e-10,'energy_balance')
    cr=read('coupled_regression')
    v=max(cr.max_metric_relative_difference.max(),cr.temperature_relative_difference.max())
    gate('결합 해석 회귀(온도 의존성 끔)',v,'< 1e-10',v<1e-10,'coupled_regression')
    tol=read('picard_tolerance_check')
    gate('Picard 허용오차 1e-6 대 1e-8 (유효숫자 4자리)',int(tol.same_four_significant_digits.sum()),f'{len(tol)} metrics',bool(tol.same_four_significant_digits.all()),'picard_tolerance_check')
    match=read('matching'); e=match.matching_relative_error.max()
    gate('s_lnsigma 매칭 오차',e,'< 0.01',bool(match.matched.all()) and e<.01,'matching')
    df=read('coupled_results')
    v=df.target_relative_error.max(); gate('목표 ΔT_ref 달성',v,'< 1e-9',v<1e-9,'coupled_results')
    gate('결합 해석 수렴',int(df.converged.sum()),f'{len(df)} conditions',bool(df.converged.all()),'coupled_results')
    known=int(df.validity_known.astype(str).str.lower().eq('true').sum())
    ik=int(df.intrinsic_flag.notna().sum())
    gate('진성 캐리어 판정 가능 조건 (저전계 결합)',ik,f'{len(df)} conditions',ik==len(df),'coupled_results')
    fpath=RESULTS/'tables/field_coupled_results.csv'
    if fpath.exists():
        fc=read('field_coupled_results')
        conv=fc.converged.astype(str).str.lower().eq('true')
        gate('전계 결합 수렴 (전계만, 전계+온도)',int(conv.sum()),f'{len(fc)} conditions',bool(conv.all()),'field_coupled_results')
        v=max(fc.E_self_consistency.max(),fc.ET_self_consistency.max())
        gate('전계 자기일관성 잔차',v,'< 1e-5',v<1e-5,'field_coupled_results')
        ft=read('field_tolerance_check')
        gate('전계 결합 허용오차 1e-6 대 1e-8 (유효숫자 3자리 또는 차 < 1e-6)',int(ft.same_three_significant_digits.sum()),f'{len(ft)} quantities',bool(ft.same_three_significant_digits.all()),'field_tolerance_check')
        el=fc.eligible.astype(str).str.lower().eq('true')
        gate('전계 결합 적격 조건 (수렴, 진성 플래그 False)',int(el.sum()),f'{len(fc)} conditions',None,'field_coupled_results')
    parts.append(table(pd.DataFrame(gates)))
    parts.append(section('1. 줄열-전력 일관성과 열수지 (대표 구조)','energy_balance',
        en[en.id.isin(['uniform','b_w8_l20_r0.05','b_w4_l10_r0.05'])][['id','scheme','I_times_V','P_phys','power_consistency_rel','Q_sink','omitted_dirichlet_heat','sink_plus_bottom_vs_IV_rel']]))
    qi=read('q_distribution_impact')
    parts.append(section('2. 줄열 분배 수정(v1 → v2)에 따른 병목 폭별 평균 변화','q_distribution_impact',
        qi[qi.metric!='power_consistency_rel'][['w','metric','mean_v1_heat','mean_v2_heat','relative_change']]))
    parts.append(section('3. MMS 관측 수렴 차수 (가장 세밀한 격자 쌍)','mms_convergence',m[['problem','scheme','nx','ny','p_L2','p_Linf']]))
    pw=read('paired_width_analysis')
    parts.append(section('4. 폭 대응 비교: 9개 (길이, 비율) 조합 중 4 > 8 > 12 μm 단조 개수','paired_width_analysis',
        pw[['grid','metric','n_pairs','n_monotone','r_4_8_min','r_4_8_median','r_8_12_min','r_8_12_median','non_monotone_cases']]))
    cs=read('contact_sensitivity')
    parts.append(section('4b. contact ratio별 단조 개수','contact_sensitivity',
        cs.pivot(index='metric',columns='contact_ratio',values='n_monotone').reset_index()))
    pct=read('percentile_sensitivity')
    parts.append(section('4c. 백분위 선택별 단조 개수','percentile_sensitivity',pct[['metric','n_pairs','n_monotone','r_4_8_median','non_monotone_cases']]))
    b=read('bottleneck_all_cases')
    parts.append(section('4d. 통로 넓이와 p99 문턱','bottleneck_all_cases',
        b[['id','w','l','ratio','channel_area_fraction','p99_inside_channel']].sort_values('channel_area_fraction').head(9)))
    sc=read('structure_comparison')
    parts.append(section('5a. RQ3 비교 A: 기준 병목 대 매칭 random 분포','structure_comparison',
        sc[sc.comparison=='A'][['phase','metric','reference_value','random_p2_5','random_p50','random_p97_5','reference_percentile_rank','reference_above_p97_5','shared_noise']]))
    parts.append(section('5b. RQ3 비교 B: 짝지은 차이 mixed − random','structure_comparison',
        sc[sc.comparison=='B'][['phase','metric','n_pairs','n_diff_positive','diff_median','diff_median_ci_low','diff_median_ci_high','ci_excludes_zero_above','shared_noise']]))
    ks=read('Ks_by_structure')
    parts.append(section('6a. 저전계(전계 효과 미포함) 열 되먹임 K, 참조용 (수렴, 진성 플래그 False)','Ks_by_structure',
        ks[['group','metric','n_total','n_fit','K_mean','ci_low','ci_high','sign','status']]))
    parts.append(section('6b. 저전계 RQ4 판정 (참조용)','hypothesis_gates',read('hypothesis_gates')))
    sw=read('threshold_sweep')  # supplementary (v2-A uses the field-coupled analysis instead)
    focus=sw[sw.group.isin(['uniform','bottleneck','bottleneck_w4','bottleneck_w8','bottleneck_w12','bottleneck_w4_excl_channel_area_lt_1pct','mixed','random_A','random_B'])
             & sw.metric.isin(['heat_frac_top1','C_q_p999','C_J_p999','C_J_p99'])]
    parts.append('\n## 6c. 가상 전계 문턱 스윕 (판정에 쓰지 않음, 진성 플래그 무시)\n\n모든 행 hypothetical_threshold = True. E_limit = none은 전계 필터 없이 수렴한 모든 점.\n\nSource: `tables/threshold_sweep.csv`\n\n'
        +table(focus[['E_limit_kV_cm','group','metric','n_fit','K_mean','ci_low','ci_high','sign','linearity_median','frac_linearity_pass']]))
    ranges=[]
    for dt,g in df.groupby('deltaT_ref'):
        ranges.append(dict(deltaT_ref=dt,beta=g.beta.iloc[0],E_hot_min=g.E_hot_for_flag_kV_cm.min(),E_hot_median=g.E_hot_for_flag_kV_cm.median(),
            E_hot_max=g.E_hot_for_flag_kV_cm.max(),E_global_max=g.E_global_for_report_kV_cm.max(),
            Tmax_coupled_min=g.coupled_Tmax.min(),Tmax_coupled_max=g.coupled_Tmax.max(),iterations_max=g.iterations.max()))
    parts.append(section('7. ΔT_ref별 전계와 온도 범위','coupled_results',pd.DataFrame(ranges)))
    byfam=[]
    for (fam,dt),g in df.groupby(['family','deltaT_ref']):
        byfam.append(dict(family=fam,deltaT_ref=dt,n=len(g),E_hot_median=g.E_hot_for_flag_kV_cm.median(),E_hot_max=g.E_hot_for_flag_kV_cm.max()))
    parts.append(section('7b. 구조군별 E_hot','coupled_results',pd.DataFrame(byfam)))
    parts.append(section('7c. 유효 온도 지수','alpha_eff',read('alpha_eff')))
    if fpath.exists():
        ks=read('Ks_thermal_given_field')
        foc=ks[ks.group.isin(['uniform','bottleneck','bottleneck_w4','bottleneck_w8','bottleneck_w12','bottleneck_w4_excl_channel_area_lt_1pct','mixed','random_A','random_B'])
               & ks.metric.isin(['heat_frac_top1','C_q_p999','C_J_p999','C_J_p99','I_phys'])]
        parts.append(section('7d. 전계 효과를 포함한 상태에서의 열 되먹임 K (RQ4 주 판정)','Ks_thermal_given_field',
            foc[['variant','group','metric','n_fit','K_mean','ci_low','ci_high','sign','linearity_median','frac_linearity_pass']]))
        parts.append(section('7e. 전계 포함 RQ4 판정 (병목 대 random)','hypothesis_gates_thermal_given_field',read('hypothesis_gates_thermal_given_field')))
        cmp=read('K_lowfield_vs_given_field')
        parts.append(section('7f. 저전계 K 대 전계 포함 K','K_lowfield_vs_given_field',
            cmp[cmp.group.isin(['bottleneck','mixed','random_A','random_B','uniform'])&cmp.metric.isin(['heat_frac_top1','C_q_p999','C_J_p999'])]))
        fe=read('field_effect_summary')
        parts.append(section('7g. 전계 효과 자체의 크기 (같은 인가 전압, 저전계 대비)','field_effect_summary',
            fe[['variant','family','deltaT_ref','beta','hot_sigma_ratio_mean','dE_heat_frac_top1_mean','dE_C_q_p999_mean','dE_I_phys_mean','dth_heat_frac_top1_mean','dth_I_phys_mean']]))
        parts.append(section('7h. 고전계 이동도 상수','field_coupled_results',pd.DataFrame([dict(constant=k,value=str(v['value']),source=v['source']) for k,v in MC.items() if k.startswith('hf_')])))
    parts.append('\n## 8. SOURCE TODO\n\n'+table(pd.DataFrame([dict(constant=k,value=str(v['value']),source=v['source']) for k,v in MC.items() if not v['source']])))
    parts.append('''
## 9. v1 대비 바뀐 정의

- halfcell 모드의 줄열: 면 발열을 그 면이 대표하는 넓이(경계 면은 1/2)로 계산해 양쪽 제어체적에 반씩 나누고, 제어체적 넓이로 나눈 밀도로 정의했다. 이 q를 지표와 온도 풀이에 모두 쓴다. 1차 방식(stage1 모드)은 그대로다.
- 물리 전류 I_phys와 물리 전력 P_phys: halfcell 모드에서는 제어체적 가중값(I_total_halfcell, P_weighted)이다. G_eff = I_phys / V, ΔT_max/P = ΔT_max / P_phys. v1의 I_total, P_heat_raw는 그대로 저장한다.
- 재분석의 주 자료는 halfcell 모드다. 1차 방식 결과는 stage1_all_structures_stage1scheme.csv에 원본 코드 재현 확인용으로 남긴다.
- RQ1·RQ2: 폭별 평균 ± SD와 효과 크기 d를 판정에서 빼고, 같은 (길이, 비율) 조합 안의 대응 비교(단조 개수, 폭 비)로 바꿨다. 폭별 평균 ± SD는 bottleneck_by_width_aux.csv에 보조로 둔다.
- RQ3: random 평균의 신뢰구간 대신, 비교 A는 random 분포의 백분위와 순위, 비교 B는 짝지은 차이의 중앙값과 bootstrap 구간으로 바꿨다. 매칭 전·후 모두 halfcell 모드다.
- RQ4: uniform 값을 빼지 않은 원래 Δ_fb로 K를 적합한다. excess_delta_fb_* 열은 보조로만 남긴다. 지표에 C_q_p999, C_J_p999를 추가했고 총 전류·전력은 I_phys, P_phys다.
- 유효성: 전계 플래그는 발열 상위 1% node의 최대 |E|(E_hot_max)로 판정한다. 전역 최대 |E|는 보고용이다. 진성 플래그는 node별 n_i(T)/N의 최댓값이다.
- 추가 지표: channel_area_fraction, p99_inside_channel, E_hot_max_kV_cm, E_hot_median_kV_cm, E_global_max_kV_cm.
- 가상 전계 문턱 스윕(threshold_sweep.csv)을 추가했다. 판정에 쓰지 않는다.
- v1 결과(results_stage2/)는 바꾸지 않았다.
- v2-A: 고정 전계 한계를 쓰지 않는다. 전계 효과와 열 효과가 모두 인가 전압의 제곱 정도로 커져 문턱으로 분리할 수 없기 때문이다. 대신 고전계 이동도 mu = mu_LF / (1 + (mu_LF E / vsat)^b)^(1/b)를 결합 해석에 넣고(fieldcoupled.py), 같은 인가 전압에서 저전계, 전계만, 전계+온도 세 상태를 풀었다. 열 되먹임 d_th = (X[전계+온도] - X[전계만]) / X[전계만]이 RQ4의 주 판정 대상이다. b는 Caughey-Thomas(2)와 Jacoboni(약 1.11) 두 경우를 모두 계산했다.
- v2-A: 진성 캐리어 상수(Ioffe Si DB 식)와 고전계 상수(Jacoboni 외 1977, Caughey-Thomas 1967)를 채웠다. 출처 문자열에 연구자 원문 확인이 필요하다고 적었다.
- v2-A: 저전계 결합(coupled_results)의 적격 조건은 수렴과 진성 플래그 False다. 이 표는 전계 효과가 없는 경우의 참조로만 쓴다. 가상 전계 문턱 스윕은 보조로 남긴다.
''')
    (RESULTS/'GATE_REPORT.md').write_text('\n'.join(parts),encoding='utf-8')
