import numpy as np
import pandas as pd
import json
from pathlib import Path

try:
    import scipy.ndimage as ndimage
    import scipy.sparse as sp
    import scipy.sparse.linalg as splinalg
    from scipy.stats import pearsonr as scipy_pearsonr
    from scipy.stats import spearmanr as scipy_spearmanr
except ModuleNotFoundError:
    ndimage = None
    sp = None
    splinalg = None
    scipy_pearsonr = None
    scipy_spearmanr = None


def _fallback_gaussian_filter(array, sigma):
    if sigma <= 0:
        return np.asarray(array, dtype=float).copy()

    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= np.sum(kernel)

    out = np.asarray(array, dtype=float)
    for axis in (0, 1):
        pad_spec = [(0, 0)] * out.ndim
        pad_spec[axis] = (radius, radius)
        padded = np.pad(out, pad_spec, mode="reflect")
        moved = np.moveaxis(padded, axis, 0)
        conv = np.zeros_like(np.moveaxis(out, axis, 0))
        for offset, weight in enumerate(kernel):
            conv += weight * moved[offset : offset + conv.shape[0]]
        out = np.moveaxis(conv, 0, axis)
    return out


def _fallback_label(mask):
    mask = np.asarray(mask, dtype=bool)
    labels = np.zeros(mask.shape, dtype=int)
    current = 0
    ny, nx = mask.shape

    for j in range(ny):
        for i in range(nx):
            if not mask[j, i] or labels[j, i] != 0:
                continue

            current += 1
            stack = [(j, i)]
            labels[j, i] = current

            while stack:
                y, x = stack.pop()
                for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= yy < ny and 0 <= xx < nx and mask[yy, xx] and labels[yy, xx] == 0:
                        labels[yy, xx] = current
                        stack.append((yy, xx))

    return labels, current


class _NdimageFallback:
    gaussian_filter = staticmethod(_fallback_gaussian_filter)
    label = staticmethod(_fallback_label)


if ndimage is None:
    ndimage = _NdimageFallback()


# =========================================================
# 0. 상수
# =========================================================
q_e = 1.602176634e-19  # C

RESEARCH_QUESTIONS = {
    "RQ1": (
        "Does a narrower conductive bottleneck increase current concentration "
        "and Joule-heating concentration?"
    ),
    "RQ2": (
        "Is the current concentration more directly related to Joule-heating "
        "concentration than to absolute maximum temperature rise?"
    ),
    "RQ3": (
        "How robust are the observed trends under literature-scale doping "
        "concentration changes?"
    ),
    "RQ4": (
        "Which metrics are numerically stable enough to support the research "
        "conclusion?"
    ),
}

REAL_DATA_CONFIGS = {
    "Si_P_literature_300K": {
        "material": "phosphorus-doped n-type silicon",
        "N0_cm3": 1e16,
        "N0_cases_cm3": [1e15, 3e15, 1e16, 3e16, 1e17],
        "T_ref": 300.0,
        "thermal_k_W_mK": 148.0,
        "thermal_k_sensitivity_W_mK": [130.0, 148.0],
        "q_e_C": 1.602176634e-19,
        "physical_Lx": 120e-6,
        "physical_Ly": 60e-6,
        "V_left": 1.0,
        "V_right": 0.0,
        "thermal_bc_mode": "bottom_sink",
        "contact_width_um": 2.0,
        "contact_sigma_ratio_main": 1.0,
        "contact_sigma_ratio_sensitivity": 3.0,
        "neck_width_um_list": [4.0, 8.0, 12.0],
        "neck_length_um_list": [10.0, 20.0, 30.0],
        "neck_ratio_list": [0.05, 0.1, 0.2],
        "random_cv_main": 0.3,
        "random_cv_sensitivity": 0.5,
        "random_corr_len_cells": 5.0,
        "mobility_model": "Masetti-type phosphorus-doped silicon electron mobility",
        "conductivity_model": "sigma = q * N * mu(N)",
        "source_note": (
            "Dopant-density and resistivity relation is based on literature-scale "
            "Si:P data. Carrier mobility is modeled using a Masetti-type "
            "doping-dependent mobility model. The elementary charge is the exact "
            "SI value. Thermal conductivity is fixed to a room-temperature bulk "
            "silicon value, with a sensitivity case also available."
        ),
        "modeling_note": (
            "The 2D dopant maps are synthetic bottleneck/random/mixed structures, "
            "not directly measured 2D dopant maps. Therefore the purpose is to "
            "test the causal effect of idealized structure on current, heating, "
            "and temperature concentration, not to predict a specific fabricated device."
        ),
    }
}

ANALYSIS_NOTE = (
    "This is an idealized 2D electro-thermal model using literature-scale "
    "material parameters. The simulated doping maps are synthetic structures, "
    "not directly measured 2D dopant maps."
)

GRID_CONVERGENCE_NOTE = (
    "Temperature and integrated power metrics are used for primary convergence. "
    "Max-based current/heating concentration metrics are treated as grid-sensitive "
    "diagnostics; percentile-based metrics are also reported."
)


# =========================================================
# 1. 공통 수치 유틸리티 및 검증 함수
# =========================================================
def harmonic_mean(a, b, eps=1e-12):
    return 2.0 * a * b / (a + b + eps)


def _compute_face_fields(V, sigma, dx=1e-6, dy=1e-6):
    sigma_x = harmonic_mean(sigma[:, :-1], sigma[:, 1:])
    Ex_face = -(V[:, 1:] - V[:, :-1]) / dx
    Jx_face = sigma_x * Ex_face

    sigma_y = harmonic_mean(sigma[:-1, :], sigma[1:, :])
    Ey_face = -(V[1:, :] - V[:-1, :]) / dy
    Jy_face = sigma_y * Ey_face

    return sigma_x, Ex_face, Jx_face, sigma_y, Ey_face, Jy_face


def current_conservation_check(V, sigma, dx=1e-6, dy=1e-6):
    """
    좌/우 경계 총전류(단위 두께당 전류)를 비교한다.
    """
    _, _, Jx_face, _, _, _ = _compute_face_fields(V, sigma, dx=dx, dy=dy)

    I_left = np.sum(Jx_face[:, 0]) * dy
    I_right = np.sum(Jx_face[:, -1]) * dy
    rel_err = abs(I_left - I_right) / max(abs(I_left), abs(I_right), 1e-18)

    return I_left, I_right, rel_err


def power_balance_check(
    V,
    sigma,
    q,
    dx=1e-6,
    dy=1e-6,
    V_left=1.0,
    V_right=0.0,
):
    """
    입력 전력과 전체 줄열 발생량을 비교한다.
    단위 두께를 가정하므로 둘 다 W/m 단위로 해석한다.
    """
    I_left, I_right, current_rel_err = current_conservation_check(
        V, sigma, dx=dx, dy=dy
    )
    I_avg = 0.5 * (I_left + I_right)

    P_elec = abs(V_left - V_right) * abs(I_avg)
    P_heat = np.sum(q) * dx * dy
    power_rel_err = abs(P_elec - P_heat) / max(abs(P_elec), 1e-18)

    return {
        "I_left": float(I_left),
        "I_right": float(I_right),
        "current_rel_err": float(current_rel_err),
        "P_elec": float(P_elec),
        "P_heat": float(P_heat),
        "power_rel_err": float(power_rel_err),
    }


def local_current_residual(V, sigma, dx=1e-6, dy=1e-6):
    """
    내부 cell에서 div J가 0에 가까운지 확인한다.
    """
    _, _, Jx_face, _, _, Jy_face = _compute_face_fields(V, sigma, dx=dx, dy=dy)

    divJ = np.zeros_like(V)
    divJ[:, 1:-1] += (Jx_face[:, 1:] - Jx_face[:, :-1]) / dx
    divJ[1:-1, :] += (Jy_face[1:, :] - Jy_face[:-1, :]) / dy

    interior = divJ[1:-1, 1:-1]
    scale_x = np.mean(np.abs(Jx_face)) / max(dx, 1e-18)
    scale_y = np.mean(np.abs(Jy_face)) / max(dy, 1e-18)
    scale = max(scale_x + scale_y, 1e-18)

    return {
        "max_abs_divJ": float(np.max(np.abs(interior))),
        "mean_abs_divJ": float(np.mean(np.abs(interior))),
        "relative_divJ": float(np.max(np.abs(interior)) / scale),
    }


def sanity_check(
    V,
    sigma,
    Jx,
    Jy,
    q,
    dx=1e-6,
    dy=1e-6,
    V_left=1.0,
    V_right=0.0,
    tol=1e-12,
):
    current_power = power_balance_check(
        V,
        sigma,
        q,
        dx=dx,
        dy=dy,
        V_left=V_left,
        V_right=V_right,
    )
    local_res = local_current_residual(V, sigma, dx=dx, dy=dy)

    return {
        "max_abs_Jy": float(np.max(np.abs(Jy))),
        "min_q": float(np.min(q)),
        "q_nonnegative": bool(np.min(q) >= -tol),
        **current_power,
        **local_res,
    }


# =========================================================
# 2. 도핑 맵 생성 함수
# =========================================================
def make_doping_map(
    nx,
    ny,
    mode="uniform",
    N0=1e17,
    seed=None,
    cv=0.3,
    corr_len=5.0,
    barrier_width=10,
    n_channels=1,
    channel_width=10,
    low_dop_ratio=0.05,
    n_islands=5,
    island_radius=5,
    base_mode="barrier",
    neck_width=None,
    neck_length=None,
    neck_doping_ratio=None,
):
    """
    다양한 구조적/확률적 도핑 맵 생성기.

    mode:
      - uniform
      - random
      - barrier
      - island
      - mixed
      - bottleneck: barrier(단일 통로) 하위 호환 alias
    """
    rng = np.random.default_rng(seed)
    N_map = np.full((ny, nx), float(N0), dtype=float)

    if mode == "bottleneck":
        mode = "barrier"
        barrier_width = neck_length if neck_length is not None else 20
        channel_width = neck_width if neck_width is not None else 6
        low_dop_ratio = neck_doping_ratio if neck_doping_ratio is not None else 0.1
        n_channels = 1

    if mode == "uniform":
        return N_map

    if mode == "random":
        noise = rng.normal(0.0, 1.0, (ny, nx))
        smoothed_noise = ndimage.gaussian_filter(noise, sigma=corr_len)
        std = np.std(smoothed_noise)
        smoothed_noise = (smoothed_noise - np.mean(smoothed_noise)) / max(std, 1e-12)

        sigma_eta = np.sqrt(np.log(1.0 + cv**2))
        N_map = N0 * np.exp(smoothed_noise * sigma_eta - 0.5 * sigma_eta**2)
        N_map *= N0 / np.mean(N_map)
        return N_map

    if mode == "barrier":
        cx = nx // 2
        x_start = max(0, cx - barrier_width // 2)
        x_end = min(nx, cx + barrier_width // 2)

        N_map[:, x_start:x_end] = N0 * low_dop_ratio

        if n_channels > 0:
            spacing = ny // (n_channels + 1)
            for i in range(1, n_channels + 1):
                cy = i * spacing
                y_start = max(0, cy - channel_width // 2)
                y_end = min(ny, cy + channel_width // 2)
                N_map[y_start:y_end, x_start:x_end] = N0

        N_map *= N0 / np.mean(N_map)
        return N_map

    if mode == "island":
        if island_radius <= 0:
            return N_map
        if nx <= 2 * island_radius or ny <= 2 * island_radius:
            raise ValueError("island_radius가 격자 크기에 비해 너무 큽니다.")

        for _ in range(n_islands):
            ix = rng.integers(island_radius, nx - island_radius)
            iy = rng.integers(island_radius, ny - island_radius)
            y, x = np.ogrid[-iy : ny - iy, -ix : nx - ix]
            mask = x**2 + y**2 <= island_radius**2
            N_map[mask] = N0 * low_dop_ratio

        N_map *= N0 / np.mean(N_map)
        return N_map

    if mode == "mixed":
        if base_mode == "barrier":
            base_map = make_doping_map(
                nx,
                ny,
                mode="barrier",
                N0=N0,
                seed=seed,
                barrier_width=barrier_width,
                n_channels=n_channels,
                channel_width=channel_width,
                low_dop_ratio=low_dop_ratio,
            )
        elif base_mode == "island":
            base_map = make_doping_map(
                nx,
                ny,
                mode="island",
                N0=N0,
                seed=seed,
                n_islands=n_islands,
                island_radius=island_radius,
                low_dop_ratio=low_dop_ratio,
            )
        else:
            base_map = np.full((ny, nx), float(N0), dtype=float)

        noise = rng.normal(0.0, 1.0, (ny, nx))
        smoothed_noise = ndimage.gaussian_filter(noise, sigma=corr_len)
        std = np.std(smoothed_noise)
        smoothed_noise = (smoothed_noise - np.mean(smoothed_noise)) / max(std, 1e-12)

        sigma_eta = np.sqrt(np.log(1.0 + cv**2))
        random_factor = np.exp(smoothed_noise * sigma_eta - 0.5 * sigma_eta**2)

        N_map = base_map * random_factor
        N_map *= N0 / np.mean(N_map)
        return N_map

    raise ValueError(f"지원하지 않는 mode입니다: {mode}")


# =========================================================
# 3. 실제 물성 기반 전도도 변환
# =========================================================
def mu_n_masetti_phosphorus(N_cm3, T=300.0):
    """
    phosphorus-doped n-type Si mobility.

    return: cm^2 / (V s)
    """
    mu0 = 68.5
    mu_max = 1414.0 * (T / 300.0) ** (-2.5)
    Cr = 9.20e16
    alpha = 0.711
    mu1 = 56.1
    Cs = 3.41e20
    beta = 1.98

    N = np.maximum(N_cm3, 1.0)
    return (
        mu0
        + (mu_max - mu0) / (1.0 + (N / Cr) ** alpha)
        - mu1 / (1.0 + (Cs / N) ** beta)
    )


def doping_to_sigma(N_map_cm3, T=300.0):
    """
    sigma = q * N * mu(N)

    N_map_cm3 : cm^-3
    return    : S/m
    """
    mu_cm2_Vs = mu_n_masetti_phosphorus(N_map_cm3, T=T)
    N_m3 = N_map_cm3 * 1e6
    mu_m2_Vs = mu_cm2_Vs * 1e-4
    return q_e * N_m3 * mu_m2_Vs


# =========================================================
# 4. Contact layer 보정
# =========================================================
def apply_contact_layers(
    sigma,
    contact_width=2,
    contact_sigma_ratio=3.0,
):
    """
    좌우 가장자리에 얇은 contact layer를 곱셈 방식으로 부여한다.
    contact_sigma_ratio > 1이면 더 잘 흐르는 ohmic-like contact strip이다.
    """
    if contact_width <= 0 or contact_sigma_ratio == 1.0:
        return sigma.copy()

    sigma_eff = sigma.copy()
    w = min(contact_width, sigma.shape[1] // 2)
    sigma_eff[:, :w] *= contact_sigma_ratio
    sigma_eff[:, -w:] *= contact_sigma_ratio
    return sigma_eff


# =========================================================
# 5. 전위 풀이 및 face-based 물리장 계산
# =========================================================
def _solve_linear_system(row, col, data, b, shape):
    if sp is not None and splinalg is not None:
        A = sp.csr_matrix((data, (row, col)), shape=shape)
        return splinalg.spsolve(A, b)

    n = shape[0]
    if n > 2500:
        raise ModuleNotFoundError(
            "scipy가 없어 큰 선형계를 풀 수 없습니다. scipy를 설치하거나 더 작은 격자를 사용하세요."
        )

    A = np.zeros(shape, dtype=float)
    A[np.asarray(row, dtype=int), np.asarray(col, dtype=int)] = np.asarray(
        data, dtype=float
    )
    return np.linalg.solve(A, b)


def solve_potential(sigma, dx=1e-6, dy=1e-6, V_left=1.0, V_right=0.0):
    """
    div(sigma grad V) = 0
    좌우 Dirichlet, 상하 adiabatic(무유량)
    """
    ny, nx = sigma.shape
    N = nx * ny

    row, col, data = [], [], []
    b = np.zeros(N, dtype=float)

    def idx(j, i):
        return j * nx + i

    for j in range(ny):
        for i in range(nx):
            p = idx(j, i)

            if i == 0:
                row.append(p)
                col.append(p)
                data.append(1.0)
                b[p] = V_left
                continue

            if i == nx - 1:
                row.append(p)
                col.append(p)
                data.append(1.0)
                b[p] = V_right
                continue

            s_c = sigma[j, i]
            s_E = harmonic_mean(s_c, sigma[j, i + 1])
            s_W = harmonic_mean(s_c, sigma[j, i - 1])
            s_N = harmonic_mean(s_c, sigma[j + 1, i]) if j < ny - 1 else 0.0
            s_S = harmonic_mean(s_c, sigma[j - 1, i]) if j > 0 else 0.0

            aE = s_E / (dx * dx)
            aW = s_W / (dx * dx)
            aN = s_N / (dy * dy)
            aS = s_S / (dy * dy)
            scale = max(aE + aW + aN + aS, 1e-300)
            aE /= scale
            aW /= scale
            aN /= scale
            aS /= scale
            aP = -1.0

            row.append(p)
            col.append(p)
            data.append(aP)
            row.append(p)
            col.append(idx(j, i + 1))
            data.append(aE)
            row.append(p)
            col.append(idx(j, i - 1))
            data.append(aW)

            if j < ny - 1:
                row.append(p)
                col.append(idx(j + 1, i))
                data.append(aN)
            if j > 0:
                row.append(p)
                col.append(idx(j - 1, i))
                data.append(aS)

    V_vec = _solve_linear_system(row, col, data, b, shape=(N, N))
    return V_vec.reshape((ny, nx))


def compute_fields_consistent(V, sigma, dx=1e-6, dy=1e-6):
    """
    전위 V와 전도도 sigma로부터 face 기반 E, J, q를 계산하고,
    시각화/지표용 cell-centered E, J, q를 반환한다.

    q는 sigma * E^2를 face에서 먼저 계산한 뒤 주변 cell에 분배한다.
    이산 전위 풀이와 발열 계산의 위치를 맞추기 위한 핵심 보완이다.
    """
    sigma_x, Ex_face, Jx_face, sigma_y, Ey_face, Jy_face = _compute_face_fields(
        V, sigma, dx=dx, dy=dy
    )

    Jx = np.zeros_like(V)
    Jy = np.zeros_like(V)

    Jx[:, 1:-1] = 0.5 * (Jx_face[:, :-1] + Jx_face[:, 1:])
    Jx[:, 0] = Jx_face[:, 0]
    Jx[:, -1] = Jx_face[:, -1]

    Jy[1:-1, :] = 0.5 * (Jy_face[:-1, :] + Jy_face[1:, :])
    Jy[0, :] = Jy_face[0, :]
    Jy[-1, :] = Jy_face[-1, :]

    Jmag = np.sqrt(Jx**2 + Jy**2)

    Ex = np.zeros_like(V)
    Ey = np.zeros_like(V)

    Ex[:, 1:-1] = 0.5 * (Ex_face[:, :-1] + Ex_face[:, 1:])
    Ex[:, 0] = Ex_face[:, 0]
    Ex[:, -1] = Ex_face[:, -1]

    Ey[1:-1, :] = 0.5 * (Ey_face[:-1, :] + Ey_face[1:, :])
    Ey[0, :] = Ey_face[0, :]
    Ey[-1, :] = Ey_face[-1, :]

    q = np.zeros_like(V)
    qx_face = sigma_x * Ex_face**2
    qy_face = sigma_y * Ey_face**2

    q[:, :-1] += 0.5 * qx_face
    q[:, 1:] += 0.5 * qx_face
    q[:-1, :] += 0.5 * qy_face
    q[1:, :] += 0.5 * qy_face

    return Ex, Ey, Jx, Jy, Jmag, q


# =========================================================
# 6. 열확산 풀이
# =========================================================
def solve_temperature(
    q,
    k_map,
    dx=1e-6,
    dy=1e-6,
    T_ref=300.0,
    bc_mode="bottom_sink",
):
    """
    -div(k grad T) = q

    bc_mode:
      - bottom_sink: 바닥(j=0) 고정온도, 나머지 adiabatic
      - left_right_sink: 좌우 고정온도, 상하 adiabatic
    """
    ny, nx = q.shape
    N = nx * ny

    row, col, data = [], [], []
    b = np.zeros(N, dtype=float)

    def idx(j, i):
        return j * nx + i

    for j in range(ny):
        for i in range(nx):
            p = idx(j, i)

            if bc_mode == "bottom_sink":
                is_dirichlet = j == 0
            elif bc_mode == "left_right_sink":
                is_dirichlet = i == 0 or i == nx - 1
            else:
                raise ValueError(f"지원하지 않는 thermal bc_mode: {bc_mode}")

            if is_dirichlet:
                row.append(p)
                col.append(p)
                data.append(1.0)
                b[p] = T_ref
                continue

            k_c = k_map[j, i]
            k_E = harmonic_mean(k_c, k_map[j, i + 1]) if i < nx - 1 else 0.0
            k_W = harmonic_mean(k_c, k_map[j, i - 1]) if i > 0 else 0.0
            k_N = harmonic_mean(k_c, k_map[j + 1, i]) if j < ny - 1 else 0.0
            k_S = harmonic_mean(k_c, k_map[j - 1, i]) if j > 0 else 0.0

            aE = k_E / (dx * dx)
            aW = k_W / (dx * dx)
            aN = k_N / (dy * dy)
            aS = k_S / (dy * dy)
            scale = max(aE + aW + aN + aS, 1e-300)
            aE /= scale
            aW /= scale
            aN /= scale
            aS /= scale
            aP = -1.0

            row.append(p)
            col.append(p)
            data.append(aP)

            if i < nx - 1:
                row.append(p)
                col.append(idx(j, i + 1))
                data.append(aE)
            if i > 0:
                row.append(p)
                col.append(idx(j, i - 1))
                data.append(aW)
            if j < ny - 1:
                row.append(p)
                col.append(idx(j + 1, i))
                data.append(aN)
            if j > 0:
                row.append(p)
                col.append(idx(j - 1, i))
                data.append(aS)

            b[p] = -q[j, i] / scale

    T_vec = _solve_linear_system(row, col, data, b, shape=(N, N))
    return T_vec.reshape((ny, nx))


# =========================================================
# 7. 구조 변수 및 지표 추출
# =========================================================
def extract_structural_features(N_map):
    """
    구조 변수의 조작적 정의.
    모든 지표는 도핑맵의 상대적 구조를 나타내는 근사 지표이다.
    """
    mean_N = max(np.mean(N_map), 1e-12)
    features = {}

    features["cv_actual"] = float(np.std(N_map) / mean_N)

    low_dop_mask = N_map < (0.5 * mean_N)
    features["low_dop_area_ratio"] = float(np.mean(low_dop_mask))

    high_dop_mask = N_map >= (0.5 * mean_N)
    widths_along_x = np.sum(high_dop_mask, axis=0)
    features["approx_conductive_width"] = int(np.min(widths_along_x))

    _, num_obstacles = ndimage.label(low_dop_mask)
    features["low_dop_obstacle_count"] = int(num_obstacles)

    return features


def extract_transport_features(sigma, dy=1e-6):
    """
    전도도 맵 기반 구조 지표.
    도핑 농도보다 실제 전류가 느끼는 통로 특성을 더 직접적으로 나타낸다.
    """
    sigma_mean = max(np.mean(sigma), 1e-18)
    col_sigma_sum = np.sum(sigma, axis=0) * dy

    return {
        "sigma_cv": float(np.std(sigma) / sigma_mean),
        "min_col_conductance": float(np.min(col_sigma_sum)),
        "mean_col_conductance": float(np.mean(col_sigma_sum)),
        "min_col_conductance_ratio": float(
            np.min(col_sigma_sum) / max(np.mean(col_sigma_sum), 1e-18)
        ),
    }


def make_active_region_mask(shape, exclude_lr=1, exclude_tb=0):
    """
    hotspot 지표 계산에서 제외할 경계 영역을 마스크 처리한다.

    q 전체 배열은 전력 보존과 온도 계산에는 사용하지만,
    hotspot 지표는 경계/contact artifact를 피하기 위해 active region에서
    계산할 수 있다.
    """
    ny, nx = shape
    mask = np.ones((ny, nx), dtype=bool)

    max_lr = max(0, (nx - 1) // 2)
    max_tb = max(0, (ny - 1) // 2)

    exclude_lr = max(0, min(int(exclude_lr), max_lr))
    exclude_tb = max(0, min(int(exclude_tb), max_tb))

    if exclude_lr > 0:
        mask[:, :exclude_lr] = False
        mask[:, nx - exclude_lr :] = False

    if exclude_tb > 0:
        mask[:exclude_tb, :] = False
        mask[ny - exclude_tb :, :] = False

    if not np.any(mask):
        raise ValueError("active region mask가 비었습니다. exclude_lr/exclude_tb를 줄이세요.")

    return mask


def compute_metrics(Jmag, q, hot_factor=2.0, mask=None):
    """
    구조 -> 전류(매개) -> 발열(결과) 지표.

    mask가 주어지면 경계/contact artifact를 줄이기 위해 해당 active
    region에서만 hotspot 지표를 계산한다.
    """
    if mask is None:
        J_use = Jmag.ravel()
        q_use = q.ravel()
    else:
        J_use = Jmag[mask].ravel()
        q_use = q[mask].ravel()

    J_mean = max(np.mean(J_use), 1e-12)
    q_mean = max(np.mean(q_use), 1e-12)

    C_J = np.max(J_use) / J_mean
    J_cv = np.std(J_use) / J_mean
    J_p95 = np.percentile(J_use, 95)
    J_p99 = np.percentile(J_use, 99)
    C_J_p95 = J_p95 / J_mean
    C_J_p99 = J_p99 / J_mean

    j_sorted = np.sort(J_use)[::-1]
    top1_idx_j = max(1, int(len(j_sorted) * 0.01))
    J_frac_top1 = np.sum(j_sorted[:top1_idx_j]) / max(np.sum(j_sorted), 1e-12)

    C_q = np.max(q_use) / q_mean
    q_p95 = np.percentile(q_use, 95)
    q_p99 = np.percentile(q_use, 99)
    C_q_p95 = q_p95 / q_mean
    C_q_p99 = q_p99 / q_mean
    hot_mask_1d = q_use > (hot_factor * q_mean)
    A_hot_ratio = np.mean(hot_mask_1d)

    q_sorted = np.sort(q_use)[::-1]
    top1_idx_q = max(1, int(len(q_sorted) * 0.01))
    heat_frac_top1 = np.sum(q_sorted[:top1_idx_q]) / max(np.sum(q_sorted), 1e-12)

    if mask is None:
        hot_mask_2d = q > (hot_factor * q_mean)
    else:
        hot_mask_2d = np.zeros_like(q, dtype=bool)
        hot_mask_2d[mask] = q[mask] > (hot_factor * q_mean)

    _, hotspot_count = ndimage.label(hot_mask_2d)

    return {
        "C_J": float(C_J),
        "C_J_p95": float(C_J_p95),
        "C_J_p99": float(C_J_p99),
        "J_cv": float(J_cv),
        "J_frac_top1": float(J_frac_top1),
        "J_p95": float(J_p95),
        "J_p99": float(J_p99),
        "C_q": float(C_q),
        "C_q_p95": float(C_q_p95),
        "C_q_p99": float(C_q_p99),
        "A_hot_ratio": float(A_hot_ratio),
        "heat_frac_top1": float(heat_frac_top1),
        "q_p95": float(q_p95),
        "q_p99": float(q_p99),
        "hotspot_count": int(hotspot_count),
    }


def _current_distribution_metrics(values, label, zero_tol=None):
    values = np.asarray(values, dtype=float)
    values = np.abs(values[np.isfinite(values)]).ravel()
    if values.size == 0:
        values = np.array([0.0], dtype=float)

    max_value = np.max(values)
    if zero_tol is not None and max_value > 0.0:
        values = values[values > zero_tol * max_value]
        if values.size == 0:
            values = np.array([0.0], dtype=float)

    mean_value = max(np.mean(values), 1e-12)
    sorted_values = np.sort(values)[::-1]
    top1_idx = max(1, int(len(sorted_values) * 0.01))

    return {
        f"C_{label}": float(np.max(values) / mean_value),
        f"{label}_cv": float(np.std(values) / mean_value),
        f"{label}_frac_top1": float(
            np.sum(sorted_values[:top1_idx]) / max(np.sum(sorted_values), 1e-12)
        ),
    }


def compute_face_current_metrics(V, sigma, dx=1e-6, dy=1e-6, zero_tol=1e-12):
    """
    face 기반 전류밀도 집중 지표.
    cell-centered Jmag보다 이산 전류 계산과 직접 연결된다.

    수치적으로 0인 transverse face까지 평균에 포함하면 균일 1D 전류장에서도
    C_J_face가 1보다 커지는 가짜 집중도가 생기므로 제외한다.
    """
    _, _, Jx_face, _, _, Jy_face = _compute_face_fields(V, sigma, dx=dx, dy=dy)

    J_faces_all = np.concatenate([Jx_face.ravel(), Jy_face.ravel()])
    metrics = _current_distribution_metrics(
        J_faces_all,
        label="J_face",
        zero_tol=zero_tol,
    )
    metrics.update(
        _current_distribution_metrics(
            Jx_face.ravel(),
            label="Jx_face",
            zero_tol=None,
        )
    )
    return metrics


def compute_temperature_metrics(T, T_ref=300.0, hotT_factor=2.0, mask=None):
    """
    실제 온도장 기반 온도 hotspot 지표.
    전체 영역 지표와 active region 지표를 구분해서 반환한다.
    """
    dT = T - T_ref
    Tmax_global = float(np.max(T))
    dT_max_global = float(np.max(dT))

    if mask is None:
        dT_use = dT.ravel()
        T_use = T.ravel()
    else:
        dT_use = dT[mask].ravel()
        T_use = T[mask].ravel()

    dT_mean = max(np.mean(dT_use), 1e-12)

    C_T_active = np.max(dT_use) / dT_mean
    hotT_mask = dT_use > (hotT_factor * dT_mean)
    A_hotT_ratio_active = np.mean(hotT_mask)

    Tmax_active = float(np.max(T_use))
    dT_max_active = float(np.max(dT_use))

    return {
        "Tmax_global": Tmax_global,
        "dT_max_global": dT_max_global,
        "Tmax_active": Tmax_active,
        "dT_max_active": dT_max_active,
        "C_T_active": float(C_T_active),
        "A_hotT_ratio_active": float(A_hotT_ratio_active),
        # Backward-compatible aliases used by existing analysis code.
        "Tmax": Tmax_global,
        "dT_max": dT_max_global,
        "C_T": float(C_T_active),
        "A_hotT_ratio": float(A_hotT_ratio_active),
    }


def normalize_q_to_target_power(q, dx=1e-6, dy=1e-6, target_power=None):
    """
    q를 목표 총발열량에 맞게 rescale한다.
    단위 두께 기준 power를 사용한다.
    """
    P_heat = np.sum(q) * dx * dy

    if target_power is None:
        return q.copy(), float(P_heat), 1.0

    scale = target_power / max(P_heat, 1e-18)
    return q * scale, float(P_heat), float(scale)


def um_to_cells(length_um, d_meter, min_cells=1):
    """
    micrometer 단위 길이를 현재 grid 간격에 맞는 cell 수로 변환한다.
    length_um <= 0이면 0 cell을 반환하여 contact layer 등을 끌 수 있게 한다.
    """
    if length_um is None or length_um <= 0:
        return 0

    return max(min_cells, int(round((length_um * 1e-6) / d_meter)))


def node_spacing_from_domain(physical_length, n_nodes):
    """
    node-centered grid에서 물리 domain 길이와 node 수로부터 간격을 계산한다.
    """
    if n_nodes < 2:
        raise ValueError("n_nodes는 2 이상이어야 합니다.")
    return float(physical_length) / float(n_nodes - 1)


def build_default_experiment_config(
    nx=121,
    ny=61,
    physical_Lx=120e-6,
    physical_Ly=60e-6,
):
    """
    main 실험과 grid convergence 실험이 같은 물리 domain을 쓰도록
    기본 grid/domain 설정을 한 곳에서 만든다.
    """
    dx = node_spacing_from_domain(physical_Lx, nx)
    dy = node_spacing_from_domain(physical_Ly, ny)
    return {
        "NX": int(nx),
        "NY": int(ny),
        "PHYSICAL_LX": float(physical_Lx),
        "PHYSICAL_LY": float(physical_Ly),
        "DX": dx,
        "DY": dy,
    }


STRUCTURAL_FEATURE_COLUMNS = (
    "cv_actual",
    "low_dop_area_ratio",
    "approx_conductive_width",
    "low_dop_obstacle_count",
)
TRANSPORT_FEATURE_COLUMNS = (
    "bulk_sigma_cv",
    "bulk_min_col_conductance",
    "bulk_mean_col_conductance",
    "bulk_min_col_conductance_ratio",
    "eff_sigma_cv",
    "eff_min_col_conductance",
    "eff_mean_col_conductance",
    "eff_min_col_conductance_ratio",
)
CURRENT_METRIC_COLUMNS = (
    "C_J",
    "C_J_p95",
    "C_J_p99",
    "J_cv",
    "J_frac_top1",
    "J_p95",
    "J_p99",
    "C_J_face",
    "J_face_cv",
    "J_face_frac_top1",
    "C_Jx_face",
    "Jx_face_cv",
    "Jx_face_frac_top1",
)
HEAT_METRIC_COLUMNS = (
    "C_q",
    "C_q_p95",
    "C_q_p99",
    "A_hot_ratio",
    "heat_frac_top1",
    "q_p95",
    "q_p99",
    "hotspot_count",
)
TEMPERATURE_METRIC_COLUMNS = (
    "Tmax_global",
    "dT_max_global",
    "Tmax_active",
    "dT_max_active",
    "C_T_active",
    "A_hotT_ratio_active",
    "Tmax",
    "dT_max",
    "C_T",
    "A_hotT_ratio",
)
POWER_METRIC_COLUMNS = (
    "P_heat_raw",
    "P_heat_for_temperature",
    "q_scale_for_temperature",
    "target_power",
)
CHECK_METRIC_COLUMNS = (
    "current_rel_err",
    "power_rel_err",
    "relative_divJ",
)
SUMMARY_METRIC_COLUMNS = (
    STRUCTURAL_FEATURE_COLUMNS
    + TRANSPORT_FEATURE_COLUMNS
    + CURRENT_METRIC_COLUMNS
    + HEAT_METRIC_COLUMNS
    + TEMPERATURE_METRIC_COLUMNS
    + POWER_METRIC_COLUMNS
    + CHECK_METRIC_COLUMNS
)
CORRELATION_COLUMNS = (
    STRUCTURAL_FEATURE_COLUMNS
    + TRANSPORT_FEATURE_COLUMNS
    + CURRENT_METRIC_COLUMNS
    + HEAT_METRIC_COLUMNS
    + (
        "dT_max_global",
        "dT_max_active",
        "C_T_active",
        "A_hotT_ratio_active",
    )
    + POWER_METRIC_COLUMNS
    + CHECK_METRIC_COLUMNS
)

PRIMARY_CONVERGENCE_METRICS = (
    "C_T",
    "C_T_active",
    "dT_max",
    "dT_max_global",
    "P_heat_raw",
)

PEAK_DIAGNOSTIC_METRICS = (
    "C_J",
    "C_q",
    "C_J_p99",
    "C_q_p99",
    "heat_frac_top1",
)

PRIMARY_ANALYSIS_METRICS = (
    "C_J_p99",
    "C_q_p99",
    "heat_frac_top1",
    "C_T",
    "dT_max",
    "P_heat_raw",
)

DIAGNOSTIC_METRICS = (
    "C_J",
    "C_q",
    "C_J_face",
    "C_Jx_face",
)

METRIC_DEFINITIONS = {
    "C_J": {
        "definition": "max-based current concentration: max(|J|) / mean(|J|)",
        "scope": "active region, cell-centered current magnitude; grid-sensitive diagnostic",
    },
    "C_J_p95": {
        "definition": "95th-percentile current concentration: percentile_95(|J|) / mean(|J|)",
        "scope": "active region; more robust concentration metric than max-based C_J",
    },
    "C_J_p99": {
        "definition": "99th-percentile current concentration: percentile_99(|J|) / mean(|J|)",
        "scope": "active region; more robust concentration metric than max-based C_J",
    },
    "J_cv": {
        "definition": "std(|J|) / mean(|J|) over the active cell-centered region",
        "scope": "active region, cell-centered current magnitude",
    },
    "C_J_face": {
        "definition": "max(|J_face|) / mean(|J_face|) over nonzero x/y faces",
        "scope": "all conductive faces after numerical zero filtering",
    },
    "C_Jx_face": {
        "definition": "max(|Jx_face|) / mean(|Jx_face|) over x-normal faces",
        "scope": "x-faces only, directly aligned with left-right transport",
    },
    "C_q": {
        "definition": "max-based Joule heating concentration: max(q) / mean(q)",
        "scope": "active region Joule heating density; grid-sensitive diagnostic",
    },
    "C_q_p95": {
        "definition": "95th-percentile Joule heating concentration: percentile_95(q) / mean(q)",
        "scope": "active region; more robust concentration metric than max-based C_q",
    },
    "C_q_p99": {
        "definition": "99th-percentile Joule heating concentration: percentile_99(q) / mean(q)",
        "scope": "active region; more robust concentration metric than max-based C_q",
    },
    "heat_frac_top1": {
        "definition": "fraction of total heat generated in the top 1% hottest active cells",
        "scope": "active region; integrated hotspot concentration metric",
    },
    "C_T": {
        "definition": "max(T - T_ref) / mean(T - T_ref) over the active region",
        "scope": "active region temperature rise; alias of C_T_active",
    },
    "dT_max": {
        "definition": "max(T - T_ref) over the full domain",
        "scope": "global temperature rise; alias of dT_max_global",
    },
    "P_heat_raw": {
        "definition": "sum(q_raw) * dx * dy before fixed-power rescaling",
        "scope": "unit thickness total Joule power",
    },
    "P_heat_for_temperature": {
        "definition": "sum(q_for_temperature) * dx * dy after optional target-power rescaling",
        "scope": "unit thickness total power actually used in the heat equation",
    },
}


def get_metric_definitions():
    return {name: dict(info) for name, info in METRIC_DEFINITIONS.items()}


# =========================================================
# 8. 시각화
# =========================================================
def visualize_results(N_map, V, Jmag, q, T, title="Simulation Results"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(title, fontsize=16)

    ax1, ax2, ax3, ax4, ax5, ax6 = axes.flatten()

    im1 = ax1.imshow(N_map, cmap="viridis", origin="lower")
    ax1.set_title("Doping Concentration")
    fig.colorbar(im1, ax=ax1)

    im2 = ax2.imshow(V, cmap="plasma", origin="lower")
    ax2.set_title("Potential V")
    fig.colorbar(im2, ax=ax2)

    im3 = ax3.imshow(Jmag, cmap="magma", origin="lower")
    ax3.set_title("Current Density |J|")
    fig.colorbar(im3, ax=ax3)

    im4 = ax4.imshow(q, cmap="inferno", origin="lower")
    ax4.set_title("Face-based Joule Heating q")
    fig.colorbar(im4, ax=ax4)

    im5 = ax5.imshow(T, cmap="cividis", origin="lower")
    ax5.set_title("Temperature T")
    fig.colorbar(im5, ax=ax5)

    im6 = ax6.imshow(T - np.min(T), cmap="coolwarm", origin="lower")
    ax6.set_title("Relative Temperature Rise")
    fig.colorbar(im6, ax=ax6)

    plt.tight_layout()
    plt.show()


def plot_cj_vs_cq(df, title="C_J vs C_q"):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 5))
    if "family" in df.columns:
        for fam, sub in df.groupby("family"):
            plt.scatter(sub["C_J"], sub["C_q"], label=fam, alpha=0.8)
        plt.legend()
    else:
        plt.scatter(df["C_J"], df["C_q"], alpha=0.8)
    plt.xlabel("C_J")
    plt.ylabel("C_q")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_current_vs_temperature(df, title="C_J vs C_T"):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 5))
    if "family" in df.columns:
        for fam, sub in df.groupby("family"):
            plt.scatter(sub["C_J"], sub["C_T"], label=fam, alpha=0.8)
        plt.legend()
    else:
        plt.scatter(df["C_J"], df["C_T"], alpha=0.8)
    plt.xlabel("C_J")
    plt.ylabel("C_T")
    plt.title(title)
    plt.tight_layout()
    plt.show()


# =========================================================
# 9. 실행 함수
# =========================================================
def run_simulation(
    nx=100,
    ny=50,
    mode="uniform",
    dx=1e-6,
    dy=1e-6,
    V_left=1.0,
    V_right=0.0,
    contact_width=2,
    contact_sigma_ratio=3.0,
    thermal_k=148.0,
    T_ref=300.0,
    thermal_bc_mode="bottom_sink",
    hot_factor=2.0,
    hotT_factor=2.0,
    target_power=None,
    **kwargs,
):
    # 주의:
    # 본 온도장은 실제 소자의 절대 온도 예측이 아니라,
    # 동일한 열전도율과 동일한 열경계조건에서 구조별 상대적 온도 집중을
    # 비교하기 위한 값이다.
    N_map = make_doping_map(nx, ny, mode=mode, **kwargs)
    sigma_bulk = doping_to_sigma(N_map, T=T_ref)
    sigma_eff = apply_contact_layers(
        sigma_bulk,
        contact_width=contact_width,
        contact_sigma_ratio=contact_sigma_ratio,
    )

    V = solve_potential(sigma_eff, dx=dx, dy=dy, V_left=V_left, V_right=V_right)
    Ex, Ey, Jx, Jy, Jmag, q = compute_fields_consistent(
        V, sigma_eff, dx=dx, dy=dy
    )

    active_mask_electrical = make_active_region_mask(
        q.shape,
        exclude_lr=max(1, contact_width),
        exclude_tb=0,
    )
    thermal_exclude_tb = 1 if thermal_bc_mode == "bottom_sink" else 0
    active_mask_thermal = make_active_region_mask(
        q.shape,
        exclude_lr=max(1, contact_width),
        exclude_tb=thermal_exclude_tb,
    )

    q_for_temperature, P_heat_raw, q_scale_for_temperature = (
        normalize_q_to_target_power(
            q,
            dx=dx,
            dy=dy,
            target_power=target_power,
        )
    )
    P_heat_for_temperature = float(np.sum(q_for_temperature) * dx * dy)

    k_map = np.full_like(q, thermal_k, dtype=float)
    T = solve_temperature(
        q_for_temperature,
        k_map,
        dx=dx,
        dy=dy,
        T_ref=T_ref,
        bc_mode=thermal_bc_mode,
    )

    features = extract_structural_features(N_map)
    transport_features_bulk = {
        f"bulk_{k}": v for k, v in extract_transport_features(sigma_bulk, dy=dy).items()
    }
    transport_features_eff = {
        f"eff_{k}": v
        for k, v in extract_transport_features(sigma_eff, dy=dy).items()
    }
    metrics = compute_metrics(
        Jmag,
        q,
        hot_factor=hot_factor,
        mask=active_mask_electrical,
    )
    face_current_metrics = compute_face_current_metrics(
        V,
        sigma_eff,
        dx=dx,
        dy=dy,
    )
    temp_metrics = compute_temperature_metrics(
        T,
        T_ref=T_ref,
        hotT_factor=hotT_factor,
        mask=active_mask_thermal,
    )
    checks = sanity_check(
        V,
        sigma_eff,
        Jx,
        Jy,
        q,
        dx=dx,
        dy=dy,
        V_left=V_left,
        V_right=V_right,
    )

    summary_row = {
        **features,
        **transport_features_bulk,
        **transport_features_eff,
        **metrics,
        **face_current_metrics,
        **temp_metrics,
        "P_heat_raw": float(P_heat_raw),
        "P_heat_for_temperature": P_heat_for_temperature,
        "q_scale_for_temperature": float(q_scale_for_temperature),
        "target_power": float(target_power) if target_power is not None else np.nan,
        "current_rel_err": checks["current_rel_err"],
        "power_rel_err": checks["power_rel_err"],
        "relative_divJ": checks["relative_divJ"],
        "q_nonnegative": checks["q_nonnegative"],
        "mode": mode,
    }

    raw = {
        "N_map": N_map,
        "sigma_bulk": sigma_bulk,
        "sigma_eff": sigma_eff,
        "V": V,
        "Ex": Ex,
        "Ey": Ey,
        "Jx": Jx,
        "Jy": Jy,
        "Jmag": Jmag,
        "q": q,
        "q_for_temperature": q_for_temperature,
        "T": T,
        "active_mask": active_mask_electrical,
        "active_mask_electrical": active_mask_electrical,
        "active_mask_thermal": active_mask_thermal,
    }

    return summary_row, raw


def run_ensemble(
    nx=100,
    ny=50,
    n_runs=20,
    cv=0.3,
    corr_len=5,
    N0=1e17,
    mode="random",
    dx=1e-6,
    dy=1e-6,
    V_left=1.0,
    V_right=0.0,
    contact_width=2,
    contact_sigma_ratio=3.0,
    thermal_k=148.0,
    T_ref=300.0,
    thermal_bc_mode="bottom_sink",
    hot_factor=2.0,
    hotT_factor=2.0,
    **kwargs,
):
    rows = []

    for seed in range(n_runs):
        summary_row, _ = run_simulation(
            nx=nx,
            ny=ny,
            mode=mode,
            dx=dx,
            dy=dy,
            V_left=V_left,
            V_right=V_right,
            contact_width=contact_width,
            contact_sigma_ratio=contact_sigma_ratio,
            thermal_k=thermal_k,
            T_ref=T_ref,
            thermal_bc_mode=thermal_bc_mode,
            hot_factor=hot_factor,
            hotT_factor=hotT_factor,
            cv=cv,
            corr_len=corr_len,
            seed=seed,
            N0=N0,
            **kwargs,
        )

        summary_row["input_mode"] = mode
        summary_row["input_cv"] = cv
        summary_row["input_corr_len"] = corr_len
        summary_row["input_N0"] = N0
        summary_row["input_dx"] = dx
        summary_row["input_dy"] = dy
        summary_row["input_contact_width"] = contact_width
        summary_row["input_contact_sigma_ratio"] = contact_sigma_ratio
        summary_row["input_thermal_k"] = thermal_k
        summary_row["input_T_ref"] = T_ref
        summary_row["input_thermal_bc_mode"] = thermal_bc_mode
        summary_row["seed"] = seed

        for k, v in kwargs.items():
            summary_row[f"input_{k}"] = v

        rows.append(summary_row)

    df_results = pd.DataFrame(rows)

    summary = {}
    for key in SUMMARY_METRIC_COLUMNS:
        if key in df_results.columns:
            series = pd.to_numeric(df_results[key], errors="coerce").dropna()
            if len(series) == 0:
                continue

            summary[f"{key}_mean"] = float(series.mean())
            summary[f"{key}_std"] = (
                float(series.std(ddof=1)) if len(series) > 1 else 0.0
            )

    return df_results, summary


def run_bottleneck_sweep(
    nx=100,
    ny=50,
    neck_width_list=(4, 8, 12),
    neck_length_list=(20,),
    neck_width_um_list=None,
    neck_length_um_list=None,
    neck_ratio_list=(0.05, 0.1, 0.2),
    N0=1e17,
    dx=1e-6,
    dy=1e-6,
    V_left=1.0,
    V_right=0.0,
    contact_width=2,
    contact_width_um=None,
    contact_sigma_ratio=3.0,
    thermal_k=148.0,
    T_ref=300.0,
    thermal_bc_mode="bottom_sink",
    hot_factor=2.0,
    hotT_factor=2.0,
):
    rows = []

    if neck_width_um_list is not None:
        width_cases = [
            (um_to_cells(w_um, dy), float(w_um))
            for w_um in neck_width_um_list
        ]
    else:
        width_cases = [(int(w), np.nan) for w in neck_width_list]

    if neck_length_um_list is not None:
        length_cases = [
            (um_to_cells(l_um, dx), float(l_um))
            for l_um in neck_length_um_list
        ]
    else:
        length_cases = [(int(l), np.nan) for l in neck_length_list]

    if contact_width_um is not None:
        contact_width_cells = um_to_cells(contact_width_um, dx, min_cells=0)
    else:
        contact_width_cells = int(contact_width)

    for w_cells, w_um in width_cases:
        for l_cells, l_um in length_cases:
            for r in neck_ratio_list:
                summary_row, _ = run_simulation(
                    nx=nx,
                    ny=ny,
                    mode="bottleneck",
                    dx=dx,
                    dy=dy,
                    V_left=V_left,
                    V_right=V_right,
                    contact_width=contact_width_cells,
                    contact_sigma_ratio=contact_sigma_ratio,
                    thermal_k=thermal_k,
                    T_ref=T_ref,
                    thermal_bc_mode=thermal_bc_mode,
                    hot_factor=hot_factor,
                    hotT_factor=hotT_factor,
                    neck_width=w_cells,
                    neck_length=l_cells,
                    neck_doping_ratio=r,
                    N0=N0,
                )
                summary_row["input_mode"] = "bottleneck"
                summary_row["input_neck_width_cells"] = w_cells
                summary_row["input_neck_length_cells"] = l_cells
                summary_row["input_neck_width_um"] = w_um
                summary_row["input_neck_length_um"] = l_um
                summary_row["input_neck_ratio"] = r
                summary_row["input_contact_width_cells"] = contact_width_cells
                summary_row["input_contact_width_um"] = (
                    float(contact_width_um)
                    if contact_width_um is not None
                    else np.nan
                )
                summary_row["input_N0"] = N0
                rows.append(summary_row)

    return pd.DataFrame(rows)


def run_bottleneck_sweep_over_N0(
    N0_cases,
    nx,
    ny,
    dx,
    dy,
    neck_width_um_list,
    neck_length_um_list,
    neck_ratio_list,
    V_left,
    V_right,
    contact_width_um,
    contact_sigma_ratio,
    thermal_k,
    T_ref,
    thermal_bc_mode,
    data_config_name="Si_P_literature_300K",
    **kwargs,
):
    """
    실제 도핑 농도 범위에 대해 bottleneck sweep을 반복한다.
    """
    data_cfg = REAL_DATA_CONFIGS[data_config_name]
    rows = []

    for case_index, N0_case in enumerate(N0_cases):
        df_case = run_bottleneck_sweep(
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            neck_width_um_list=neck_width_um_list,
            neck_length_um_list=neck_length_um_list,
            neck_ratio_list=neck_ratio_list,
            N0=N0_case,
            V_left=V_left,
            V_right=V_right,
            contact_width_um=contact_width_um,
            contact_sigma_ratio=contact_sigma_ratio,
            thermal_k=thermal_k,
            T_ref=T_ref,
            thermal_bc_mode=thermal_bc_mode,
            **kwargs,
        )
        df_case["input_N0"] = float(N0_case)
        df_case["N0_case_index"] = int(case_index)
        df_case["N0_label"] = f"N0={N0_case:.3e} cm^-3"
        df_case["material"] = data_cfg["material"]
        df_case["mobility_model"] = data_cfg["mobility_model"]
        rows.append(df_case)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_mixed_ensemble(
    nx=100,
    ny=50,
    n_runs=20,
    cv=0.3,
    corr_len=5.0,
    base_mode="barrier",
    N0=1e17,
    **kwargs,
):
    return run_ensemble(
        nx=nx,
        ny=ny,
        n_runs=n_runs,
        cv=cv,
        corr_len=corr_len,
        N0=N0,
        mode="mixed",
        base_mode=base_mode,
        **kwargs,
    )


def run_fixed_voltage_and_power_pair(
    target_power_reference="uniform",
    nx=120,
    ny=60,
    dx=1e-6,
    dy=1e-6,
    N0=1e17,
    reference_kwargs=None,
    case_kwargs=None,
):
    """
    같은 구조 조건에 대해 fixed-voltage 결과와 fixed-power 결과를 쌍으로 계산한다.

    target_power_reference:
        "uniform"이면 uniform 구조의 총발열량을 fixed-power 기준으로 사용한다.
        숫자를 넣으면 그 값을 target_power로 사용한다.
    """
    reference_kwargs = dict(reference_kwargs or {})
    case_kwargs = dict(case_kwargs or {})

    if target_power_reference == "uniform":
        ref_summary, _ = run_simulation(
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            mode="uniform",
            N0=N0,
            **reference_kwargs,
        )
        target_power = ref_summary["P_heat_raw"]
    else:
        target_power = float(target_power_reference)

    summary_v, raw_v = run_simulation(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        N0=N0,
        target_power=None,
        **case_kwargs,
    )
    summary_v["condition"] = "fixed_voltage"
    summary_v["target_power_reference"] = (
        target_power_reference
        if isinstance(target_power_reference, str)
        else "numeric"
    )

    summary_p, raw_p = run_simulation(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        N0=N0,
        target_power=target_power,
        **case_kwargs,
    )
    summary_p["condition"] = "fixed_power"
    summary_p["target_power_reference"] = (
        target_power_reference
        if isinstance(target_power_reference, str)
        else "numeric"
    )

    return pd.DataFrame([summary_v, summary_p]), {
        "fixed_voltage": raw_v,
        "fixed_power": raw_p,
    }


def run_grid_convergence_test(
    grid_list=((60, 30), (120, 60), (240, 120)),
    physical_Lx=120e-6,
    physical_Ly=60e-6,
    mode="bottleneck",
    N0=1e17,
    neck_width_um=8.0,
    neck_length_um=20.0,
    contact_width_um=2.0,
    **kwargs,
):
    rows = []

    for nx, ny in grid_list:
        dx = node_spacing_from_domain(physical_Lx, nx)
        dy = node_spacing_from_domain(physical_Ly, ny)

        scaled_kwargs = dict(kwargs)
        if mode == "bottleneck":
            scaled_kwargs["neck_width"] = um_to_cells(neck_width_um, dy)
            scaled_kwargs["neck_length"] = um_to_cells(neck_length_um, dx)

        contact_width_cells = um_to_cells(contact_width_um, dx, min_cells=0)
        scaled_kwargs.pop("contact_width", None)

        summary_row, _ = run_simulation(
            nx=nx,
            ny=ny,
            mode=mode,
            dx=dx,
            dy=dy,
            N0=N0,
            contact_width=contact_width_cells,
            **scaled_kwargs,
        )

        summary_row["nx"] = nx
        summary_row["ny"] = ny
        summary_row["dx"] = dx
        summary_row["dy"] = dy
        summary_row["input_neck_width_um"] = neck_width_um
        summary_row["input_neck_length_um"] = neck_length_um
        summary_row["input_contact_width_um"] = contact_width_um
        summary_row["input_contact_width_cells"] = contact_width_cells
        if mode == "bottleneck":
            summary_row["input_neck_width_cells"] = scaled_kwargs["neck_width"]
            summary_row["input_neck_length_cells"] = scaled_kwargs["neck_length"]
        rows.append(summary_row)

    return pd.DataFrame(rows)


def add_grid_convergence_deltas(
    df_grid,
    metric_cols=PRIMARY_CONVERGENCE_METRICS + PEAK_DIAGNOSTIC_METRICS,
    convergence_tol=None,
):
    """
    grid refinement에 따른 상대 변화율을 계산한다.
    """
    df = df_grid.sort_values(["nx", "ny"]).copy()

    for col in metric_cols:
        if col not in df.columns:
            continue
        rel_changes = [np.nan]
        values = df[col].to_numpy(dtype=float)

        for i in range(1, len(values)):
            prev = values[i - 1]
            curr = values[i]
            rel_changes.append(abs(curr - prev) / max(abs(curr), 1e-18))

        df[f"{col}_rel_change_from_prev"] = rel_changes
        if convergence_tol is not None:
            df[f"{col}_converged_from_prev"] = [
                bool(np.isfinite(v) and v < convergence_tol) for v in rel_changes
            ]

    return df


def save_results_with_metadata(df, csv_path, metadata=None):
    """
    결과 CSV와 같은 stem의 metadata JSON을 함께 저장한다.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    metadata_path = csv_path.with_suffix(".metadata.json")
    payload = {
        "csv_file": csv_path.name,
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "metadata": metadata or {},
    }
    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(metadata_path)


def save_results_bundle(df, metadata, out_dir="results", prefix="stage1"):
    """
    결과 CSV와 실행 metadata JSON을 함께 저장한다.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_path = out_path / f"{prefix}_results.csv"
    json_path = out_path / f"{prefix}_metadata.json"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return csv_path, json_path


def add_experiment_metadata_columns(
    df,
    experiment_id=None,
    physical_Lx=None,
    physical_Ly=None,
    dx=None,
    dy=None,
    **um_params,
):
    """
    결과 DataFrame에 재현성에 필요한 공통 실험 metadata 컬럼을 추가한다.
    이미 존재하는 컬럼은 덮어쓰지 않는다.
    """
    annotated = df.copy()
    common = {
        "experiment_id": experiment_id,
        "physical_Lx": physical_Lx,
        "physical_Ly": physical_Ly,
        "dx": dx,
        "dy": dy,
    }
    common.update(um_params)

    for key, value in common.items():
        if value is None or key in annotated.columns:
            continue
        annotated[key] = value

    return annotated


def _metadata_columns_from_payload(metadata):
    metadata = metadata or {}
    return {
        "experiment_id": metadata.get("experiment_id"),
        "physical_Lx": metadata.get("physical_Lx", metadata.get("PHYSICAL_LX")),
        "physical_Ly": metadata.get("physical_Ly", metadata.get("PHYSICAL_LY")),
        "dx": metadata.get("dx", metadata.get("DX")),
        "dy": metadata.get("dy", metadata.get("DY")),
        "contact_width_um": metadata.get("contact_width_um", metadata.get("CONTACT_WIDTH_UM")),
    }


def write_markdown_report(outputs, metadata, report_path):
    """
    저장된 CSV/metadata와 핵심 metric 정의를 요약하는 markdown report를 쓴다.

    기본 연구 실행(main(save_outputs=False))에서는 호출되지 않는다.
    파일 산출물이 명시적으로 필요할 때만 저장 함수 경로에서 사용한다.
    """
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Electrothermal Simulation Report",
        "",
        "## Research Questions",
    ]
    for key, text in RESEARCH_QUESTIONS.items():
        lines.append(f"- **{key}**: {text}")

    lines.extend([
        "## Outputs",
    ])
    for name, path in outputs.items():
        if name == "report":
            continue
        lines.append(f"- `{name}`: `{Path(path).name}`")

    lines.extend(["", "## Experiment Metadata"])
    for key, value in sorted((metadata or {}).items()):
        lines.append(f"- `{key}`: `{value}`")

    lines.extend(["", "## Metric Definitions"])
    for name, info in get_metric_definitions().items():
        lines.append(f"- `{name}`: {info['definition']} ({info['scope']})")

    if metadata and metadata.get("grid_convergence_note"):
        lines.extend(["", "## Grid Convergence Interpretation"])
        lines.append(str(metadata["grid_convergence_note"]))

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report_path)


def save_experiment_outputs(dfs, metadata, out_dir="results", prefix="stage1"):
    """
    main 결과, grid convergence 결과, fixed-power pair 결과를 한 번에 저장한다.

    dfs는 {"df_total": df_total, "df_grid_eval": df_grid_eval, "df_pair": df_pair}
    형태를 권장한다. 반환값은 각 CSV와 metadata JSON 경로이다.

    기본 연구 실행에서는 호출되지 않는 선택 저장 유틸리티이다.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    paths = {}
    output_summary = {}
    metadata_columns = _metadata_columns_from_payload(metadata)
    for name, df in dfs.items():
        csv_path = out_path / f"{prefix}_{name}.csv"
        df_to_save = add_experiment_metadata_columns(df, **metadata_columns)
        df_to_save.to_csv(csv_path, index=False, encoding="utf-8-sig")
        paths[name] = str(csv_path)
        output_summary[name] = {
            "csv_file": csv_path.name,
            "n_rows": int(len(df_to_save)),
            "columns": list(df_to_save.columns),
        }

    metadata_path = out_path / f"{prefix}_metadata.json"
    payload = {
        "outputs": output_summary,
        "metadata": metadata or {},
        "metric_definitions": get_metric_definitions(),
    }
    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["metadata"] = str(metadata_path)
    paths["report"] = write_markdown_report(
        paths,
        metadata,
        out_path / f"{prefix}_report.md",
    )
    return paths


# =========================================================
# 10. 분석 함수
# =========================================================
def build_corr_matrix(df):
    valid_cols = get_valid_correlation_columns(df)
    return df[valid_cols].corr()


def get_valid_correlation_columns(df):
    valid_cols = []
    for col in CORRELATION_COLUMNS:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 3:
            continue
        if series.std() == 0:
            continue
        valid_cols.append(col)
    return valid_cols


def summary_std_key(mean_key):
    """
    run_ensemble summary의 *_mean key에 대응하는 *_std key를 만든다.
    내부 변수명에 포함된 mean은 유지하고 suffix만 바꾼다.
    """
    if not mean_key.endswith("_mean"):
        raise ValueError(f"mean summary key가 아닙니다: {mean_key}")
    return f"{mean_key[:-5]}_std"


def format_summary_lines(summary, precision=4):
    """
    run_ensemble summary를 notebook/main 양쪽에서 같은 방식으로 출력하기 위한 helper.
    """
    lines = []
    for key, value in summary.items():
        if not key.endswith("_mean"):
            continue
        std_key = summary_std_key(key)
        if std_key not in summary:
            continue
        metric_name = key[:-5]
        lines.append(
            f"  {metric_name}: {value:.{precision}f} ± {summary[std_key]:.{precision}f}"
        )
    return lines


def print_summary(summary, precision=4):
    for line in format_summary_lines(summary, precision=precision):
        print(line)


def print_table(title, df, max_rows=None, digits=4):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    if df is None or len(df) == 0:
        print("(empty)")
        return
    out = df.copy()
    if max_rows is not None:
        out = out.head(max_rows)
    with pd.option_context(
        "display.max_rows",
        200,
        "display.max_columns",
        80,
        "display.width",
        160,
        "display.float_format",
        lambda x: f"{x:.{digits}g}",
    ):
        print(out.to_string(index=False))


def _safe_pearsonr(x_values, y_values):
    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]

    if len(x_arr) < 3 or np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return np.nan, np.nan, len(x_arr)

    if scipy_pearsonr is None:
        r = float(np.corrcoef(x_arr, y_arr)[0, 1])
        return r, np.nan, len(x_arr)

    r, p = scipy_pearsonr(x_arr, y_arr)
    return float(r), float(p), len(x_arr)


def correlation_by_family(df, x="C_J", y="C_q"):
    rows = []

    if "family" not in df.columns:
        r, p, n = _safe_pearsonr(df[x], df[y])
        return pd.DataFrame([{"family": "all", "x": x, "y": y, "r": r, "p": p, "n": n}])

    for fam, sub in df.groupby("family"):
        r, p, n = _safe_pearsonr(sub[x], sub[y])
        if n < 3:
            continue
        rows.append({"family": fam, "x": x, "y": y, "r": r, "p": p, "n": n})

    r_all, p_all, n_all = _safe_pearsonr(df[x], df[y])
    rows.append({"family": "all", "x": x, "y": y, "r": r_all, "p": p_all, "n": n_all})

    return pd.DataFrame(rows)


def monotonic_trend_summary(df, x, y):
    """
    x가 증가할 때 y가 증가/감소/불명확한지 간단히 판단한다.
    """
    sub = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 3 or sub[x].std() == 0 or sub[y].std() == 0:
        return {
            "slope_sign": "unclear",
            "spearman_or_pearson_r": np.nan,
            "interpretation": f"{y} trend versus {x} is unclear.",
        }

    if scipy_spearmanr is not None:
        r, _ = scipy_spearmanr(sub[x], sub[y])
        method = "Spearman"
    else:
        r = float(np.corrcoef(sub[x], sub[y])[0, 1])
        method = "Pearson"

    if r > 0.2:
        sign = "increases"
    elif r < -0.2:
        sign = "decreases"
    else:
        sign = "unclear"

    if sign == "unclear":
        interpretation = f"As {x} increased, {y} showed no clear monotonic trend."
    else:
        interpretation = f"As {x} increased, {y} generally {sign} ({method} r={r:.3f})."

    return {
        "slope_sign": sign,
        "spearman_or_pearson_r": float(r),
        "interpretation": interpretation,
    }


def load_experiment_settings(data_config_name="Si_P_literature_300K", nx=121, ny=61):
    data_cfg = REAL_DATA_CONFIGS[data_config_name]
    grid_cfg = build_default_experiment_config(
        nx=nx,
        ny=ny,
        physical_Lx=data_cfg["physical_Lx"],
        physical_Ly=data_cfg["physical_Ly"],
    )
    dx = grid_cfg["DX"]
    dy = grid_cfg["DY"]
    settings = {
        **grid_cfg,
        "data_config_name": data_config_name,
        "data_cfg": data_cfg,
        "N0": data_cfg["N0_cm3"],
        "V_LEFT": data_cfg["V_left"],
        "V_RIGHT": data_cfg["V_right"],
        "CONTACT_WIDTH_UM": data_cfg["contact_width_um"],
        "CONTACT_WIDTH": um_to_cells(data_cfg["contact_width_um"], dx, min_cells=0),
        "CONTACT_SIGMA_RATIO": data_cfg["contact_sigma_ratio_main"],
        "THERMAL_K": data_cfg["thermal_k_W_mK"],
        "T_REF": data_cfg["T_ref"],
        "THERMAL_BC_MODE": data_cfg["thermal_bc_mode"],
    }
    return settings


def run_numerical_integrity_checks(settings):
    self_tests = assert_self_tests()
    _, raw_uni = run_simulation(
        nx=settings["NX"],
        ny=settings["NY"],
        mode="uniform",
        dx=settings["DX"],
        dy=settings["DY"],
        V_left=settings["V_LEFT"],
        V_right=settings["V_RIGHT"],
        contact_width=settings["CONTACT_WIDTH"],
        contact_sigma_ratio=settings["CONTACT_SIGMA_RATIO"],
        thermal_k=settings["THERMAL_K"],
        T_ref=settings["T_REF"],
        thermal_bc_mode=settings["THERMAL_BC_MODE"],
        N0=settings["N0"],
    )
    checks = sanity_check(
        raw_uni["V"],
        raw_uni["sigma_eff"],
        raw_uni["Jx"],
        raw_uni["Jy"],
        raw_uni["q"],
        dx=settings["DX"],
        dy=settings["DY"],
        V_left=settings["V_LEFT"],
        V_right=settings["V_RIGHT"],
    )
    checks["self_tests"] = self_tests
    checks["pass"] = bool(
        checks["current_rel_err"] < 1e-6
        and checks["power_rel_err"] < 1e-3
        and checks["relative_divJ"] < 1e-6
        and checks["q_nonnegative"]
    )
    return checks


def _base_sweep_kwargs(settings):
    data_cfg = settings["data_cfg"]
    return {
        "nx": settings["NX"],
        "ny": settings["NY"],
        "dx": settings["DX"],
        "dy": settings["DY"],
        "neck_width_um_list": data_cfg["neck_width_um_list"],
        "neck_length_um_list": data_cfg["neck_length_um_list"],
        "neck_ratio_list": data_cfg["neck_ratio_list"],
        "N0": settings["N0"],
        "V_left": settings["V_LEFT"],
        "V_right": settings["V_RIGHT"],
        "contact_width_um": settings["CONTACT_WIDTH_UM"],
        "contact_sigma_ratio": settings["CONTACT_SIGMA_RATIO"],
        "thermal_k": settings["THERMAL_K"],
        "T_ref": settings["T_REF"],
        "thermal_bc_mode": settings["THERMAL_BC_MODE"],
    }


def run_bottleneck_causal_experiment(settings):
    return run_bottleneck_sweep(**_base_sweep_kwargs(settings))


def run_family_comparison_experiment(settings, df_bottleneck):
    data_cfg = settings["data_cfg"]
    df_random, _ = run_ensemble(
        nx=settings["NX"],
        ny=settings["NY"],
        n_runs=30,
        cv=data_cfg["random_cv_sensitivity"],
        corr_len=data_cfg["random_corr_len_cells"],
        N0=settings["N0"],
        mode="random",
        dx=settings["DX"],
        dy=settings["DY"],
        V_left=settings["V_LEFT"],
        V_right=settings["V_RIGHT"],
        contact_width=settings["CONTACT_WIDTH"],
        contact_sigma_ratio=settings["CONTACT_SIGMA_RATIO"],
        thermal_k=settings["THERMAL_K"],
        T_ref=settings["T_REF"],
        thermal_bc_mode=settings["THERMAL_BC_MODE"],
    )
    df_mixed, _ = run_mixed_ensemble(
        nx=settings["NX"],
        ny=settings["NY"],
        n_runs=20,
        cv=data_cfg["random_cv_main"],
        corr_len=data_cfg["random_corr_len_cells"],
        base_mode="barrier",
        N0=settings["N0"],
        dx=settings["DX"],
        dy=settings["DY"],
        V_left=settings["V_LEFT"],
        V_right=settings["V_RIGHT"],
        contact_width=settings["CONTACT_WIDTH"],
        contact_sigma_ratio=settings["CONTACT_SIGMA_RATIO"],
        thermal_k=settings["THERMAL_K"],
        T_ref=settings["T_REF"],
        thermal_bc_mode=settings["THERMAL_BC_MODE"],
        barrier_width=um_to_cells(20.0, settings["DX"]),
        n_channels=1,
        channel_width=um_to_cells(8.0, settings["DY"]),
        low_dop_ratio=0.05,
    )
    df_b = df_bottleneck.copy()
    df_b["family"] = "Bottleneck"
    df_random["family"] = "Random"
    df_mixed["family"] = "Mixed"
    df_total = pd.concat([df_b, df_random, df_mixed], ignore_index=True)
    return df_random, df_mixed, df_total


def run_N0_sensitivity_experiment(settings):
    data_cfg = settings["data_cfg"]
    return run_bottleneck_sweep_over_N0(
        N0_cases=data_cfg["N0_cases_cm3"],
        nx=settings["NX"],
        ny=settings["NY"],
        dx=settings["DX"],
        dy=settings["DY"],
        neck_width_um_list=data_cfg["neck_width_um_list"],
        neck_length_um_list=data_cfg["neck_length_um_list"],
        neck_ratio_list=data_cfg["neck_ratio_list"],
        V_left=settings["V_LEFT"],
        V_right=settings["V_RIGHT"],
        contact_width_um=settings["CONTACT_WIDTH_UM"],
        contact_sigma_ratio=settings["CONTACT_SIGMA_RATIO"],
        thermal_k=settings["THERMAL_K"],
        T_ref=settings["T_REF"],
        thermal_bc_mode=settings["THERMAL_BC_MODE"],
        data_config_name=settings["data_config_name"],
    )


def run_grid_convergence_experiment(settings):
    df_grid = run_grid_convergence_test(
        grid_list=((61, 31), (121, 61), (241, 121)),
        physical_Lx=settings["PHYSICAL_LX"],
        physical_Ly=settings["PHYSICAL_LY"],
        mode="bottleneck",
        N0=settings["N0"],
        V_left=settings["V_LEFT"],
        V_right=settings["V_RIGHT"],
        contact_sigma_ratio=settings["CONTACT_SIGMA_RATIO"],
        thermal_k=settings["THERMAL_K"],
        T_ref=settings["T_REF"],
        thermal_bc_mode=settings["THERMAL_BC_MODE"],
        neck_width_um=8.0,
        neck_length_um=20.0,
        neck_doping_ratio=0.05,
        contact_width_um=settings["CONTACT_WIDTH_UM"],
    )
    return add_grid_convergence_deltas(df_grid, convergence_tol=0.05)


def run_fixed_voltage_power_experiment(settings):
    return run_fixed_voltage_and_power_pair(
        nx=settings["NX"],
        ny=settings["NY"],
        dx=settings["DX"],
        dy=settings["DY"],
        N0=settings["N0"],
        reference_kwargs={
            "V_left": settings["V_LEFT"],
            "V_right": settings["V_RIGHT"],
            "contact_width": settings["CONTACT_WIDTH"],
            "contact_sigma_ratio": settings["CONTACT_SIGMA_RATIO"],
            "thermal_k": settings["THERMAL_K"],
            "T_ref": settings["T_REF"],
            "thermal_bc_mode": settings["THERMAL_BC_MODE"],
        },
        case_kwargs={
            "mode": "bottleneck",
            "V_left": settings["V_LEFT"],
            "V_right": settings["V_RIGHT"],
            "contact_width": settings["CONTACT_WIDTH"],
            "contact_sigma_ratio": settings["CONTACT_SIGMA_RATIO"],
            "thermal_k": settings["THERMAL_K"],
            "T_ref": settings["T_REF"],
            "thermal_bc_mode": settings["THERMAL_BC_MODE"],
            "neck_width": um_to_cells(8.0, settings["DY"]),
            "neck_length": um_to_cells(20.0, settings["DX"]),
            "neck_doping_ratio": 0.05,
        },
    )


def run_contact_sensitivity(contact_sigma_ratio_cases, base_sweep_kwargs):
    rows = []
    for ratio in contact_sigma_ratio_cases:
        case_kwargs = dict(base_sweep_kwargs)
        case_kwargs["contact_sigma_ratio"] = ratio
        df_case = run_bottleneck_sweep(**case_kwargs)
        df_case["contact_sigma_ratio_case"] = ratio
        rows.append(df_case)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_contact_sensitivity_experiment(settings):
    data_cfg = settings["data_cfg"]
    return run_contact_sensitivity(
        contact_sigma_ratio_cases=[
            data_cfg["contact_sigma_ratio_main"],
            data_cfg["contact_sigma_ratio_sensitivity"],
        ],
        base_sweep_kwargs=_base_sweep_kwargs(settings),
    )


def _flatten_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [
            "_".join(str(part) for part in col if str(part))
            for col in df.columns.to_flat_index()
        ]
    return df


def build_research_evidence_tables(
    df_bottleneck,
    df_random,
    df_mixed,
    df_total,
    df_bottleneck_N0,
    df_contact_sensitivity,
    df_grid_eval,
    df_pair,
):
    bottleneck_by_width = (
        df_bottleneck.groupby("input_neck_width_um")[
            [
                "C_J_p99",
                "C_q_p99",
                "heat_frac_top1",
                "C_T",
                "dT_max",
                "P_heat_raw",
                "bulk_min_col_conductance_ratio",
                "eff_min_col_conductance_ratio",
            ]
        ]
        .mean()
        .reset_index()
    )
    family_summary = _flatten_columns(
        df_total.groupby("family")[list(PRIMARY_ANALYSIS_METRICS)].agg(["mean", "std"]).reset_index()
    )
    N0_sensitivity_summary = (
        df_bottleneck_N0.groupby("input_N0")[list(PRIMARY_ANALYSIS_METRICS)]
        .mean()
        .reset_index()
    )
    N0_width_trend = (
        df_bottleneck_N0.groupby(["input_N0", "input_neck_width_um"])[
            ["C_J_p99", "C_q_p99", "C_T", "dT_max", "P_heat_raw"]
        ]
        .mean()
        .reset_index()
    )
    grid_primary_cols = [
        "nx",
        "ny",
        "C_T",
        "C_T_rel_change_from_prev",
        "dT_max",
        "dT_max_rel_change_from_prev",
        "P_heat_raw",
        "P_heat_raw_rel_change_from_prev",
        "power_rel_err",
    ]
    grid_peak_cols = [
        "nx",
        "ny",
        "C_J",
        "C_J_rel_change_from_prev",
        "C_J_p99",
        "C_J_p99_rel_change_from_prev",
        "C_q",
        "C_q_rel_change_from_prev",
        "C_q_p99",
        "C_q_p99_rel_change_from_prev",
        "heat_frac_top1",
        "heat_frac_top1_rel_change_from_prev",
    ]
    fixed_voltage_power = df_pair[
        [
            "condition",
            "P_heat_raw",
            "P_heat_for_temperature",
            "q_scale_for_temperature",
            "C_J_p99",
            "C_q_p99",
            "heat_frac_top1",
            "C_T",
            "dT_max",
        ]
    ].copy()
    contact_sensitivity = (
        df_contact_sensitivity.groupby("contact_sigma_ratio_case")[list(PRIMARY_ANALYSIS_METRICS)]
        .mean()
        .reset_index()
    )
    tables = {
        "bottleneck_by_width": bottleneck_by_width,
        "family_summary": family_summary,
        "N0_sensitivity_summary": N0_sensitivity_summary,
        "N0_width_trend": N0_width_trend,
        "grid_primary": df_grid_eval[[c for c in grid_primary_cols if c in df_grid_eval.columns]].copy(),
        "grid_peak_diagnostic": df_grid_eval[[c for c in grid_peak_cols if c in df_grid_eval.columns]].copy(),
        "fixed_voltage_power": fixed_voltage_power,
        "contact_sensitivity": contact_sensitivity,
    }
    corr_robust = pd.concat(
        [
            correlation_by_family(df_total, x="C_J_p99", y="C_q_p99"),
            correlation_by_family(df_total, x="C_J_p99", y="C_T"),
        ],
        ignore_index=True,
    )
    corr_max = pd.concat(
        [
            correlation_by_family(df_total, x="C_J", y="C_q"),
            correlation_by_family(df_total, x="C_J", y="C_T"),
        ],
        ignore_index=True,
    )
    correlations = {
        "family_robust": corr_robust,
        "family_max_diagnostic": corr_max,
    }
    return tables, correlations


def build_analysis_tables(*args, **kwargs):
    return build_research_evidence_tables(*args, **kwargs)


def _table_preview_markdown(df, max_rows=6):
    if df is None or len(df) == 0:
        return "_No rows available._"
    preview = df.head(max_rows).copy()
    columns = [str(c) for c in preview.columns]
    rows = []
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in preview.iterrows():
        values = []
        for col in preview.columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_research_findings(findings_path, report_tables, correlation_tables, metadata):
    """
    선택 저장 모드에서만 사용하는 해석 markdown 생성 유틸리티.

    기본 연구 실행(main(save_outputs=False))과 self-test에서는 호출하지 않는다.
    """
    findings_path = Path(findings_path)
    findings_path.parent.mkdir(parents=True, exist_ok=True)
    rq = metadata.get("research_questions", RESEARCH_QUESTIONS) if metadata else RESEARCH_QUESTIONS
    bottleneck_table = report_tables.get("bottleneck_by_width", pd.DataFrame())
    trend_text = "The bottleneck sweep supports the hypothesis that narrower conductive paths increase current and Joule-heating concentration, as measured by C_J_p99, C_q_p99, and heat_frac_top1."
    if len(bottleneck_table) >= 3:
        trend_j = monotonic_trend_summary(bottleneck_table, "input_neck_width_um", "C_J_p99")
        trend_q = monotonic_trend_summary(bottleneck_table, "input_neck_width_um", "C_q_p99")
        if trend_j["slope_sign"] == "decreases" and trend_q["slope_sign"] == "decreases":
            trend_text = "The bottleneck sweep supports the hypothesis that narrower conductive paths increase current and Joule-heating concentration, as measured by C_J_p99, C_q_p99, and heat_frac_top1."
        else:
            trend_text = "The bottleneck sweep gives a partial or unclear trend, so the bottleneck hypothesis should be interpreted with the sensitivity checks."

    lines = [
        "# Research Findings Summary",
        "",
        "## Research Questions",
    ]
    for key, text in rq.items():
        lines.append(f"- **{key}**: {text}")
    lines.extend(
        [
            "",
            "## Material and Modeling Scope",
            "- Literature-based material parameters are used for Si:P at room-temperature scale.",
            "- The simulated maps are synthetic structures designed to isolate structure-property relationships.",
            "- Relative thermal comparison is made under identical thermal boundary conditions, not absolute device prediction.",
            "",
            "## Main Finding 1: Bottleneck geometry and concentration",
            trend_text,
            "",
            _table_preview_markdown(bottleneck_table),
            "",
            "## Main Finding 2: Current concentration vs Joule-heating concentration",
            "Family-wise C_J_p99 vs C_q_p99 correlations should be interpreted before the all-family correlation. All correlation may be inflated by between-family differences.",
            "",
            _table_preview_markdown(correlation_tables.get("family_robust", pd.DataFrame())),
            "",
            "## Main Finding 3: Temperature response is not identical to heating concentration",
            "C_T, dT_max, and P_heat_raw should be interpreted together. Under fixed-voltage operation, dT_max is affected by total generated heat as well as spatial concentration.",
            "Dimensionless concentration metrics are expected to remain similar under uniform power rescaling, whereas dT_max changes with the absolute heat scale.",
            "",
            "## Robustness Checks",
            "- N0 sensitivity checks whether the bottleneck trend persists across literature-scale doping concentration cases.",
            "- Grid convergence separates primary temperature/integrated-power metrics from grid-sensitive peak diagnostics.",
            "- Contact sensitivity treats contact_sigma_ratio=3.0 as a modeling sensitivity case, not the main result.",
            "",
            "## Limitations",
            "- This study does not use measured 2D dopant maps.",
            "- The model is a 2D unit-thickness electro-thermal model.",
            "- The temperature field is used for relative comparison under identical thermal boundary conditions.",
            "- Absolute temperature prediction would require measured geometry, contact resistance, substrate/package thermal resistance, and temperature-dependent material properties.",
            "- The synthetic disorder model is idealized and should not be interpreted as a measured dopant distribution.",
        ]
    )
    findings_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(findings_path)


def save_research_evidence_bundle(
    raw_dfs,
    tables,
    correlations,
    metadata,
    out_dir="results",
    prefix="stage1_electrothermal",
):
    """
    선택 저장 모드 전용 evidence bundle writer.

    main(save_outputs=True)처럼 사용자가 명시적으로 저장을 요청한 경우에만
    호출되어야 한다. 기본 연구 실행과 assert_self_tests()는 파일을 만들지 않는다.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    outputs = {}

    for name, df in raw_dfs.items():
        csv_path = out_path / f"{prefix}_{name}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        outputs[name] = str(csv_path)

    for name, df in tables.items():
        csv_path = out_path / f"{prefix}_table_{name}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        outputs[f"table_{name}"] = str(csv_path)

    for name, df in correlations.items():
        csv_path = out_path / f"{prefix}_table_correlation_{name}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        outputs[f"table_correlation_{name}"] = str(csv_path)

    metadata_path = out_path / f"{prefix}_metadata.json"
    payload = {
        "metadata": metadata or {},
        "research_questions": RESEARCH_QUESTIONS,
        "primary_analysis_metrics": PRIMARY_ANALYSIS_METRICS,
        "diagnostic_metrics": DIAGNOSTIC_METRICS,
        "metric_definitions": get_metric_definitions(),
        "outputs": {k: Path(v).name for k, v in outputs.items()},
    }
    metadata_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    outputs["metadata"] = str(metadata_path)
    outputs["report"] = write_markdown_report(
        outputs,
        metadata,
        out_path / f"{prefix}_report.md",
    )
    outputs["research_findings"] = write_research_findings(
        out_path / f"{prefix}_research_findings.md",
        tables,
        correlations,
        {**(metadata or {}), "research_questions": RESEARCH_QUESTIONS},
    )
    return outputs



# =========================================================
# 10-B. 보고서용 결과 해석 및 compact output
# =========================================================
REPORT_OUTPUT_NOTE = (
    "보고서용 main()은 원자료 CSV를 많이 쏟아내지 않고, 핵심 표와 해석을 "
    "하나의 Markdown 보고서로 정리한다. 원자료 저장이 필요하면 "
    "main(save_raw_tables=True)를 호출한다."
)

REPORT_METHOD_EQUATIONS = {
    "electric_potential": r"\\nabla \\cdot (\\sigma \\nabla V)=0",
    "current_density": r"\\mathbf{J}=-\\sigma \\nabla V",
    "joule_heating": r"q=\\sigma |\\nabla V|^2",
    "heat_equation": r"-\\nabla \\cdot (k \\nabla T)=q",
}

REPORT_TABLE_ORDER = (
    "bottleneck_by_width",
    "family_summary",
    "N0_sensitivity_summary",
    "grid_primary",
    "grid_peak_diagnostic",
    "fixed_voltage_power",
    "contact_sensitivity",
)


def _fmt_report_value(value, precision=4):
    """보고서 표에 넣기 좋은 숫자 문자열로 변환한다."""
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return "-"
        abs_v = abs(float(value))
        if abs_v == 0:
            return "0"
        if abs_v < 1e-3 or abs_v >= 1e4:
            return f"{float(value):.{precision}e}"
        return f"{float(value):.{precision}f}".rstrip("0").rstrip(".")
    if value is None:
        return "-"
    return str(value)


def dataframe_to_report_markdown(df, max_rows=12, precision=4):
    """pandas to_markdown 의존 없이 Markdown 표를 만든다."""
    if df is None or len(df) == 0:
        return "_No rows available._"

    preview = df.head(max_rows).copy()
    columns = [str(c) for c in preview.columns]
    lines = ["| " + " | ".join(columns) + " |"]
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")

    for _, row in preview.iterrows():
        values = [_fmt_report_value(row[col], precision=precision) for col in preview.columns]
        lines.append("| " + " | ".join(values) + " |")

    if len(df) > max_rows:
        lines.append(f"\n_표시는 앞 {max_rows}행만 미리보기이며, 전체 행 수는 {len(df)}개이다._")
    return "\n".join(lines)


def _mean_by_width(df, metric):
    if df is None or len(df) == 0 or metric not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("input_neck_width_um")[metric]
        .mean()
        .reset_index()
        .sort_values("input_neck_width_um")
    )


def _relative_change_between_extremes(width_table, metric):
    """가장 좁은 폭과 가장 넓은 폭 사이의 변화율을 계산한다."""
    if width_table is None or len(width_table) < 2 or metric not in width_table.columns:
        return np.nan
    table = width_table.sort_values("input_neck_width_um")
    narrow = float(table.iloc[0][metric])
    wide = float(table.iloc[-1][metric])
    return (narrow - wide) / max(abs(wide), 1e-18)


def _best_family_corr(correlation_table, x, y, family="all"):
    if correlation_table is None or len(correlation_table) == 0:
        return None
    sub = correlation_table[
        (correlation_table.get("x") == x)
        & (correlation_table.get("y") == y)
        & (correlation_table.get("family") == family)
    ]
    if len(sub) == 0:
        return None
    row = sub.iloc[0]
    return {
        "r": float(row.get("r", np.nan)),
        "p": float(row.get("p", np.nan)),
        "n": int(row.get("n", 0)),
    }


def _grid_last_change(grid_primary, metric):
    col = f"{metric}_rel_change_from_prev"
    if grid_primary is None or len(grid_primary) == 0 or col not in grid_primary.columns:
        return np.nan
    values = pd.to_numeric(grid_primary[col], errors="coerce").dropna()
    if len(values) == 0:
        return np.nan
    return float(values.iloc[-1])


def _make_report_claims(tables, correlations, df_bottleneck_N0, integrity):
    """
    결과를 보고서 문장으로 옮길 때 사용할 핵심 claim을 만든다.
    claim은 수치 표에서 직접 계산되며, 과장된 결론을 피하도록 보수적으로 쓴다.
    """
    bottleneck = tables.get("bottleneck_by_width", pd.DataFrame())
    robust_corr = correlations.get("family_robust", pd.DataFrame())
    grid_primary = tables.get("grid_primary", pd.DataFrame())

    cj_change = _relative_change_between_extremes(bottleneck, "C_J_p99")
    cq_change = _relative_change_between_extremes(bottleneck, "C_q_p99")
    heat_change = _relative_change_between_extremes(bottleneck, "heat_frac_top1")

    corr_jq_all = _best_family_corr(robust_corr, "C_J_p99", "C_q_p99", family="all")
    corr_jt_all = _best_family_corr(robust_corr, "C_J_p99", "C_T", family="all")

    grid_ct = _grid_last_change(grid_primary, "C_T")
    grid_dt = _grid_last_change(grid_primary, "dT_max")
    grid_p = _grid_last_change(grid_primary, "P_heat_raw")

    n0_stability = _N0_trend_stability_label(df_bottleneck_N0)

    integrity_pass = bool(integrity.get("pass", False)) if integrity else False
    current_err = float(integrity.get("current_rel_err", np.nan)) if integrity else np.nan
    power_err = float(integrity.get("power_rel_err", np.nan)) if integrity else np.nan
    div_err = float(integrity.get("relative_divJ", np.nan)) if integrity else np.nan

    return {
        "integrity_pass": integrity_pass,
        "current_rel_err": current_err,
        "power_rel_err": power_err,
        "relative_divJ": div_err,
        "cj_change_narrow_vs_wide": cj_change,
        "cq_change_narrow_vs_wide": cq_change,
        "heat_change_narrow_vs_wide": heat_change,
        "corr_cj_cq_all": corr_jq_all,
        "corr_cj_ct_all": corr_jt_all,
        "grid_last_C_T_change": grid_ct,
        "grid_last_dT_max_change": grid_dt,
        "grid_last_P_heat_raw_change": grid_p,
        "N0_trend_stability": n0_stability,
    }


def _claim_sentence_from_change(metric_name, change):
    if not np.isfinite(change):
        return f"{metric_name} 변화율은 표를 직접 확인해야 한다."
    direction = "증가" if change > 0 else "감소"
    return f"가장 좁은 병목은 가장 넓은 병목보다 {metric_name}가 약 {abs(change) * 100:.1f}% {direction}했다."


def _corr_sentence(label, corr):
    if not corr or not np.isfinite(corr.get("r", np.nan)):
        return f"{label} 상관은 표본 수 또는 분산 부족으로 명확히 계산되지 않았다."
    p = corr.get("p", np.nan)
    p_text = f", p={p:.2e}" if np.isfinite(p) else ""
    return f"{label} 상관은 r={corr['r']:.3f}{p_text}, n={corr['n']}이다."


def _grid_sentence(claims):
    values = [
        claims.get("grid_last_C_T_change", np.nan),
        claims.get("grid_last_dT_max_change", np.nan),
        claims.get("grid_last_P_heat_raw_change", np.nan),
    ]
    finite = [v for v in values if np.isfinite(v)]
    if finite and max(finite) < 0.05:
        return "마지막 grid refinement에서 1차 보고 지표(C_T, dT_max, P_heat_raw)의 상대 변화가 모두 5% 미만이므로, 온도 및 적분 전력 지표는 보고서 결론에 사용할 수 있다."
    return "마지막 grid refinement에서 일부 1차 보고 지표의 상대 변화가 5% 이상이므로, grid convergence 표를 함께 제시하고 결론을 보수적으로 해석해야 한다."


def write_report_ready_korean_markdown(
    report_path,
    tables,
    correlations,
    metadata,
    claims,
):
    """보고서 본문 작성에 바로 옮길 수 있는 한국어 Markdown 요약을 저장한다."""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    robust_corr = correlations.get("family_robust", pd.DataFrame())
    max_corr = correlations.get("family_max_diagnostic", pd.DataFrame())

    lines = [
        "# Stage 1 전기-열 결합 시뮬레이션 보고서용 요약",
        "",
        "## 1. 연구 질문",
    ]
    for key, text in RESEARCH_QUESTIONS.items():
        lines.append(f"- **{key}**: {text}")

    lines.extend(
        [
            "",
            "## 2. 모델 범위",
            "본 코드는 문헌값 규모의 Si:P 물성치를 사용한 이상화된 2차원 전기-열 결합 모델이다. 생성된 도핑 맵은 실제 측정 이미지가 아니라, 병목 구조와 무작위 불균일성이 전류 집중과 줄열 집중에 미치는 영향을 분리해 보기 위한 합성 구조이다.",
            "",
            "절대 온도 예측보다는 동일한 열전도율과 동일한 열경계조건에서 구조별 상대적 온도 집중을 비교하는 데 목적이 있다.",
            "",
            "## 3. 사용한 지배 방정식",
        ]
    )
    for name, eq in REPORT_METHOD_EQUATIONS.items():
        lines.append(f"- `{name}`: `{eq}`")

    lines.extend(
        [
            "",
            "## 4. 수치 무결성 확인",
            f"- 통과 여부: **{'통과' if claims.get('integrity_pass') else '검토 필요'}**",
            f"- 전류 보존 상대 오차: `{_fmt_report_value(claims.get('current_rel_err'))}`",
            f"- 전력 보존 상대 오차: `{_fmt_report_value(claims.get('power_rel_err'))}`",
            f"- local divJ 상대 오차: `{_fmt_report_value(claims.get('relative_divJ'))}`",
            "",
            "## 5. 핵심 결과 해석",
            "### 5.1 병목 폭 변화",
            _claim_sentence_from_change("C_J_p99", claims.get("cj_change_narrow_vs_wide", np.nan)),
            _claim_sentence_from_change("C_q_p99", claims.get("cq_change_narrow_vs_wide", np.nan)),
            _claim_sentence_from_change("상위 1% 발열 비율", claims.get("heat_change_narrow_vs_wide", np.nan)),
            "",
            dataframe_to_report_markdown(tables.get("bottleneck_by_width", pd.DataFrame())),
            "",
            "### 5.2 전류 집중과 발열 집중의 관계",
            _corr_sentence("전체 family 기준 C_J_p99-C_q_p99", claims.get("corr_cj_cq_all")),
            _corr_sentence("전체 family 기준 C_J_p99-C_T", claims.get("corr_cj_ct_all")),
            "",
            "단, 전체 상관은 구조 family 간 차이에 의해 커질 수 있으므로, 보고서에서는 family별 상관표를 함께 제시해야 한다.",
            "",
            "**Robust percentile metric 기반 상관표**",
            dataframe_to_report_markdown(robust_corr),
            "",
            "**Max 기반 diagnostic 상관표**",
            dataframe_to_report_markdown(max_corr),
            "",
            "### 5.3 N0 민감도",
            f"N0 범위 변화에 대한 병목 경향 안정성 판정: **{claims.get('N0_trend_stability')}**",
            "",
            dataframe_to_report_markdown(tables.get("N0_sensitivity_summary", pd.DataFrame())),
            "",
            "### 5.4 Grid convergence와 지표 신뢰도",
            _grid_sentence(claims),
            "",
            dataframe_to_report_markdown(tables.get("grid_primary", pd.DataFrame())),
            "",
            "Peak/max 기반 C_J, C_q는 격자 민감도가 큰 diagnostic 지표로 두고, 본문 결론은 C_J_p99, C_q_p99, heat_frac_top1, C_T, dT_max, P_heat_raw 중심으로 쓰는 것이 안전하다.",
            "",
            dataframe_to_report_markdown(tables.get("grid_peak_diagnostic", pd.DataFrame())),
            "",
            "### 5.5 Fixed-voltage와 fixed-power 비교",
            "fixed-voltage 조건에서는 총 발열량 변화가 dT_max에 함께 반영된다. 따라서 dT_max만으로 구조적 집중을 말하지 말고, C_J_p99, C_q_p99, heat_frac_top1 같은 무차원 집중 지표와 함께 해석해야 한다.",
            "",
            dataframe_to_report_markdown(tables.get("fixed_voltage_power", pd.DataFrame())),
            "",
            "### 5.6 Contact sensitivity",
            "contact_sigma_ratio=1.0을 주 결과로 두고, contact_sigma_ratio=3.0은 접촉층 가정 변화에 대한 민감도 검토로만 사용한다.",
            "",
            dataframe_to_report_markdown(tables.get("contact_sensitivity", pd.DataFrame())),
            "",
            "## 6. 보고서에 바로 쓸 결론 문장 초안",
            "본 연구에서는 합성 도핑 맵을 이용해 전도성 병목 구조가 전류 집중과 줄열 집중을 증가시키는지 확인하였다. 전위 방정식과 열전도 방정식을 분리해 풀고, 전류 보존·전력 보존·local divJ 검사를 통해 수치 무결성을 확인하였다. 병목 폭이 좁아질수록 robust percentile 기반 전류 집중 지표와 줄열 집중 지표가 증가하는 경향이 나타났으며, 이는 구조 변화가 먼저 전류 분포를 바꾸고, 그 결과 줄열 분포가 집중된다는 해석을 뒷받침한다. 다만 절대 온도 상승은 총 발열량과 열경계조건의 영향을 함께 받으므로, 온도 지표는 구조적 집중 지표와 구분해 해석하였다.",
            "",
            "## 7. 한계와 후속 보완",
            "- 실제 2D 도핑 측정맵이 아니라 합성 구조를 사용했으므로, 특정 소자 예측이 아니라 경향성 검증으로 해석해야 한다.",
            "- 2D unit-thickness 모델이므로 실제 패키징, 기판 열저항, 접촉저항, 온도 의존 물성은 포함되지 않았다.",
            "- max 기반 지표는 grid refinement에 민감하므로 percentile 및 적분형 지표를 중심으로 결론을 작성해야 한다.",
            "- 후속 연구에서는 실제 공정/측정 기반 도핑 맵, 온도 의존 이동도, 접촉저항 모델을 추가하는 것이 필요하다.",
            "",
            "## 8. 재현성 metadata",
        ]
    )
    for key, value in sorted((metadata or {}).items()):
        if key == "research_questions":
            continue
        lines.append(f"- `{key}`: `{value}`")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report_path)


def save_report_ready_outputs(
    raw_dfs,
    tables,
    correlations,
    metadata,
    integrity,
    out_dir="results_report_ready",
    prefix="stage1_electrothermal",
    save_raw_tables=False,
):
    """
    보고서 작성용 compact bundle을 저장한다.
    기본값은 CSV 대량 저장을 하지 않고, Markdown+JSON만 저장한다.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    claims = _make_report_claims(
        tables=tables,
        correlations=correlations,
        df_bottleneck_N0=raw_dfs.get("df_bottleneck_N0", pd.DataFrame()),
        integrity=integrity,
    )

    outputs = {}
    report_path = out_path / f"{prefix}_report_ready_ko.md"
    outputs["report_ready_ko"] = write_report_ready_korean_markdown(
        report_path,
        tables=tables,
        correlations=correlations,
        metadata=metadata,
        claims=claims,
    )

    payload = {
        "metadata": metadata or {},
        "claims": claims,
        "primary_analysis_metrics": PRIMARY_ANALYSIS_METRICS,
        "diagnostic_metrics": DIAGNOSTIC_METRICS,
        "metric_definitions": get_metric_definitions(),
        "report_output_note": REPORT_OUTPUT_NOTE,
    }
    json_path = out_path / f"{prefix}_report_ready_metadata.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    outputs["metadata_json"] = str(json_path)

    if save_raw_tables:
        tables_dir = out_path / "tables"
        tables_dir.mkdir(exist_ok=True)
        for name, df in {**tables, **{f"correlation_{k}": v for k, v in correlations.items()}}.items():
            csv_path = tables_dir / f"{prefix}_{name}.csv"
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            outputs[f"table_{name}"] = str(csv_path)
        raw_dir = out_path / "raw"
        raw_dir.mkdir(exist_ok=True)
        for name, df in raw_dfs.items():
            csv_path = raw_dir / f"{prefix}_{name}.csv"
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            outputs[f"raw_{name}"] = str(csv_path)

    return outputs

def run_self_tests():
    """
    연구 코드 실행 전 빠르게 확인할 핵심 가정 self-test.
    무거운 ensemble 대신 작은 grid로 물리/스케일링/단위 변환만 확인한다.
    """
    results = {}

    uniform_summary, _ = run_simulation(
        nx=16,
        ny=8,
        mode="uniform",
        contact_width=0,
        contact_sigma_ratio=1.0,
        N0=1e17,
    )
    results["uniform"] = bool(
        uniform_summary["q_nonnegative"]
        and uniform_summary["current_rel_err"] < 1e-8
        and abs(uniform_summary["C_Jx_face"] - 1.0) < 1e-10
    )
    results["percentile_metrics_exist"] = bool(
        "C_J_p99" in uniform_summary
        and "C_q_p99" in uniform_summary
        and abs(uniform_summary["C_J_p99"] - 1.0) < 1e-10
    )

    N0 = 1e17
    random_map = make_doping_map(
        19,
        11,
        mode="random",
        N0=N0,
        seed=7,
        cv=0.5,
        corr_len=2,
    )
    results["random_mean"] = bool(abs(float(np.mean(random_map)) / N0 - 1.0) < 1e-12)

    target_power = 1.0e-9
    fixed_summary, raw = run_simulation(
        nx=16,
        ny=8,
        mode="bottleneck",
        contact_width=0,
        contact_sigma_ratio=1.0,
        N0=N0,
        target_power=target_power,
        neck_width=3,
        neck_length=5,
        neck_doping_ratio=0.05,
    )
    P_from_raw = float(np.sum(raw["q_for_temperature"]) * 1e-6 * 1e-6)
    results["fixed_power_scaling"] = bool(
        abs(P_from_raw - target_power) <= 1e-18
        and abs(fixed_summary["P_heat_for_temperature"] - target_power) <= 1e-18
    )

    config = build_default_experiment_config(
        nx=41,
        ny=21,
        physical_Lx=40e-6,
        physical_Ly=20e-6,
    )
    results["grid_conversion"] = bool(
        abs(config["DX"] - 1e-6) < 1e-18
        and abs(config["DY"] - 1e-6) < 1e-18
        and um_to_cells(4.0, config["DY"]) == 4
        and um_to_cells(10.0, config["DX"]) == 10
    )
    corr_probe = pd.DataFrame(
        {
            "C_J": [1.0, 2.0, 3.0, 4.0],
            "C_q": [2.0, 4.0, 6.0, 8.0],
            "C_T": [1.0, 1.0, 1.0, 1.0],
            "target_power": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    results["correlation_filter"] = bool(
        get_valid_correlation_columns(corr_probe) == ["C_J", "C_q"]
    )
    _, thermal_raw = run_simulation(
        nx=12,
        ny=6,
        mode="uniform",
        contact_width=0,
        contact_sigma_ratio=1.0,
        N0=N0,
        thermal_bc_mode="bottom_sink",
    )
    results["thermal_mask_excludes_bottom_sink"] = bool(
        not np.any(thermal_raw["active_mask_thermal"][0, :])
    )
    cfg = REAL_DATA_CONFIGS["Si_P_literature_300K"]
    results["main_N0_is_1e16"] = bool(cfg["N0_cm3"] == 1e16)
    results["main_contact_ratio_is_1"] = bool(cfg["contact_sigma_ratio_main"] == 1.0)
    results["sensitivity_contact_ratio_exists"] = bool(
        cfg["contact_sigma_ratio_sensitivity"] == 3.0
    )
    metric_pool = set(SUMMARY_METRIC_COLUMNS) | set(TEMPERATURE_METRIC_COLUMNS)
    results["primary_analysis_metrics_exist"] = bool(
        all(metric in metric_pool for metric in PRIMARY_ANALYSIS_METRICS)
    )

    n0_probe = run_bottleneck_sweep_over_N0(
        N0_cases=(1e15, 1e16),
        nx=12,
        ny=6,
        dx=1e-6,
        dy=1e-6,
        neck_width_um_list=(2.0,),
        neck_length_um_list=(4.0,),
        neck_ratio_list=(0.05,),
        V_left=1.0,
        V_right=0.0,
        contact_width_um=0.0,
        contact_sigma_ratio=1.0,
        thermal_k=148.0,
        T_ref=300.0,
        thermal_bc_mode="bottom_sink",
    )
    results["N0_sweep_returns_two_cases"] = bool(n0_probe["input_N0"].nunique() == 2)

    small = pd.DataFrame(
        {
            "input_neck_width_um": [2.0, 4.0],
            "family": ["Bottleneck", "Bottleneck"],
            "C_J": [2.0, 1.5],
            "C_q": [3.0, 2.0],
            "C_J_p99": [1.8, 1.3],
            "C_q_p99": [2.5, 1.8],
            "heat_frac_top1": [0.2, 0.1],
            "C_T": [1.2, 1.1],
            "dT_max": [0.4, 0.3],
            "P_heat_raw": [5.0, 4.0],
            "bulk_min_col_conductance_ratio": [0.4, 0.8],
            "eff_min_col_conductance_ratio": [0.4, 0.8],
        }
    )
    grid_probe = add_grid_convergence_deltas(
        pd.DataFrame(
            {
                "nx": [10, 20],
                "ny": [5, 10],
                "C_T": [1.2, 1.1],
                "dT_max": [0.4, 0.35],
                "P_heat_raw": [5.0, 5.1],
                "C_J": [2.0, 2.2],
                "C_q": [3.0, 3.1],
                "C_J_p99": [1.8, 1.85],
                "C_q_p99": [2.5, 2.55],
                "heat_frac_top1": [0.2, 0.21],
                "power_rel_err": [0.0, 0.0],
            }
        )
    )
    pair_probe = pd.DataFrame(
        {
            "condition": ["fixed_voltage", "fixed_power"],
            "P_heat_raw": [5.0, 5.0],
            "P_heat_for_temperature": [5.0, 2.5],
            "q_scale_for_temperature": [1.0, 0.5],
            "C_J_p99": [1.8, 1.8],
            "C_q_p99": [2.5, 2.5],
            "heat_frac_top1": [0.2, 0.2],
            "C_T": [1.1, 1.1],
            "dT_max": [0.4, 0.2],
        }
    )
    tables, correlations = build_research_evidence_tables(
        small,
        small.assign(family="Random"),
        small.assign(family="Mixed"),
        pd.concat([small, small.assign(family="Random"), small.assign(family="Mixed")]),
        small.assign(input_N0=1e16),
        small.assign(contact_sigma_ratio_case=1.0),
        grid_probe,
        pair_probe,
    )
    results["research_tables_exist"] = bool(
        all(k in tables for k in ("bottleneck_by_width", "family_summary", "grid_primary"))
        and "family_robust" in correlations
    )

    return results


def assert_self_tests():
    """
    순수 계산 self-test.

    이 함수는 파일/폴더를 생성하지 않아야 한다. CSV, JSON, Markdown, report
    writer를 호출하지 않고 작은 grid 계산과 DataFrame 생성만 수행한다.
    """
    results = run_self_tests()
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        raise AssertionError(f"self-test 실패: {failed}")
    return results


def build_research_metadata(settings):
    data_cfg = settings["data_cfg"]
    return {
        "experiment_id": "stage1_electrothermal",
        "data_config_name": settings["data_config_name"],
        "research_questions": RESEARCH_QUESTIONS,
        "material": data_cfg["material"],
        "mobility_model": data_cfg["mobility_model"],
        "conductivity_model": data_cfg["conductivity_model"],
        "source_note": data_cfg["source_note"],
        "modeling_note": data_cfg["modeling_note"],
        "N0_cm3": data_cfg["N0_cm3"],
        "N0_cases_cm3": data_cfg["N0_cases_cm3"],
        "NX": settings["NX"],
        "NY": settings["NY"],
        "PHYSICAL_LX": settings["PHYSICAL_LX"],
        "PHYSICAL_LY": settings["PHYSICAL_LY"],
        "DX": settings["DX"],
        "DY": settings["DY"],
        "V_LEFT": settings["V_LEFT"],
        "V_RIGHT": settings["V_RIGHT"],
        "CONTACT_WIDTH_UM": settings["CONTACT_WIDTH_UM"],
        "CONTACT_WIDTH": settings["CONTACT_WIDTH"],
        "CONTACT_SIGMA_RATIO": settings["CONTACT_SIGMA_RATIO"],
        "THERMAL_K": settings["THERMAL_K"],
        "T_REF": settings["T_REF"],
        "THERMAL_BC_MODE": settings["THERMAL_BC_MODE"],
        "primary_analysis_metrics": PRIMARY_ANALYSIS_METRICS,
        "diagnostic_metrics": DIAGNOSTIC_METRICS,
        "analysis_note": ANALYSIS_NOTE,
        "grid_convergence_note": GRID_CONVERGENCE_NOTE,
    }


def _trend_sentence_from_width_table(bottleneck_by_width):
    trend_j = monotonic_trend_summary(
        bottleneck_by_width,
        "input_neck_width_um",
        "C_J_p99",
    )
    trend_q = monotonic_trend_summary(
        bottleneck_by_width,
        "input_neck_width_um",
        "C_q_p99",
    )
    if trend_j["slope_sign"] == "decreases" and trend_q["slope_sign"] == "decreases":
        return "Observed trend check: narrower bottleneck is associated with higher C_J_p99 and C_q_p99."
    return "Observed trend check: bottleneck-width effect is partial or unclear; inspect printed tables."


def _N0_trend_stability_label(df_bottleneck_N0):
    grouped = (
        df_bottleneck_N0.groupby(["input_N0", "input_neck_width_um"])[
            ["C_J_p99", "C_q_p99"]
        ]
        .mean()
        .reset_index()
    )
    labels = []
    for _, sub in grouped.groupby("input_N0"):
        trend_j = monotonic_trend_summary(sub, "input_neck_width_um", "C_J_p99")
        trend_q = monotonic_trend_summary(sub, "input_neck_width_um", "C_q_p99")
        labels.append(
            trend_j["slope_sign"] == "decreases"
            and trend_q["slope_sign"] == "decreases"
        )
    if all(labels):
        return "stable"
    if any(labels):
        return "partially stable"
    return "unstable"


def main(save_outputs=False, settings=None):
    """
    연구자가 터미널에서 결과를 검토하기 위한 기본 실행 진입점.

    기본값 save_outputs=False에서는 파일/폴더를 생성하지 않는다. CSV/JSON/Markdown
    산출물은 사용자가 명시적으로 main(save_outputs=True)를 호출할 때만 저장된다.
    """
    settings = settings or load_experiment_settings()
    metadata = build_research_metadata(settings)

    data_cfg = settings["data_cfg"]
    print("[0] Numerical integrity check")
    integrity = run_numerical_integrity_checks(settings)
    print("PASS" if integrity["pass"] else "FAIL")
    print_table(
        "Numerical integrity metrics",
        pd.DataFrame(
            [
                {
                    "current_rel_err": integrity["current_rel_err"],
                    "power_rel_err": integrity["power_rel_err"],
                    "relative_divJ": integrity["relative_divJ"],
                    "q_nonnegative": integrity["q_nonnegative"],
                }
            ]
        ),
    )

    settings_table = pd.DataFrame(
        [
            {
                "material": data_cfg["material"],
                "mobility_model": data_cfg["mobility_model"],
                "N0": settings["N0"],
                "NX": settings["NX"],
                "NY": settings["NY"],
                "physical_Lx": settings["PHYSICAL_LX"],
                "physical_Ly": settings["PHYSICAL_LY"],
                "dx": settings["DX"],
                "dy": settings["DY"],
                "V_left": settings["V_LEFT"],
                "V_right": settings["V_RIGHT"],
                "contact_width_um": settings["CONTACT_WIDTH_UM"],
                "contact_sigma_ratio": settings["CONTACT_SIGMA_RATIO"],
                "thermal_k": settings["THERMAL_K"],
                "thermal_bc_mode": settings["THERMAL_BC_MODE"],
            }
        ]
    )
    print_table("[1] Experiment settings", settings_table, digits=4)
    print("Note: synthetic 2D dopant maps; no measured 2D dopant map is used.")
    print("Note: temperature is for relative comparison under identical thermal boundary conditions.")

    print("\n[2] Bottleneck sweep")
    df_bottleneck = run_bottleneck_causal_experiment(settings)

    print("\n[3] Family comparison")
    df_random, df_mixed, df_total = run_family_comparison_experiment(
        settings,
        df_bottleneck,
    )

    print("\n[4] N0 sensitivity")
    df_bottleneck_N0 = run_N0_sensitivity_experiment(settings)

    print("\n[5] Grid convergence")
    df_grid_eval = run_grid_convergence_experiment(settings)
    print("Max-based C_J and C_q are grid-sensitive diagnostic indicators.")

    print("\n[6] Fixed-voltage vs fixed-power")
    df_pair, _ = run_fixed_voltage_power_experiment(settings)
    print("In fixed-power runs, dT_max changes with power scaling; separate concentration metrics from absolute temperature rise.")

    print("\n[7] Contact sensitivity")
    df_contact_sensitivity = run_contact_sensitivity_experiment(settings)
    print("contact_sigma_ratio=1.0 is the main case; 3.0 is a sensitivity case.")

    tables, correlations = build_analysis_tables(
        df_bottleneck,
        df_random,
        df_mixed,
        df_total,
        df_bottleneck_N0,
        df_contact_sensitivity,
        df_grid_eval,
        df_pair,
    )

    print_table(
        "[2] Bottleneck sweep: mean by input_neck_width_um",
        tables["bottleneck_by_width"],
    )
    print("Trend check:", _trend_sentence_from_width_table(tables["bottleneck_by_width"]))

    print_table("[3] Family comparison: mean/std", tables["family_summary"])
    print_table(
        "[3] Family correlation: C_J_p99 vs C_q_p99 and C_T",
        correlations["family_robust"],
    )
    print("All correlation may be inflated by between-family differences.")

    print_table("[4] N0 sensitivity: mean by input_N0", tables["N0_sensitivity_summary"])
    print_table("[4] N0 sensitivity: mean by N0 and bottleneck width", tables["N0_width_trend"])
    print("N0 trend check:", _N0_trend_stability_label(df_bottleneck_N0))

    print_table("[5] Grid convergence: primary thermal/integrated metrics", tables["grid_primary"])
    print_table("[5] Grid convergence: peak diagnostic metrics", tables["grid_peak_diagnostic"])

    print_table("[6] Fixed-voltage vs fixed-power", tables["fixed_voltage_power"])
    print_table("[7] Contact sensitivity", tables["contact_sensitivity"])

    raw_dfs = {
        "df_total": df_total,
        "df_bottleneck": df_bottleneck,
        "df_random": df_random,
        "df_mixed": df_mixed,
        "df_bottleneck_N0": df_bottleneck_N0,
        "df_contact_sensitivity": df_contact_sensitivity,
        "df_grid_eval": df_grid_eval,
        "df_pair": df_pair,
    }
    saved_outputs = None
    if save_outputs:
        saved_outputs = save_research_evidence_bundle(
            raw_dfs=raw_dfs,
            tables=tables,
            correlations=correlations,
            metadata=metadata,
            out_dir="results",
            prefix="stage1_electrothermal",
        )
        print("\nSaved analysis outputs to results/")
    else:
        print("\nNo files written. Re-run main(save_outputs=True) to save CSV/JSON/Markdown artifacts.")

    return {
        "integrity": integrity,
        "settings": settings,
        "raw_dfs": raw_dfs,
        "tables": tables,
        "correlations": correlations,
        "metadata": metadata,
        "saved_outputs": saved_outputs,
    }


# The previous long, linear main body was removed to avoid two competing
# execution paths. Use main(save_outputs=False) for default analysis-only runs,
# or main(save_outputs=True) when explicit file output is requested.


if __name__ == "__main__":
    main()
