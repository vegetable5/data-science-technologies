import requests
import json
import math as mt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---- 1. Parsing ----

def parse_npm_releases(package_name, year_start, year_end):
    url = f'https://registry.npmjs.org/{package_name}'
    response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15)
    print('HTTP status:', response.status_code)

    times = json.loads(response.text).get('time', {})

    monthly = {}
    for ver, date_str in times.items():
        if ver in ('created', 'modified'):
            continue
        try:
            year  = int(date_str[:4])
            month = int(date_str[5:7])
            if year_start <= year <= year_end:
                key = (year, month)
                monthly[key] = monthly.get(key, 0) + 1
        except (ValueError, IndexError):
            continue

    records = []
    for year in range(year_start, year_end + 1):
        for month in range(1, 13):
            records.append({'Year': year, 'Month': month,
                            'ReleaseCount': monthly.get((year, month), 0)})

    df = pd.DataFrame(records)
    print('Total releases:', df['ReleaseCount'].sum(), ' | records:', len(df))
    return df


# ---- 2. Anomaly injection ----

def inject_anomalies(S, n_av_pct=7, Q_av=4.0):
    """Inject anomalies: n_av_pct% of samples with magnitude Q_av * scv."""
    S_av = S.copy()
    n    = len(S_av)
    n_av = int((n * n_av_pct) / 100)
    scv  = mt.sqrt(np.var(S_av))
    idx  = np.random.choice(n, size=n_av, replace=False)
    noise = np.random.normal(0, Q_av * scv, n_av)
    S_av[idx] += noise
    print(f'Anomalies injected: {n_av} ({n_av_pct}%), Q={Q_av}, scv_noise={Q_av*scv:.2f}')
    return S_av, idx


# ---- 3. Anomaly removal: sliding window median ----

def sliding_window_av_detect(S0, n_wind):
    """Replace each window's last value with median — teacher's sliding_wind algorithm."""
    n      = len(S0)
    j_wind = mt.ceil(n - n_wind) + 1
    midi   = np.zeros(n)
    wind   = np.zeros(n_wind)

    for j in range(j_wind):
        for i in range(n_wind):
            wind[i] = S0[j + i]
        midi[j + n_wind - 1] = np.median(wind)

    S_clean = np.zeros(n)
    for j in range(n):
        S_clean[j] = midi[j]
    for j in range(n_wind):      
        S_clean[j] = S0[j]
    return S_clean


# ---- 4. LSM ----

def MNK_polynomial(S0, degree=2):
    n   = len(S0)
    Yin = np.zeros((n, 1))
    F   = np.ones((n, degree + 1))
    for i in range(n):
        Yin[i, 0] = float(S0[i])
        for d in range(1, degree + 1):
            F[i, d] = float(i ** d)
    FT   = F.T
    C    = np.linalg.inv(FT.dot(F)).dot(FT).dot(Yin)
    Yout = F.dot(C)
    print('LSM C =', C.flatten().round(6))
    return Yout, C


def compute_r2(S, Yout_col):
    n      = len(S)
    num    = sum((S[i] - Yout_col[i]) ** 2 for i in range(n))
    mean_s = sum(S) / n
    den    = sum((S[i] - mean_s) ** 2 for i in range(n))
    return 1.0 - num / den


def optimize_degree(S, max_degree=5):
    """Choose polynomial degree: stop when R2 gain < 0.01."""
    best_deg, best_r2 = 2, -np.inf
    print('--- Degree optimization ---')
    for deg in range(1, max_degree + 1):
        Yout, _ = MNK_polynomial(S, degree=deg)
        r2 = compute_r2(S, Yout[:, 0])
        print(f'  deg={deg}  R2={r2:.6f}')
        if r2 - best_r2 > 0.01:
            best_r2, best_deg = r2, deg
    print(f'Selected degree: {best_deg}  R2={best_r2:.6f}')
    return best_deg


# ---- 5. LSM extrapolation ----

def MNK_extrapol(S0, degree, koef):
    """Fit poly on S0, extrapolate koef steps ahead (teacher's MNK_Extrapol)."""
    n   = len(S0)
    Yin = np.zeros((n, 1))
    F   = np.ones((n, degree + 1))
    for i in range(n):
        Yin[i, 0] = float(S0[i])
        for d in range(1, degree + 1):
            F[i, d] = float(i ** d)
    FT = F.T
    C  = np.linalg.inv(FT.dot(F)).dot(FT).dot(Yin)

    Yout_extrapol = np.zeros((n + koef, 1))
    for i in range(n + koef):
        val = C[0, 0]
        for d in range(1, degree + 1):
            val += C[d, 0] * (i ** d)
        Yout_extrapol[i, 0] = val
    return Yout_extrapol


# ---- 6. Alpha-Beta filter ----

def ABF(S0):
    """Alpha-beta filter with time-varying coefficients (anti-divergence)."""
    n      = len(S0)
    Yin    = np.zeros((n, 1))
    YoutAB = np.zeros((n, 1))
    T0     = 1

    for i in range(n):
        Yin[i, 0] = float(S0[i])

    # initial values
    Yspeed_retro = (Yin[1, 0] - Yin[0, 0]) / T0
    Yextra       = Yin[0, 0] + Yspeed_retro
    alfa         = 2 * (2 * 1 - 1) / (1 * (1 + 1))
    beta         = (6 / 1) * (1 + 1)
    YoutAB[0, 0] = Yin[0, 0] + alfa * (Yin[0, 0])

    for i in range(1, n):
        YoutAB[i, 0]  = Yextra + alfa * (Yin[i, 0] - Yextra)
        Yspeed        = Yspeed_retro + (beta / T0) * (Yin[i, 0] - Yextra)
        Yspeed_retro  = Yspeed
        Yextra        = YoutAB[i, 0] + Yspeed_retro
        alfa          = (2 * (2 * i - 1)) / (i * (i + 1))   # decreasing → no divergence
        beta          = 6 / (i * (i + 1))
    return YoutAB


# ---- 7. Alpha-Beta-Gamma filter ----

def ABGF(S0):
    """Alpha-beta-gamma filter — used when process has acceleration (R2 < threshold)."""
    n       = len(S0)
    Yin     = np.zeros((n, 1))
    YoutABG = np.zeros((n, 1))
    T0      = 1

    for i in range(n):
        Yin[i, 0] = float(S0[i])

    # initial values
    Yspeed_retro = (Yin[1, 0] - Yin[0, 0]) / T0
    Yacc_retro   = 0.0
    Yextra       = Yin[0, 0] + Yspeed_retro
    YoutABG[0, 0] = Yin[0, 0]

    for i in range(1, n):
        alfa  = (3 * i * i + 3 * i + 2) / ((i + 1) * (i + 2) * (i + 3) / 6 * 6)
        alfa  = min(alfa, 0.9)                          
        beta  = 6 * (2 * i + 1) / ((i + 1) * (i + 2) * (i + 3) / 6 * 6)
        beta  = min(beta, 0.9)
        gamma = 6 / ((i + 1) * (i + 2) * (i + 3) / 6 * 6)
        gamma = min(gamma, 0.3)

        innov         = Yin[i, 0] - Yextra
        YoutABG[i, 0] = Yextra + alfa * innov
        Yspeed        = Yspeed_retro + Yacc_retro * T0 + (beta / T0) * innov
        Yacc_retro    = Yacc_retro + (gamma / (T0 * T0)) * innov
        Yspeed_retro  = Yspeed
        Yextra        = YoutABG[i, 0] + Yspeed_retro * T0 + 0.5 * Yacc_retro * T0 * T0

    return YoutABG


# ---- 8. Statistical characteristics ----

def stat_characteristics(S, Yout_col, label):
    n         = len(S)
    residuals = np.array([S[i] - Yout_col[i] for i in range(n)])
    m_y   = np.mean(residuals)
    D_y   = np.var(residuals, ddof=1)
    scv_y = mt.sqrt(D_y)
    R2    = compute_r2(S, Yout_col)

    print(f'--- {label} ---')
    print('m_y =', round(m_y,   4))
    print('D_y =', round(D_y,   4))
    print('scv =', round(scv_y, 4))
    print('R2  =', round(R2,    6))
    print('------------------------------')

    plt.figure(figsize=(7, 4))
    plt.hist(residuals, bins=15, facecolor='blue', alpha=0.5)
    plt.title('Residuals histogram: ' + label)
    plt.xlabel('Residual')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

    return m_y, D_y, scv_y, R2, residuals


# ---- 9. Plots ----

def plot_lsm(S_av, S_clean, Yout_obs, Yout_extrapol, n, title):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(S_av,           label='With anomalies', color='gray',   alpha=0.5)
    ax.plot(S_clean,        label='Cleaned',        color='blue',   alpha=0.8)
    ax.plot(Yout_obs[:, 0], label='LSM trend',      color='orange', linewidth=2)
    ax.set_title(title + ' — LSM smoothing')
    ax.set_xlabel('Month index')
    ax.set_ylabel('Release count')
    ax.legend()
    ax.grid(True)

    ax = axes[1]
    x_all = np.arange(len(Yout_extrapol))
    ax.plot(np.arange(n), S_clean,             label='Cleaned data',   color='blue',   alpha=0.8)
    ax.plot(x_all,        Yout_extrapol[:, 0], label='LSM + forecast', color='red',    linewidth=2, linestyle='--')
    ax.axvline(x=n - 1, color='black', linestyle=':', linewidth=1, label='Forecast start')
    ax.set_title(title + ' — Extrapolation +50%')
    ax.set_xlabel('Month index')
    ax.set_ylabel('Release count')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.show()


def plot_abf(S_av, S_clean, YoutAB, title):
    plt.figure(figsize=(11, 5))
    plt.plot(S_av,         label='With anomalies',    color='gray',  alpha=0.5)
    plt.plot(S_clean,      label='Cleaned',           color='blue',  alpha=0.8)
    plt.plot(YoutAB[:, 0], label='Alpha-Beta filter', color='green', linewidth=2)
    plt.title(title + ' — Alpha-Beta filter')
    plt.xlabel('Month index')
    plt.ylabel('Release count')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ---- Main ----

if __name__ == '__main__':

    np.random.seed(42)  

    PACKAGE   = 'react'
    YEAR_FROM = 2015
    YEAR_TO   = 2025

    # 1. parse
    df     = parse_npm_releases(PACKAGE, YEAR_FROM, YEAR_TO)
    S_real = df['ReleaseCount'].values.astype(float)
    n      = len(S_real)

    # 2. inject anomalies
    S_av, av_idx = inject_anomalies(S_real, n_av_pct=7, Q_av=4.0)

    # 3. remove anomalies
    n_wind  = 5
    S_clean = sliding_window_av_detect(S_av, n_wind)
    print(f'Anomaly removal: sliding window median, n_wind={n_wind}')

    # GROUP 1
    print('\n========== GROUP 1: LSM ==========')

    # quality assessment: choose best polynomial degree
    best_deg = optimize_degree(S_clean, max_degree=5)

    # fit + stat characteristics
    Yout, C = MNK_polynomial(S_clean, degree=best_deg)
    m_y, D_y, scv_y, R2, residuals = stat_characteristics(
        S_clean, Yout[:, 0], f'LSM deg={best_deg}')

    extrapol_deg  = 2
    koef          = mt.ceil(n * 0.5)
    Yout_extrapol = MNK_extrapol(S_clean, extrapol_deg, koef)
    plot_lsm(S_av, S_clean, Yout, Yout_extrapol, n,
             f'npm {PACKAGE} {YEAR_FROM}-{YEAR_TO}')

    print(f'Extrapolation interval: +{koef} months (deg={extrapol_deg})')
    print(f'Forecast at t={n + koef - 1}: {Yout_extrapol[-1, 0]:.2f} releases')

    # GROUP 2
    print('\n========== GROUP 2: Kalman Filter ==========')

    R2_THRESHOLD = 0.80
    Yout_q, _ = MNK_polynomial(S_clean, degree=2)
    R2_clean  = compute_r2(S_clean, Yout_q[:, 0])
    print(f'R2 on cleaned data (deg=2): {R2_clean:.6f}  threshold={R2_THRESHOLD}')

    if R2_clean >= R2_THRESHOLD:
        print('Selected filter: Alpha-Beta (linear motion model sufficient)')
        Yout_f    = ABF(S_clean)
        filter_label = 'Alpha-Beta filter'
    else:
        print('Selected filter: Alpha-Beta-Gamma (acceleration component detected)')
        Yout_f    = ABGF(S_clean)
        filter_label = 'Alpha-Beta-Gamma filter'

    m_f, D_f, scv_f, R2_f, res_f = stat_characteristics(
        S_clean, Yout_f[:, 0], filter_label)

    plot_abf(S_av, S_clean, Yout_f,
             f'npm {PACKAGE} {YEAR_FROM}-{YEAR_TO}')

    # Summary
    print('\n========== Summary ==========')
    print(f'Package  : {PACKAGE}  |  Period: {YEAR_FROM}-{YEAR_TO}  |  n={n}')
    print(f'Anomalies: {len(av_idx)} injected ({len(av_idx)*100//n}%), removed by sliding window median')
    print(f'G1 LSM   : deg={best_deg}  R2={R2:.6f}  scv={scv_y:.4f}')
    print(f'G2 {filter_label}: R2={R2_f:.6f}  scv={scv_f:.4f}')