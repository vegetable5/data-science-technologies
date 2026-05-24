import requests
import json
import pandas as pd
import numpy as np
import math as mt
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


# ---- 2. Save ----

def save_data(df, csv_file, json_file):
    df.to_csv(csv_file, index=False)
    df.to_json(json_file, orient='records', indent=2)
    print('Saved:', csv_file, '|', json_file)
    return


# ---- 3. LSM trend ----

def MNK_polynomial(S, degree=2):
    n = len(S)
    Yin = np.zeros((n, 1))
    F   = np.ones((n, degree + 1))
    for i in range(n):
        Yin[i, 0] = float(S[i])
        for d in range(1, degree + 1):
            F[i, d] = float(i ** d)
    FT   = F.T
    C    = np.linalg.inv(FT.dot(F)).dot(FT).dot(Yin)
    Yout = F.dot(C)
    print('LSM C =', C.flatten().round(4))
    return Yout


def plot_trend(S, Yout, title):
    plt.figure(figsize=(11, 5))
    plt.plot(S,         label='Real data',       color='blue',   alpha=0.7)
    plt.plot(Yout[:,0], label='LSM trend deg=2', color='orange', linewidth=2)
    plt.title(title)
    plt.xlabel('Month index')
    plt.ylabel('Release count')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    return


# ---- 4. Statistical characteristics ----

def stat_characteristics(S, Yout, label):
    n         = len(S)
    residuals = np.array([S[i] - Yout[i, 0] for i in range(n)])

    m_y   = np.mean(residuals)
    D_y   = np.var(residuals, ddof=1)
    scv_y = mt.sqrt(D_y)
    ss_res = np.sum((np.array(S) - Yout[:, 0]) ** 2)
    ss_tot = np.sum((np.array(S) - np.mean(S)) ** 2)
    R2    = 1.0 - ss_res / ss_tot

    print('---', label, '---')
    print('m_y  =', round(m_y,   4))
    print('D_y  =', round(D_y,   4))
    print('scv  =', round(scv_y, 4))
    print('R2   =', round(R2,    6))
    print('------------------------------')

    plt.figure(figsize=(7, 4))
    plt.hist(residuals, bins=15, facecolor='blue', alpha=0.5)
    plt.title('Histogram: ' + label)
    plt.xlabel('Residual')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

    return m_y, D_y, scv_y, R2, residuals


# ---- 5. Additive model + verification ----

def synthesize_model(n, trend_values, m_y, scv_y):
    noise   = np.random.normal(m_y, scv_y, n)
    Y_model = trend_values + noise
    return Y_model


def verify_model(S_real, Y_model, m_y_real, scv_real):
    Yout_m = MNK_polynomial(Y_model, degree=2)
    m_m, _, scv_m, _, _ = stat_characteristics(Y_model, Yout_m, 'Synthetic model')

    print('=== Verification ===')
    print('Real:      m_y =', round(m_y_real, 4), ' scv =', round(scv_real, 4))
    print('Synthetic: m_y =', round(m_m,      4), ' scv =', round(scv_m,    4))
    print('Delta:     dm  =', round(abs(m_y_real - m_m),    4),
          ' dscv =', round(abs(scv_real - scv_m), 4))
    print('====================')

    plt.figure(figsize=(11, 5))
    plt.plot(S_real,  label='Real data',       color='blue',  alpha=0.7)
    plt.plot(Y_model, label='Synthetic model', color='green', alpha=0.7, linestyle='--')
    plt.title('Real vs Synthetic (verification)')
    plt.xlabel('Month index')
    plt.ylabel('Release count')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    return


# ---- Main ----

if __name__ == '__main__':

    PACKAGE   = 'react'
    YEAR_FROM = 2015
    YEAR_TO   = 2025
    CSV_FILE  = 'npm_react_releases.csv'
    JSON_FILE = 'npm_react_releases.json'

    # 1. parse
    df = parse_npm_releases(PACKAGE, YEAR_FROM, YEAR_TO)
    print(df.head(12))

    # 2. save
    save_data(df, CSV_FILE, JSON_FILE)

    S_real = df['ReleaseCount'].values.astype(float)
    n      = len(S_real)

    # 3. trend
    Yout = MNK_polynomial(S_real, degree=2)
    plot_trend(S_real, Yout, f'npm {PACKAGE} - monthly releases {YEAR_FROM}-{YEAR_TO}')

    # 4. stat characteristics
    m_y, D_y, scv_y, R2, residuals = stat_characteristics(S_real, Yout, f'npm {PACKAGE}')

    # 5. synthesis + verification
    Y_model = synthesize_model(n, Yout[:, 0], m_y, scv_y)
    verify_model(S_real, Y_model, m_y, scv_y)

    # 6. summary
    print('Source  :', f'https://registry.npmjs.org/{PACKAGE}')
    print('Period  :', YEAR_FROM, '-', YEAR_TO, '|', n, 'records')
    print('Releases:', int(S_real.sum()))
    print('R2      :', round(R2, 6))
    print('Trend   : quadratic polynomial')
    print('Noise   : Normal  m =', round(m_y, 4), ' scv =', round(scv_y, 4))