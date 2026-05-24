import os
import pandas as pd

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'servers_v7.xlsx')

COLS = [
    'Name',
    'VRAM_GB', 'FP16_TFLOPS', 'MEM_BW_TBs',
    'PRICE_USD', 'POWER_W', 'USD_per_TFLOPS',
    'SYS_RAM_GB', 'RACK_UNITS_PER_GPU', 'INTERCONNECT_LATENCY_NS',
    'WARRANTY_M', 'DELIVERY_D', 'NOISE_DB', 'SERVICE_RESPONSE_H', 'COOLING_KW',
]

EXTREMUMS = [
    '',
    'max', 'max', 'max',
    'min', 'min', 'min',
    'max', 'min', 'min',
    'max', 'min', 'min', 'min', 'min',
]

GROUPS = [
    '',
    'G1_Performance', 'G1_Performance', 'G1_Performance',
    'G2_Economy', 'G2_Economy', 'G2_Economy',
    'G3_Infrastructure', 'G3_Infrastructure', 'G3_Infrastructure',
    'G4_Operational', 'G4_Operational', 'G4_Operational',
    'G4_Operational', 'G4_Operational',
]

assert len(COLS) == 15 and len(EXTREMUMS) == 15 and len(GROUPS) == 15
n_max = sum(1 for e in EXTREMUMS if e == 'max')
n_min = sum(1 for e in EXTREMUMS if e == 'min')
assert n_max == 5 and n_min == 9

SERVERS = [
    ('NVIDIA DGX H100',                  640, 7900, 24.0, 450000, 10200, 56.96, 2048, 1.000,  300, 36, 45, 68,  4, 12.0),
    ('Supermicro AS-8125GS-TNHR (H200)', 1128, 8000, 29.0, 520000, 10500, 65.00, 3072, 1.000,  280, 36, 60, 72,  6, 12.5),
    ('Dell PowerEdge XE9680 (H100)',     640, 7900, 24.0, 430000, 10000, 54.43, 2048, 0.875,  310, 36, 35, 70,  4, 11.8),
    ('HPE Cray XD670 (H100)',            640, 7900, 24.0, 445000, 10300, 56.33, 2048, 1.000,  305, 36, 50, 69,  4, 12.2),
    ('Lambda Hyperplane A100',           640, 2496, 16.0, 220000,  6500, 88.14, 2048, 1.000,  450, 24, 21, 65,  8,  7.5),
    ('Gigabyte G593-SD0 (H100)',         640, 7900, 24.0, 410000, 10400, 51.90, 2048, 0.625,  315, 36, 40, 74,  8, 12.3),
    ('ASUS ESC N8-E11 (H100)',           640, 7900, 24.0, 420000, 10100, 53.16, 2048, 0.875,  300, 36, 42, 73,  8, 12.0),
    ('Inspur NF5688M7 (A100)',           640, 2496, 16.0, 210000,  6700, 84.13, 1536, 1.000,  470, 24, 30, 67, 12,  7.8),
    ('Custom L40S 8x build',             384, 3640,  6.4, 180000,  2800, 49.45, 1024, 0.500, 2500, 24, 14, 62, 24,  3.4),
    ('Custom A6000 Ada 8x build',        384, 1456,  7.7, 140000,  2400, 96.15, 1024, 0.500, 3000, 24, 10, 60, 24,  2.9),
    ('SuperMicro SYS-521GE (L40S)',      384, 3640,  6.4, 190000,  2900, 52.20, 1024, 0.500, 2400, 36, 18, 64, 12,  3.5),
    ('Dell R760xa 4x H100 PCIe',         320, 3000, 10.0, 240000,  5200, 80.00, 1024, 1.000,  900, 36, 28, 66,  8,  6.1),
    ('Lenovo SR675 V3 4x H100',          320, 3000, 10.0, 235000,  5300, 78.33, 1024, 1.000,  920, 36, 32, 68,  8,  6.2),
    ('Budget 4x RTX 4090 build',          96,  661,  4.0,  28000,  1800, 42.36,  512, 1.000, 5000, 12,  7, 58, 48,  2.1),
    ('Edge Jetson AGX Orin x4',          128,  275,  1.0,  12000,   600, 43.64,  256, 0.500, 8000, 24,  5, 45, 72,  0.7),
    ('AMD MI300X 8x platform',           1536, 5230, 41.3, 380000,  9800, 72.66, 2048, 1.000,  350, 36, 28, 70,  6, 11.5),
    ('Intel Gaudi 3 HLS-Gaudi3',         1024, 3675, 28.5, 290000,  7000, 78.91, 1536, 1.000,  500, 36, 38, 72,  8,  8.2),
    ('Tenstorrent Galaxy Wormhole',       192,  328,  3.6,  85000,  3200, 259.15, 512, 0.750, 1500, 24, 60, 63, 24,  3.8),
    ('Cerebras CS-3 waferscale',          900, 4400, 21.0, 1500000, 23000, 340.91,1024, 4.000,  100, 36, 90, 78, 24, 28.0),
    ('Google Cloud TPU v5p slice-8',     768, 4593, 18.4, 460000,  8800, 100.15, 2048, 0.625,  150, 60, 30, 72, 24, 10.5),
    ('NVIDIA GH200 Grace Hopper',         576, 3958, 17.0, 350000,  7500, 88.43, 2048, 0.875,  250, 36, 45, 70,  4,  9.2),
    ('AWS Trainium2 trn2.48xlarge',      1024, 5200, 22.0, 420000,  8500, 80.77, 2048, 1.000,  200, 36, 80, 71,  2,  9.8),
]
assert len(SERVERS) == 22


def main() -> None:
    df_servers = pd.DataFrame(SERVERS, columns=COLS)
    extremum_row = pd.DataFrame([EXTREMUMS], columns=COLS)
    group_row    = pd.DataFrame([GROUPS],    columns=COLS)
    out = pd.concat([extremum_row, group_row, df_servers], ignore_index=True)
    out.to_excel(OUT_PATH, index=False, engine='openpyxl')

    print(f'saved: {OUT_PATH}')
    print(f'  servers : {len(df_servers)}')
    print(f'  criteria: {len(COLS) - 1} ({n_max} max, {n_min} min)')


if __name__ == '__main__':
    main()
