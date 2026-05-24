import pandas as pd

# Columns: Name + 12 criteria + group label
# Criteria groups:
#   G1 Performance:  VRAM_GB(max), FP16_TFLOPS(max), MEM_BW_TBs(max)
#   G2 Economy:      PRICE_USD(min), POWER_W(min), USD_PER_TFLOPS(min)
#   G3 Infra:        GPU_COUNT(max), NVLINK_GBs(max), SYS_RAM_GB(max)
#   G4 Operational:  WARRANTY_M(max), DELIVERY_D(min), NOISE_DB(min)

servers = [
    # Name,                            VRAM, TFLOPS, BW,   PRICE,   POWER, $/TFLOPS, NG, NVL,  RAM,  WAR, DEL, NOISE
    ('NVIDIA DGX H100',                 640,  7900,  24.0,  450000,  10200, 56.96,    8,  900,  2048, 36,  45,  68),
    ('Supermicro AS-8125GS-TNHR (H200)',1128, 8000,  29.0,  520000,  10500, 65.00,    8,  900,  3072, 36,  60,  72),
    ('Dell PowerEdge XE9680 (H100)',    640,  7900,  24.0,  430000,  10000, 54.43,    8,  900,  2048, 36,  35,  70),
    ('HPE Cray XD670 (H100)',           640,  7900,  24.0,  445000,  10300, 56.33,    8,  900,  2048, 36,  50,  69),
    ('Lambda Hyperplane A100',          640,  2496,  16.0,  220000,   6500, 88.14,    8,  600,  2048, 24,  21,  65),
    ('Gigabyte G593-SD0 (H100)',        640,  7900,  24.0,  410000,  10400, 51.90,    8,  900,  2048, 36,  40,  74),
    ('ASUS ESC N8-E11 (H100)',          640,  7900,  24.0,  420000,  10100, 53.16,    8,  900,  2048, 36,  42,  73),
    ('Inspur NF5688M7 (A100)',          640,  2496,  16.0,  210000,   6700, 84.13,    8,  600,  1536, 24,  30,  67),
    ('Custom L40S 8x build',            384,  3640,  6.4,   180000,   2800, 49.45,    8,  100,  1024, 24,  14,  62),
    ('Custom A6000 Ada 8x build',       384,  1456,  7.7,   140000,   2400, 96.15,    8,  100,  1024, 24,  10,  60),
    ('SuperMicro SYS-521GE (L40S)',     384,  3640,  6.4,   190000,   2900, 52.20,    8,  100,  1024, 36,  18,  64),
    ('Dell R760xa 4x H100 PCIe',        320,  3000,  10.0,  240000,   5200, 80.00,    4,  600,  1024, 36,  28,  66),
    ('Lenovo SR675 V3 4x H100',         320,  3000,  10.0,  235000,   5300, 78.33,    4,  600,  1024, 36,  32,  68),
    ('Budget 4x RTX 4090 build',        96,   661,   4.0,   28000,    1800, 42.36,    4,  0,    512,  12,  7,   58),
    ('Edge Jetson AGX Orin x4',         128,  275,   1.0,   12000,    600,  43.64,    4,  0,    256,  24,  5,   45),
]

cols = ['Name', 'VRAM_GB', 'FP16_TFLOPS', 'MEM_BW_TBs',
        'PRICE_USD', 'POWER_W', 'USD_per_TFLOPS',
        'GPU_COUNT', 'NVLINK_GBs', 'SYS_RAM_GB',
        'WARRANTY_M', 'DELIVERY_D', 'NOISE_DB']

extremums = ['', 'max', 'max', 'max',
             'min', 'min', 'min',
             'max', 'max', 'max',
             'max', 'min', 'min']

groups = ['', 'G1_Performance', 'G1_Performance', 'G1_Performance',
          'G2_Economy', 'G2_Economy', 'G2_Economy',
          'G3_Infrastructure', 'G3_Infrastructure', 'G3_Infrastructure',
          'G4_Operational', 'G4_Operational', 'G4_Operational']

df_data = pd.DataFrame(servers, columns=cols)

# Build sheet with header rows: extremum direction + group label
extremum_row = pd.DataFrame([extremums], columns=cols)
group_row    = pd.DataFrame([groups], columns=cols)

out = pd.concat([extremum_row, group_row, df_data], ignore_index=True)

out_path = r'E:\Рабочий стол\Sem2\Data Science\lab3\servers.xlsx'
out.to_excel(out_path, index=False)
print(f'Saved: {out_path}')
print(f'Servers: {len(df_data)}, Criteria: {len(cols)-1}')
print(out_path)
