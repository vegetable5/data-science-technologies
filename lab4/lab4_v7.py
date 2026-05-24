import os
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, OSError):
    pass

import numpy as np
import pandas as pd
import pylab
from matplotlib.patches import Patch

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'servers_v7.xlsx')


def load_data(path: str):
    raw = pd.read_excel(path, engine='openpyxl')
    extremums = raw.iloc[0, 1:].tolist()
    groups    = raw.iloc[1, 1:].tolist()
    df        = raw.iloc[2:].reset_index(drop=True)
    names     = df.iloc[:, 0].tolist()
    matrix    = df.iloc[:, 1:].astype(float).values
    crit_cols = raw.columns[1:].tolist()
    return names, crit_cols, extremums, groups, matrix


def normalize_criteria(matrix: np.ndarray, extremums: list, delta: float = 0.05) -> np.ndarray:
    F = matrix.astype(float)
    F0 = np.zeros_like(F)
    for j in range(F.shape[1]):
        col = F[:, j]
        mn, mx = col.min(), col.max()
        rng = mx - mn
        if rng < 1e-12:
            F0[:, j] = 0.0
            continue
        denom = rng + delta * rng
        if extremums[j] == 'min':
            F0[:, j] = (col - mn) / denom
        elif extremums[j] == 'max':
            F0[:, j] = (mx - col) / denom
        else:
            raise ValueError(f'unknown extremum: {extremums[j]!r}')
    return F0


def voronin_scoring(F0: np.ndarray, gamma: np.ndarray = None) -> np.ndarray:
    n, m = F0.shape
    if gamma is None:
        gamma = np.ones(m, dtype=float)
    gamma_n = np.asarray(gamma, dtype=float) / np.sum(gamma)

    Integro = np.zeros(n)
    safe = np.maximum(1.0 - F0, 1e-9)
    for i in range(n):
        Integro[i] = np.sum(gamma_n / safe[i, :])
    return Integro


def sanity_check(matrix: np.ndarray, extremums: list, names: list, gamma=None) -> None:
    ideal = np.array([matrix[:, j].max() if e == 'max' else matrix[:, j].min()
                      for j, e in enumerate(extremums)])
    worst = np.array([matrix[:, j].min() if e == 'max' else matrix[:, j].max()
                      for j, e in enumerate(extremums)])
    F_aug = np.vstack([matrix, ideal, worst])
    F0_aug = normalize_criteria(F_aug, extremums)
    I_aug = voronin_scoring(F0_aug, gamma)
    ranking = np.argsort(I_aug)
    rank_ideal = list(ranking).index(len(F_aug) - 2) + 1
    rank_worst = list(ranking).index(len(F_aug) - 1) + 1

    print(f'  ideal -> rank {rank_ideal} (expected 1)')
    print(f'  worst -> rank {rank_worst} (expected {len(F_aug)})')
    assert rank_ideal == 1
    assert rank_worst == len(F_aug)
    print('  OK')


def olap_rollup_to_groups(F0: np.ndarray, groups: list, names: list) -> pd.DataFrame:
    unique = sorted(set(groups))
    out = np.zeros((F0.shape[0], len(unique)))
    for k, g in enumerate(unique):
        idxs = [j for j, gj in enumerate(groups) if gj == g]
        out[:, k] = F0[:, idxs].mean(axis=1)
    return pd.DataFrame(out, index=names, columns=unique)


def olap_slice_by_group(F0: np.ndarray, groups: list, crit_cols: list,
                        names: list, group_name: str) -> pd.DataFrame:
    idxs = [j for j, gj in enumerate(groups) if gj == group_name]
    if not idxs:
        raise ValueError(f'unknown group: {group_name}')
    return pd.DataFrame(F0[:, idxs], index=names, columns=[crit_cols[j] for j in idxs])


def olap_dice_topk(F0: np.ndarray, Integro: np.ndarray, names: list,
                   crit_cols: list, k: int = 10) -> pd.DataFrame:
    order = np.argsort(Integro)[:k]
    return pd.DataFrame(F0[order, :],
                        index=[names[i] for i in order],
                        columns=crit_cols)


GROUP_COLORS = {
    'G1_Performance':    '#1f77b4',
    'G2_Economy':        '#2ca02c',
    'G3_Infrastructure': '#ff7f0e',
    'G4_Operational':    '#9467bd',
}


def olap_cube_3d(F0: np.ndarray, Integro: np.ndarray, names: list,
                 crit_cols: list, groups: list) -> None:
    n, m = F0.shape
    xg = np.arange(n)
    I_scaled = (Integro - Integro.min()) / (Integro.max() - Integro.min() + 1e-12)

    fig = pylab.figure(figsize=(16, 10))
    ax = fig.add_subplot(projection='3d')

    for j in range(m):
        ax.bar(xg, F0[:, j], zs=j + 1, zdir='y',
               color=GROUP_COLORS[groups[j]], alpha=0.75,
               edgecolor='black', linewidth=0.2)
    ax.bar(xg, I_scaled, zs=m + 1, zdir='y',
           color='#d62728', alpha=0.95, edgecolor='black', linewidth=0.3)

    ax.set_xticks(xg)
    ax.set_xticklabels([s[:22] for s in names], fontsize=7, rotation=85, ha='right', va='top')
    ax.set_yticks(list(range(1, m + 2)))
    ax.set_yticklabels(list(crit_cols) + ['Integro (rescaled)'], fontsize=8)
    ax.set_zlabel('phi (norm.)', fontsize=9)
    ax.set_title('OLAP cube: normalized criteria phi + integral score (red row)', fontsize=12)
    ax.view_init(elev=22, azim=-58)

    legend = [Patch(facecolor=c, label=g) for g, c in GROUP_COLORS.items()]
    legend.append(Patch(facecolor='#d62728', label='Integro (rescaled)'))
    ax.legend(handles=legend, loc='upper left', fontsize=8, framealpha=0.9)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.18)
    pylab.show()


def print_ranking(names: list, Integro: np.ndarray) -> int:
    order = np.argsort(Integro)
    print(f'{"rank":>4}  {"server":<38}  {"Integro":>10}')
    print('-' * 60)
    for rank, idx in enumerate(order, 1):
        marker = '  *' if rank == 1 else ''
        print(f'{rank:>4}  {names[idx]:<38}  {Integro[idx]:>10.4f}{marker}')
    return int(order[0])


def main() -> None:
    names, crit_cols, extremums, groups, F = load_data(DATA_PATH)
    n_max = sum(1 for e in extremums if e == 'max')
    n_min = sum(1 for e in extremums if e == 'min')
    print(f'loaded: {len(names)} alternatives x {len(crit_cols)} criteria '
          f'({n_max} max, {n_min} min)')
    print(f'groups: {sorted(set(groups))}')

    F0 = normalize_criteria(F, extremums)
    print(f'phi range: [{F0.min():.3f}, {F0.max():.3f}]')

    print('\nsanity check:')
    sanity_check(F, extremums, names)

    Integro = voronin_scoring(F0)
    print('\nranking (equal weights):')
    best_idx = print_ranking(names, Integro)
    print(f'\nbest: {names[best_idx]} (Integro={Integro[best_idx]:.4f})')

    print('\nroll-up (mean phi per criterion group):')
    print(olap_rollup_to_groups(F0, groups, names).round(3).to_string())

    print('\nslice (G1_Performance, first 5 rows):')
    print(olap_slice_by_group(F0, groups, crit_cols, names, 'G1_Performance')
          .head(5).round(3).to_string())

    print('\ndice (top-5 servers x all criteria):')
    print(olap_dice_topk(F0, Integro, names, crit_cols, k=5).round(3).to_string())

    print('\nshow 3D OLAP cube? [1=yes, 2=no]')
    if input('mode: ').strip() == '1':
        olap_cube_3d(F0, Integro, names, crit_cols, groups)


if __name__ == '__main__':
    main()
