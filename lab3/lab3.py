import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ortools.sat.python import cp_model


PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)


def _save_show(name):
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=120, bbox_inches='tight')
    if not plt.get_backend().lower().startswith('agg'):
        plt.show()
    plt.close()


# ---- 1. Data loading ----

def load_data(path):
    """Read xlsx with rows: [extremum direction, group label, server1, server2, ...]."""
    raw = pd.read_excel(path)
    extremums = raw.iloc[0, 1:].tolist()
    groups    = raw.iloc[1, 1:].tolist()
    df        = raw.iloc[2:].reset_index(drop=True)
    names     = df.iloc[:, 0].tolist()
    matrix    = df.iloc[:, 1:].astype(float).values
    crit_cols = raw.columns[1:].tolist()
    return names, crit_cols, extremums, groups, matrix


# ---- 2. Criterion normalization (Lecture 7, formula 9 -- min-max with delta) ----

def normalize_criteria(matrix, extremums, delta=0.05):
    """
    Min-max normalize each column to [0, 1 - delta] so smaller is always better.
      max-criterion: phi_0 = (max(phi) - phi)  / (max(phi) - min(phi) + delta*range)
      min-criterion: phi_0 = (phi - min(phi))  / (max(phi) - min(phi) + delta*range)
    Both directions: best server -> 0,  worst server -> ~(1-delta).
    Delta gates the (1 - phi_0) denominator in Voronin away from zero.
    """
    F = matrix.astype(float)
    F0 = np.zeros_like(F)
    for j in range(F.shape[1]):
        col = F[:, j]
        mn, mx = col.min(), col.max()
        rng = mx - mn
        if rng < 1e-12:
            F0[:, j] = 0.0
            continue
        safe_denom = rng + delta * rng       # so max phi_0 = 1/(1+delta) < 1
        if extremums[j] == 'min':
            F0[:, j] = (col - mn) / safe_denom
        elif extremums[j] == 'max':
            F0[:, j] = (mx - col) / safe_denom
        else:
            raise ValueError(f'Unknown extremum: {extremums[j]}')
    return F0


# ---- 3. Voronin nonlinear convolution (Lecture 7, formula 5) ----

def voronin_convolution(F0, gamma):
    """
    Y_i = sum_l gamma_0l * (1 - phi_0li)^(-1)   -> smaller is better.
    Gamma is renormalized internally so sum(gamma_0) = 1.
    """
    g_norm = np.asarray(gamma, dtype=float) / np.sum(gamma)
    n, k = F0.shape
    Y = np.zeros(n)
    for i in range(n):
        s = 0.0
        for l in range(k):
            denom = max(1.0 - F0[i, l], 1e-9)
            s += g_norm[l] / denom
        Y[i] = s
    return Y


# ---- 4. Two-level aggregation with explicit group contributions ----

def effective_weights(crit_groups, gamma_inner, gamma_outer):
    """
    Combine per-criterion weights with per-group multipliers.
    gamma_outer is keyed by sorted unique group labels, applied to every criterion
    in that group; then normalized as a whole by voronin_convolution.
    """
    unique_groups = sorted(set(crit_groups))
    g_outer_map = dict(zip(unique_groups, gamma_outer))
    return np.array([gamma_inner[l] * g_outer_map[crit_groups[l]]
                     for l in range(len(crit_groups))])


def score_servers(F0, crit_groups, gamma_inner=None, gamma_outer=None):
    """
    Returns:
      G_contrib (n_servers, n_groups)  per-group sum of Voronin terms (level-1 view)
      I         (n_servers,)            integral score = sum(G_contrib) per server
    """
    n, k = F0.shape
    unique_groups = sorted(set(crit_groups))
    if gamma_inner is None:
        gamma_inner = np.ones(k)
    if gamma_outer is None:
        gamma_outer = np.ones(len(unique_groups))
    gamma_eff = effective_weights(crit_groups, gamma_inner, gamma_outer)
    g_norm = gamma_eff / gamma_eff.sum()

    # Per-criterion Voronin term: gamma_l / (1 - phi_0l).  Sum -> Y.
    G_contrib = np.zeros((n, len(unique_groups)))
    for i in range(n):
        for l in range(k):
            term = g_norm[l] / max(1.0 - F0[i, l], 1e-9)
            grp_idx = unique_groups.index(crit_groups[l])
            G_contrib[i, grp_idx] += term
    I = G_contrib.sum(axis=1)
    return G_contrib, I, unique_groups


# ---- 5. Linguistic categorization (Lecture 7, Table 4) ----

LINGUISTIC = [
    (0.70, 'High'),
    (0.50, 'Good'),
    (0.40, 'Satisfactory'),
    (0.20, 'Low'),
    (0.00, 'Unsatisfactory'),
]


def linguistic_category(score_0to1):
    for threshold, label in LINGUISTIC:
        if score_0to1 >= threshold:
            return label
    return 'Unsatisfactory'


def integral_to_0_1(I, I_min_ref=None, I_max_ref=None):
    """
    Map Y (smaller=better) to [0..1] (1=best). Defaults to dataset min/max but
    optional anchors allow consistent rescaling against reference points.
    """
    I = np.asarray(I)
    lo = I.min() if I_min_ref is None else I_min_ref
    hi = I.max() if I_max_ref is None else I_max_ref
    if hi - lo < 1e-12:
        return np.ones_like(I)
    return np.clip((hi - I) / (hi - lo), 0.0, 1.0)


# ---- 6. Sanity check ----

def sanity_check_ideal(F_real, extremums, groups):
    """
    Append a synthetic 'ideal' server (per-criterion best across the real dataset),
    recompute, verify it ends up at rank #1. Also append a 'worst' alternative for
    a two-sided check.
    """
    ideal = np.array([F_real[:, j].max() if e == 'max' else F_real[:, j].min()
                      for j, e in enumerate(extremums)])
    worst = np.array([F_real[:, j].min() if e == 'max' else F_real[:, j].max()
                      for j, e in enumerate(extremums)])

    F_aug = np.vstack([F_real, ideal, worst])
    F0_aug = normalize_criteria(F_aug, extremums)
    _, I_aug, _ = score_servers(F0_aug, groups)
    ranking = np.argsort(I_aug)

    ideal_idx = len(F_aug) - 2
    worst_idx = len(F_aug) - 1
    rank_ideal = list(ranking).index(ideal_idx) + 1
    rank_worst = list(ranking).index(worst_idx) + 1

    print(f'[sanity] Ideal row idx = {ideal_idx},  rank obtained = {rank_ideal}')
    print(f'[sanity] Worst row idx = {worst_idx},  rank obtained = {rank_worst}')
    assert rank_ideal == 1,            'Ideal alternative must rank #1!'
    assert rank_worst == len(F_aug),   'Worst alternative must rank LAST!'
    print('[sanity] OK -- ideal at #1 and worst at last position.')


# ---- 7. Visualization ----

CATEGORY_COLORS = {
    'High':           '#1b7837',
    'Good':           '#7fbc41',
    'Satisfactory':   '#fdae61',
    'Low':            '#f46d43',
    'Unsatisfactory': '#a50026',
}


def plot_ranking(names, scores01, categories, filename='1_ranking.png',
                 title='GPU server ranking -- Voronin nonlinear compromise scheme'):
    order = np.argsort(-scores01)
    labels = [names[i] for i in order]
    vals   = [scores01[i] for i in order]
    cats   = [categories[i] for i in order]
    colors = [CATEGORY_COLORS[c] for c in cats]

    plt.figure(figsize=(11, 6))
    bars = plt.barh(range(len(labels)), vals, color=colors, edgecolor='black')
    plt.yticks(range(len(labels)), labels, fontsize=9)
    plt.gca().invert_yaxis()
    plt.xlabel('Integral score (0 = worst, 1 = best)')
    plt.title(title)
    for bar, v, c in zip(bars, vals, cats):
        plt.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                 f'{v:.3f} ({c})', va='center', fontsize=8)
    plt.xlim(0, 1.15)
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    _save_show(filename)


def plot_group_contribs(names, G_contrib, group_labels, top_k=10,
                        filename='2_group_contribs.png'):
    """Stacked bar of per-group Voronin contributions for the top-k servers."""
    totals = G_contrib.sum(axis=1)
    order  = np.argsort(totals)[:top_k]
    labels = [names[i] for i in order]
    G_top  = G_contrib[order, :]

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    colors = ['#377eb8', '#4daf4a', '#ff7f00', '#984ea3']
    for k, g_name in enumerate(group_labels):
        ax.bar(x, G_top[:, k], bottom=bottom, label=g_name, color=colors[k % 4])
        bottom += G_top[:, k]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=8)
    ax.set_ylabel('Voronin Y partial sum (smaller = better)')
    ax.set_title(f'Per-group contribution to integral score (top-{top_k} servers)')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    _save_show(filename)


def plot_criteria_heatmap(names, crit_cols, F0, filename='3_heatmap.png'):
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(F0, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=1)
    ax.set_xticks(range(len(crit_cols)))
    ax.set_xticklabels(crit_cols, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_title('Normalized criteria phi_0  (green = better, red = worse)')
    plt.colorbar(im, ax=ax, label='phi_0  (0 = best in column, ~1 = worst)')
    plt.tight_layout()
    _save_show(filename)


def plot_sensitivity(F0, groups, vary_group, names,
                     filename='4_sensitivity.png'):
    """
    Sweep the outer weight (gamma_outer) of one criterion group from low to high
    and visualize how every server's normalized score reacts. Each line is one
    server; the top-most line at any x defines the rank-1 server at that weight.
    """
    unique_groups = sorted(set(groups))
    g_idx = unique_groups.index(vary_group)
    weights = np.linspace(0.1, 30.0, 40)

    score_matrix = np.zeros((len(names), len(weights)))
    rank1_per_w  = []
    for col, w in enumerate(weights):
        gam_outer = np.ones(len(unique_groups))
        gam_outer[g_idx] = w
        _, I, _ = score_servers(F0, groups, gamma_outer=gam_outer)
        s01 = integral_to_0_1(I)
        score_matrix[:, col] = s01
        rank1_per_w.append(int(np.argmax(s01)))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1]})

    # Top panel: per-server score curves
    cmap = plt.get_cmap('tab20')
    for i, name in enumerate(names):
        axes[0].plot(weights, score_matrix[i, :], '-', color=cmap(i % 20),
                     linewidth=1.3, label=name)
    axes[0].set_ylabel('Normalized score (1 = best at this weight)')
    axes[0].set_title(f'Sensitivity to the outer weight of group "{vary_group}"')
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=7)

    # Bottom panel: rank-1 server transitions, restricted to the actual top-1 set
    unique_top1 = list(dict.fromkeys(rank1_per_w))             # preserve order
    name_to_pos = {idx: pos for pos, idx in enumerate(unique_top1)}
    y_positions = [name_to_pos[idx] for idx in rank1_per_w]

    axes[1].plot(weights, y_positions, 'o-', color='#d73027', linewidth=1.8,
                 markersize=6)
    # Mark each transition point with a dashed vertical
    for k in range(1, len(rank1_per_w)):
        if rank1_per_w[k] != rank1_per_w[k - 1]:
            x_t = (weights[k] + weights[k - 1]) / 2
            axes[1].axvline(x_t, color='#999', linestyle='--', linewidth=0.8)
            axes[1].text(x_t, len(unique_top1) - 0.5,
                         f'transition @ gamma≈{x_t:.1f}',
                         fontsize=8, ha='center', va='bottom')

    axes[1].set_yticks(range(len(unique_top1)))
    axes[1].set_yticklabels([names[i] for i in unique_top1], fontsize=9)
    axes[1].set_ylim(-0.6, len(unique_top1) - 0.4)
    axes[1].set_xlabel(f'gamma_outer["{vary_group}"]  (group-level weight multiplier)')
    axes[1].set_ylabel('Rank-1 server')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    _save_show(filename)


# ---- 8. Bonus task: CP-SAT integer LP -- inference workload allocation ----

def solve_lp_ortools():
    """
    Workload allocation on a DGX H100 (8 x 80 GB) over 24 hours.
    Three request types:
      x1 -- short chat       (2 GB VRAM, 0.5 GPU-h, profit $8)
      x2 -- text generation  (8 GB VRAM, 3   GPU-h, profit $25)
      x3 -- multimodal       (20 GB VRAM, 8  GPU-h, profit $60)
    Constraints (integer):
      2*x1 + 8*x2 + 20*x3 <= 640        (VRAM total = 8 * 80 GB)
      x1 + 6*x2 + 16*x3  <= 384         (x2 form of 0.5*x1 + 3*x2 + 8*x3 <= 192)
      x1 >= 50                          (SLA: minimum short-chat throughput)
    Maximize Q = 8*x1 + 25*x2 + 60*x3.
    """
    model = cp_model.CpModel()
    UB = 1000
    x1 = model.NewIntVar(0, UB, 'x1_short_chat')
    x2 = model.NewIntVar(0, UB, 'x2_text_gen')
    x3 = model.NewIntVar(0, UB, 'x3_multimodal')

    model.Add(2 * x1 + 8 * x2 + 20 * x3 <= 640)
    model.Add(x1 + 6 * x2 + 16 * x3 <= 384)
    model.Add(x1 >= 50)

    model.Maximize(8 * x1 + 25 * x2 + 60 * x3)

    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print('CP-SAT: no solution found.')
        return None

    sol = dict(
        x1=solver.Value(x1), x2=solver.Value(x2), x3=solver.Value(x3),
        profit=solver.ObjectiveValue(),
        conflicts=solver.NumConflicts(),
        branches=solver.NumBranches(),
        wall_time=solver.WallTime(),
        status='OPTIMAL' if status == cp_model.OPTIMAL else 'FEASIBLE',
    )

    print('---------- CP-SAT optimal solution ----------')
    print(f'  Status            : {sol["status"]}')
    print(f'  x1 (short chat)   = {sol["x1"]}')
    print(f'  x2 (text gen)     = {sol["x2"]}')
    print(f'  x3 (multimodal)   = {sol["x3"]}')
    print(f'  Maximum profit Q* = ${sol["profit"]:.0f}')
    print(f'  VRAM used   : {2*sol["x1"] + 8*sol["x2"] + 20*sol["x3"]:>4} / 640 GB')
    print(f'  GPU-hours   : {0.5*sol["x1"] + 3*sol["x2"] + 8*sol["x3"]:>5.1f} / 192')
    print(f'  Stats: conflicts={sol["conflicts"]}, '
          f'branches={sol["branches"]}, wall={sol["wall_time"]:.4f} s')
    return sol


def graphical_lp_verify():
    """
    Simplified 2D variant of the LP with x3 = 0:
      2*x1 + 8*x2 <= 640
      0.5*x1 + 3*x2 <= 192
      x1 >= 50, x1, x2 >= 0
    Maximize Q = 8*x1 + 25*x2.
    The 2D optimum must coincide with the 3D CP-SAT optimum whenever the latter
    has x3 = 0.
    """
    x1_dom = np.linspace(0, 400, 500)
    c_vram = np.maximum((640 - 2 * x1_dom) / 8, 0)
    c_gpuh = np.maximum((192 - 0.5 * x1_dom) / 3, 0)
    feasible_x2 = np.minimum(c_vram, c_gpuh)
    feasible_x2 = np.where(x1_dom >= 50, feasible_x2, 0)

    # Vertex enumeration of the feasibility polygon
    candidates = [
        (50, 0),
        (50, min((640 - 2 * 50) / 8, (192 - 0.5 * 50) / 3)),
        (320, 0),                                   # VRAM gives x1 = 320 when x2 = 0
        (384, 0),                                   # GPU-h gives x1 = 384 when x2 = 0 (infeasible by VRAM)
    ]
    A = np.array([[2, 8], [0.5, 3]])
    b = np.array([640, 192])
    candidates.append(tuple(np.linalg.solve(A, b)))

    vertices = []
    for x1c, x2c in candidates:
        if (x1c >= 50 and x2c >= 0
                and 2 * x1c + 8 * x2c <= 640 + 1e-6
                and 0.5 * x1c + 3 * x2c <= 192 + 1e-6):
            vertices.append((x1c, x2c))

    Q_vals = [(v, 8 * v[0] + 25 * v[1]) for v in vertices]
    best = max(Q_vals, key=lambda t: t[1])

    print('---------- Graphical 2D verification ----------')
    for v, q in Q_vals:
        print(f'  vertex  x1={v[0]:>6.2f},  x2={v[1]:>6.2f}   ->  Q = {q:.2f}')
    print(f'  Optimum (graphical): x1={best[0][0]:.2f}, x2={best[0][1]:.2f},  '
          f'Q* = {best[1]:.2f}')

    plt.figure(figsize=(8, 6))
    plt.fill_between(x1_dom, 0, feasible_x2, alpha=0.25, color='#2c7fb8',
                     label='Feasible region')
    plt.plot(x1_dom, np.maximum((640 - 2 * x1_dom) / 8, 0),
             label='VRAM:  2*x1 + 8*x2 = 640', color='red')
    plt.plot(x1_dom, np.maximum((192 - 0.5 * x1_dom) / 3, 0),
             label='GPU-h: 0.5*x1 + 3*x2 = 192', color='green')
    plt.axvline(50, color='orange', linestyle='--', label='SLA: x1 >= 50')

    # Objective level lines (parallel)
    Q_star = best[1]
    x1g = np.linspace(0, 400, 200)
    for Q in [800, 1600, Q_star]:
        x2g = (Q - 8 * x1g) / 25
        ls = '-' if Q == Q_star else ':'
        lw = 1.8 if Q == Q_star else 0.8
        col = 'black' if Q == Q_star else 'gray'
        lbl = f'Q = {Q:.0f} (optimum)' if Q == Q_star else f'Q = {Q:.0f}'
        plt.plot(x1g, x2g, ls, color=col, linewidth=lw, label=lbl)

    # Mark all vertices with non-overlapping labels (place each label outside the polygon)
    label_offsets = {
        (50.0, 0.0):       (-30, -4),   # below-left of (50, 0)
        (50.0, 55.67):     (-65,  3),   # left of (50, 55.67)
        (192.0, 32.0):     (8,    6),   # upper-right of (192, 32)
        (320.0, 0.0):      (-30, -8),   # below-left of (320, 0)
    }
    for (vx, vy), q in Q_vals:
        if (vx, vy) == best[0]:
            continue   # the optimum vertex is annotated separately below
        plt.scatter(vx, vy, color='black', s=35, zorder=5)
        key = (round(vx, 2), round(vy, 2))
        dx, dy = label_offsets.get(key, (8, 4))
        plt.text(vx + dx, vy + dy, f'Q={q:.0f}', fontsize=8,
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                           edgecolor='gray', alpha=0.85))

    # Highlight optimum (placed in empty area above the polygon, away from Q=2336)
    plt.scatter(best[0][0], best[0][1], color='red', s=140, zorder=6,
                edgecolors='black', linewidths=1.5)
    plt.annotate(f'Optimum\nx1={best[0][0]:.0f}, x2={best[0][1]:.0f}\nQ* = ${Q_star:.0f}',
                 xy=(best[0][0], best[0][1]),
                 xytext=(220, 65),
                 fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                           edgecolor='black'),
                 arrowprops=dict(arrowstyle='->', linewidth=1.5))

    plt.xlabel('x1 -- short chat requests')
    plt.ylabel('x2 -- text generation requests')
    plt.xlim(0, 400)
    plt.ylim(0, 90)
    plt.title('LP graphical solution  (2D slice, x3 = 0)')
    plt.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_show('5_lp_graphical.png')
    return best


# ---- 9. Main ----

if __name__ == '__main__':

    DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'servers.xlsx')

    print('==========  Lab 3 -- DSS for GPU server selection  ==========\n')

    names, crit_cols, extremums, groups, F = load_data(DATA_PATH)
    n_max = sum(1 for e in extremums if e == 'max')
    n_min = sum(1 for e in extremums if e == 'min')
    print(f'Loaded:                {len(names)} servers x {len(crit_cols)} criteria')
    print(f'Criteria directions:   {n_max} maximized, {n_min} minimized')
    print(f'Groups:                {sorted(set(groups))}')

    # Sanity verification (constructs synthetic ideal + worst)
    print('\n---- Verification: ideal/worst sanity test ----')
    sanity_check_ideal(F, extremums, groups)

    # ===== Run 1: equal weights =====
    print('\n---- Run 1: Voronin scoring with equal weights ----')
    F0 = normalize_criteria(F, extremums)
    G_contrib, I, group_labels = score_servers(F0, groups)
    scores01   = integral_to_0_1(I)
    categories = [linguistic_category(s) for s in scores01]
    order = np.argsort(-scores01)

    print(f'\n{"#":>2}  {"Server":<38}  {"Y_int":>8}  {"Score":>6}  {"Category"}')
    print('-' * 84)
    for rank, idx in enumerate(order, 1):
        print(f'{rank:>2}  {names[idx]:<38}  {I[idx]:>8.4f}  '
              f'{scores01[idx]:>6.3f}  {categories[idx]}')

    best_idx = order[0]
    print(f'\n[Run 1 DSS recommendation] -> {names[best_idx]}  '
          f'(category "{categories[best_idx]}")')

    # Plots from Run 1
    plot_ranking(names, scores01, categories,
                 filename='1_ranking.png',
                 title='GPU server ranking -- equal weights')
    plot_group_contribs(names, G_contrib, group_labels, top_k=10)
    plot_criteria_heatmap(names, crit_cols, F0)
    plot_sensitivity(F0, groups,
                     vary_group='G1_Performance',
                     names=names)

    # ===== Run 2: AI-lab performance-priority profile =====
    print('\n---- Run 2: scoring with performance-priority weights (AI-lab profile) ----')
    gamma_outer_perf = np.array([5, 1, 3, 1], dtype=float)
    print(f'  gamma_outer (groups [G1_Perf, G2_Econ, G3_Infra, G4_Op]) = '
          f'{gamma_outer_perf.tolist()}')

    _, I_perf, _ = score_servers(F0, groups, gamma_outer=gamma_outer_perf)
    scores_perf  = integral_to_0_1(I_perf)
    cats_perf    = [linguistic_category(s) for s in scores_perf]
    order_perf   = np.argsort(-scores_perf)

    print(f'\n{"#":>2}  {"Server":<38}  {"Score":>6}  {"Category":<15}  {"Rank shift":>10}')
    print('-' * 86)
    for new_rank, idx in enumerate(order_perf, 1):
        old_rank = list(order).index(idx) + 1
        delta = old_rank - new_rank
        shift = f'{delta:+d}' if delta != 0 else ' 0'
        print(f'{new_rank:>2}  {names[idx]:<38}  {scores_perf[idx]:>6.3f}  '
              f'{cats_perf[idx]:<15}  {shift:>10}')

    print(f'\n[Run 2 DSS recommendation] -> {names[order_perf[0]]}  '
          f'(category "{cats_perf[order_perf[0]]}")')

    plot_ranking(names, scores_perf, cats_perf,
                 filename='1b_ranking_perf.png',
                 title='GPU server ranking -- performance-priority weights')

    # ===== Run 3: economy-priority profile (illustrate symmetric response) =====
    print('\n---- Run 3: scoring with economy-priority weights (cost-conscious profile) ----')
    gamma_outer_econ = np.array([1, 5, 1, 2], dtype=float)
    print(f'  gamma_outer (groups [G1_Perf, G2_Econ, G3_Infra, G4_Op]) = '
          f'{gamma_outer_econ.tolist()}')
    _, I_econ, _ = score_servers(F0, groups, gamma_outer=gamma_outer_econ)
    scores_econ  = integral_to_0_1(I_econ)
    cats_econ    = [linguistic_category(s) for s in scores_econ]
    order_econ   = np.argsort(-scores_econ)
    print(f'\n  Top-5: ' + ', '.join(f'{names[i]} ({scores_econ[i]:.3f})'
                                      for i in order_econ[:5]))

    # ===== Bonus: LP + graphical verification =====
    print('\n==========  BONUS: Linear Programming with OR-Tools  ==========')
    lp_sol = solve_lp_ortools()
    print()
    graph_opt = graphical_lp_verify()

    # ===== Summary =====
    print('\n==========  Summary  ==========')
    print(f'Best server (equal weights)              : {names[best_idx]} '
          f'(score {scores01[best_idx]:.3f}, {categories[best_idx]})')
    print(f'Best server (performance-priority weights): {names[order_perf[0]]} '
          f'(score {scores_perf[order_perf[0]]:.3f}, {cats_perf[order_perf[0]]})')
    print(f'Best server (economy-priority weights)   : {names[order_econ[0]]} '
          f'(score {scores_econ[order_econ[0]]:.3f}, {cats_econ[order_econ[0]]})')
    print(f'LP optimum (CP-SAT)      : '
          f'x1={lp_sol["x1"]}, x2={lp_sol["x2"]}, x3={lp_sol["x3"]},  '
          f'Q* = ${lp_sol["profit"]:.0f}')
    print(f'LP optimum (graphical 2D): '
          f'x1={graph_opt[0][0]:.1f}, x2={graph_opt[0][1]:.1f},  '
          f'Q* = ${graph_opt[1]:.1f}')
    match = (graph_opt[0][0] == lp_sol['x1'] and graph_opt[0][1] == lp_sol['x2']
             and lp_sol['x3'] == 0)
    print(f'Verification: CP-SAT and graphical 2D agree (with x3 = 0 in 3D optimum): '
          f'{"YES" if match else "NO"}')
