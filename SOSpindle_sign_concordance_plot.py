# -*- coding: utf-8 -*-
"""
SOSpindle Chapter — Discussion Figure: Brain-Behavior Sign Concordance
========================================================================
Parietal coupled_ratio @ stim 1 × clinical sleep questionnaires:
   1) coupled_ratio @ stim 1 × ΔPSQI
   2) coupled_ratio @ stim 1 × ΔISI

Layout: 1 row × 2 cols (scatter)
   - x : brain Δ (per-session, vs baseline)
   - y : ΔQuest (Q_k − Q_(k+1); positive = improvement)
   - color: concordant (green) / discordant (red)
   - Quadrant counts annotated at corners
   - Title: rate, p_gee_one_sided, n_obs

Source:
   - Raw  : combined SOSpindle parquet + questionnaire (TB+VIP)
   - Stats: {exp_type}_SOSpindle_sign_concordance_results.csv
"""
#%%
import sys, io
# Force UTF-8 stdout (only works in plain CPython, not Jupyter — Jupyter handles utf-8 natively)
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError:
    pass   # Jupyter/IPython: already utf-8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sstats
from utils.eeg_utils.config import EEG_CFG

# ===== CONFIG =====
exp_type    = 'TB'
TG_ROI      = 'Parietal'
ROI_CHS     = EEG_CFG.ROI[TG_ROI]   # ['P3', 'P4']
BS_STAGE    = 'baseline'
MIN_N_SO    = 2 # DO NOT CHANGE
QUEST_COLS  = ['PSQI', 'ISI', 'ESS']

BRAIN_ORDERS_BY_EXPTYPE = {
    'TB':  [1, 2],
    'VIP': [1, 2, 3],
}

# Coupled ratio @ stim 1 × PSQI / ISI
PAIRINGS = [
    # (panel label, metric, target_stage, quest)
    ('Parietal Coupled Ratio @ Stim 1', 'coupled_ratio', 'stimulation 1', 'PSQI'),
    ('Parietal Coupled Ratio @ Stim 1', 'coupled_ratio', 'stimulation 1', 'ISI'),
]

CONCORDANT_COLOR = '#2A9D8F'   # teal-green
DISCORDANT_COLOR = '#E76F51'   # warm red

plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6,
    'axes.labelsize': 6,
    'axes.titlesize': 6.5,
    'axes.linewidth': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 5.5,
    'ytick.labelsize': 5.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 2,
    'ytick.major.size': 2,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'lines.linewidth': 0.8,
    'legend.fontsize': 5,
    'legend.frameon': False,
    'figure.titlesize': 7,
    'figure.titleweight': 'bold',
})


def sig_label(p):
    if pd.isna(p):     return ''
    if p < 0.001:      return '***'
    elif p < 0.01:     return '**'
    elif p < 0.05:     return '*'
    else:              return ''


# ===================================================================
# 1. Load data — SOSpindle parquet + questionnaire (TB+VIP combined)
# ===================================================================
print(f"=== SOSpindle Sign Concordance — Discussion Figure ({exp_type}) ===")

if exp_type == 'TB+VIP':
    from utils.combine_TB_VIP import get_TB_VIP_combined
    so_all, q_combined = get_TB_VIP_combined(
        'Data/TB/TB_SOSpindle_DB.parquet',
        'Data/VIP/VIP_SOSpindle_DB.parquet',
    )
    q = q_combined[['ID', 'Exp_type', 'Order'] + QUEST_COLS].copy()
else:
    so_all = pd.read_parquet(f'Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet')
    so_all['Exp_type'] = exp_type
    from utils.quest_preprocess import load_and_add_Order_column
    _, df_a = load_and_add_Order_column(exp_type=exp_type)
    q = df_a.loc[df_a['Exp_type'] == exp_type,
                 ['ID', 'Exp_type', 'Order'] + QUEST_COLS].copy()

q = q.dropna(subset=['Order'])
q['Order'] = q['Order'].astype(int)
print(f"  Quest rows: {len(q)}, subjects: {q['ID'].nunique()}")
print(f"  SOSpindle rows: {len(so_all):,}")

# spindle_density 계산
if 'spindle_density' not in so_all.columns:
    so_all['spindle_density'] = so_all['n_spindle'] / (so_all['duration_sec'] / 60)


# ===================================================================
# 2. Build lagged ΔQ
# ===================================================================
q_wide = q.pivot_table(index=['ID', 'Exp_type'], columns='Order', values=QUEST_COLS)

dq_rows = []
for (sid, exp_t), row in q_wide.iterrows():
    valid_orders = BRAIN_ORDERS_BY_EXPTYPE.get(exp_t, [])
    for k in valid_orders:
        out = {'ID': sid, 'Exp_type': exp_t, 'brain_Order': k}
        for qn in QUEST_COLS:
            try:
                v_now  = row[(qn, k)]
                v_next = row[(qn, k + 1)]
                out[f'd{qn}'] = (
                    float(v_now - v_next)
                    if pd.notna(v_now) and pd.notna(v_next) else np.nan
                )
            except Exception:
                out[f'd{qn}'] = np.nan
        dq_rows.append(out)
dq = pd.DataFrame(dq_rows)


# ===================================================================
# 3. Helper — brain Δ per (metric, target_stage)
# ===================================================================
def compute_brain_diff(metric, target_stage):
    sub = so_all[(so_all['ch'].isin(ROI_CHS))
                 & (so_all['stage'].isin([BS_STAGE, target_stage]))
                 & (so_all['n_SO'] >= MIN_N_SO)].copy()
    so_roi = (
        sub.groupby(['ID', 'Exp_type', 'Order', 'stage'])[metric]
           .mean().reset_index()
    )
    pivot = so_roi.pivot_table(
        index=['ID', 'Exp_type', 'Order'],
        columns='stage', values=metric,
    ).reset_index()
    pivot['bv'] = pivot[target_stage] - pivot[BS_STAGE]
    out = pivot[['ID', 'Exp_type', 'Order', 'bv']].dropna(subset=['bv'])
    out = out.rename(columns={'Order': 'brain_Order'})
    masks = [(out['Exp_type'] == et) & (out['brain_Order'].isin(orders))
             for et, orders in BRAIN_ORDERS_BY_EXPTYPE.items()]
    combined = masks[0]
    for m in masks[1:]:
        combined = combined | m
    return out[combined]


# ===================================================================
# 4. Load saved sign_concordance results (for stats)
# ===================================================================
res_path = f'Data/{exp_type}/{exp_type}_SOSpindle_sign_concordance_results.csv'
df_res = pd.read_csv(res_path)


def lookup_stats(metric, target_stage, quest):
    """Find row in saved CSV matching this pairing."""
    sub = df_res[
        (df_res['metric'] == metric)
        & (df_res['target_stage'] == target_stage)
        & (df_res['quest'] == quest)
    ]
    if sub.empty:
        return None
    return sub.iloc[0].to_dict()


# ===================================================================
# 4b. Pre-compute Pearson r p-values per pairing → FDR over PAIRINGS
# ===================================================================
from statsmodels.stats.multitest import multipletests
print("\nPre-computing Pearson r p-values for FDR over PAIRINGS ...")
_pearson_results = []   # list of (label, r, p_raw)
for (panel_label, metric, target_stage, quest) in PAIRINGS:
    dq_col = f'd{quest}'
    brain  = compute_brain_diff(metric, target_stage)
    merged = brain.merge(dq, on=['ID', 'Exp_type', 'brain_Order'], how='inner')
    dpair = merged[['ID', 'bv', dq_col]].dropna()
    dpair = dpair[(dpair['bv'] != 0) & (dpair[dq_col] != 0)]
    if len(dpair) >= 5:
        r_, p_ = sstats.pearsonr(dpair['bv'], dpair[dq_col])
    else:
        r_, p_ = np.nan, np.nan
    _pearson_results.append((quest, r_, p_))

_pvals = [p for (_, _, p) in _pearson_results if not np.isnan(p)]
if len(_pvals) == _pearson_results.__len__() and len(_pvals) > 1:
    _, _pf, _, _ = multipletests(_pvals, alpha=0.05, method='fdr_bh')
    P_FDR = {q: pf for (q, _, _), pf in zip(_pearson_results, _pf)}
else:
    P_FDR = {q: p for (q, _, p) in _pearson_results}
print("  FDR (BH) over PAIRINGS:")
for (q, r_, p_), pf in zip(_pearson_results, [P_FDR[q_] for (q_, _, _) in _pearson_results]):
    print(f"    {q}: r={r_:+.3f}, p_raw={p_:.4f}, p_FDR={pf:.4f}")

# ===================================================================
# 5. Plot — 1×2 scatter
# ===================================================================
print("\nDrawing 2-panel scatter ...")

fig, axes = plt.subplots(
    1, 2,
    figsize=(11.0/2.54, 5.5/2.54),
    layout='constrained',
)

for col_idx, (panel_label, metric, target_stage, quest) in enumerate(PAIRINGS):
    ax = axes[col_idx]
    dq_col = f'd{quest}'

    # Compute paired data
    brain  = compute_brain_diff(metric, target_stage)
    merged = brain.merge(dq, on=['ID', 'Exp_type', 'brain_Order'], how='inner')
    df_pair = merged[['ID', 'bv', dq_col]].dropna()
    df_pair = df_pair[(df_pair['bv'] != 0) & (df_pair[dq_col] != 0)]

    # Concordance
    df_pair['concordant'] = (
        np.sign(df_pair['bv']) == np.sign(df_pair[dq_col])
    ).astype(int)

    n_total = len(df_pair)
    n_conc  = int(df_pair['concordant'].sum())
    rate    = n_conc / n_total if n_total > 0 else np.nan

    # Quadrant counts
    bp_qp = int(((df_pair['bv'] > 0) & (df_pair[dq_col] > 0)).sum())
    bp_qn = int(((df_pair['bv'] > 0) & (df_pair[dq_col] < 0)).sum())
    bn_qp = int(((df_pair['bv'] < 0) & (df_pair[dq_col] > 0)).sum())
    bn_qn = int(((df_pair['bv'] < 0) & (df_pair[dq_col] < 0)).sum())

    print(f"\n  {panel_label} × Δ{quest}")
    print(f"    n={n_total}, concordant={n_conc} ({rate*100:.0f}%)")
    print(f"    Q1 (b↑,Q↑)={bp_qp}  Q2 (b↑,Q↓)={bp_qn}  "
          f"Q3 (b↓,Q↑)={bn_qp}  Q4 (b↓,Q↓)={bn_qn}")

    # Stats from saved CSV
    saved_stats = lookup_stats(metric, target_stage, quest)
    if saved_stats is not None:
        p_gee  = saved_stats['p_gee_one_sided']
        p_subj = saved_stats['p_subj_one_sided']
    else:
        p_gee  = np.nan
        p_subj = np.nan

    # NEW: Continuous correlation — Pearson r only (FDR over PAIRINGS)
    if len(df_pair) >= 5:
        r, p_r = sstats.pearsonr(df_pair['bv'], df_pair[dq_col])
    else:
        r, p_r = np.nan, np.nan
    p_r_fdr = P_FDR.get(quest, np.nan)
    print(f"    Pearson r={r:+.3f}, p_raw={p_r:.4f}, p_FDR={p_r_fdr:.4f}")

    # Scatter (color by concordance)
    is_conc = df_pair['concordant'].values == 1
    ax.scatter(
        df_pair.loc[is_conc, 'bv'], df_pair.loc[is_conc, dq_col],
        color=CONCORDANT_COLOR, s=22, alpha=0.85,
        edgecolors='white', linewidths=0.5, zorder=3,
        label='Concordant',
    )
    ax.scatter(
        df_pair.loc[~is_conc, 'bv'], df_pair.loc[~is_conc, dq_col],
        color=DISCORDANT_COLOR, s=22, alpha=0.85,
        edgecolors='white', linewidths=0.5, zorder=3,
        label='Discordant',
    )

    # NEW: Linear regression line (Pearson fit) on top of scatter
    if not np.isnan(r) and len(df_pair) >= 5:
        x_vals = df_pair['bv'].values
        y_vals = df_pair[dq_col].values
        slope, intc = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        y_line = slope * x_line + intc
        ax.plot(x_line, y_line, color='black', linewidth=1.0, alpha=0.85, zorder=4,
                label='_nolegend_')

    # Quadrant lines
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.5, alpha=0.7, zorder=1)
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.5, alpha=0.7, zorder=1)

    # Set limits with padding (must include 0 in both axes for clean quadrants)
    x_lo = min(df_pair['bv'].min(),    0.0)
    x_hi = max(df_pair['bv'].max(),    0.0)
    y_lo = min(df_pair[dq_col].min(),  0.0)
    y_hi = max(df_pair[dq_col].max(),  0.0)
    x_pad = (x_hi - x_lo) * 0.10
    y_pad = (y_hi - y_lo) * 0.10
    xlim = (x_lo - x_pad, x_hi + x_pad)
    ylim = (y_lo - y_pad, y_hi + y_pad)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # Concordant quadrant shading — DATA coordinates, anchored at (0, 0)
    # Q1: top-right (brain↑, quest↑)
    ax.fill_between([0, xlim[1]], 0, ylim[1],
                    color=CONCORDANT_COLOR, alpha=0.06, zorder=0,
                    linewidth=0)
    # Q4: bottom-left (brain↓, quest↓)
    ax.fill_between([xlim[0], 0], ylim[0], 0,
                    color=CONCORDANT_COLOR, alpha=0.06, zorder=0,
                    linewidth=0)

    # Quadrant counts at corners
    text_kwargs = dict(transform=ax.transAxes, fontsize=5.5, fontweight='bold')
    ax.text(0.97, 0.97, f'{bp_qp}', ha='right', va='top',
            color=CONCORDANT_COLOR, **text_kwargs)
    ax.text(0.97, 0.03, f'{bp_qn}', ha='right', va='bottom',
            color=DISCORDANT_COLOR, **text_kwargs)
    ax.text(0.03, 0.97, f'{bn_qp}', ha='left',  va='top',
            color=DISCORDANT_COLOR, **text_kwargs)
    ax.text(0.03, 0.03, f'{bn_qn}', ha='left',  va='bottom',
            color=CONCORDANT_COLOR, **text_kwargs)

    # Title with stats — sign concordance (top line) + Pearson r (bottom line)
    title_top = (f'{panel_label}  ×  Δ{quest}\n'
                 f'rate = {rate*100:.0f}% (n={n_total})  |  '
                 f'$p_{{GEE}}$ = {p_gee:.3f} {sig_label(p_gee)}')
    title_bot = (f'Pearson r = {r:+.2f}  '
                 f'($p_{{raw}}$={p_r:.3f}{sig_label(p_r)},  '
                 f'$p_{{FDR}}$={p_r_fdr:.3f}{sig_label(p_r_fdr)})')
    ax.set_title(f'{title_top}\n{title_bot}', y=1.02, fontsize=6)
    ax.set_xlabel(f'Δ {metric} (vs baseline)')
    if col_idx == 0:
        ax.set_ylabel(f'Δ Quest (improvement →)')
        ax.legend(loc='upper left', bbox_to_anchor=(0, -0.18), ncol=2,
                  fontsize=5)

# Suptitle
fig.suptitle(
    f'Brain–Behavior Sign Concordance',
    y=1.06,
)
# fig.text(0.5, -0.10,
#          'Each dot = one (subject × brain_Order) observation.  '
#          'Concordant quadrants (Q1: brain↑·Q↑, Q4: brain↓·Q↓) shaded green.  '
#          f'p$_{{GEE}}$ = one-sided GEE binomial (subject cluster).',
#          ha='center', fontsize=4, color='gray')

fig_path = f'figures/{exp_type}_SOSpindle_sign_concordance_scatter.png'
fig.savefig(fig_path)
plt.show()
print(f"\n  Saved: {fig_path}")

print("\nDONE")
