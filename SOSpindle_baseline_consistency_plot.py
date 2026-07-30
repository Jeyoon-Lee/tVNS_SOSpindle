# -*- coding: utf-8 -*-
"""
Supplementary Figure S1 — SOSpindle Baseline Consistency (Parietal coupled_ratio)
====================================================================================
각 세션(Order 1, 2, 3 = tVNS; 4 = sham)의 baseline coupled_ratio가
Order에 따라 달라지지 않음을 시각화 (R1 finding의 baseline-shift 가능성 배제).

Layout: 단일 subplot
   - x = Order (1, 2, 3, 4)
   - y = baseline coupled_ratio (Parietal ROI)
   - boxplot + jittered scatter
   - Title: omnibus Wald χ² p_FDR (n.s. expected)

Source:
   - Raw values  : Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet (stage='baseline')
   - Omnibus χ² : Data/{exp_type}/{exp_type}_SOSpindle_baseline_diff_cLMM_roi_omnibus.csv
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils.eeg_utils.config import EEG_CFG

# ===== CONFIG =====
exp_type   = 'TB'
TG_METRIC  = 'coupled_ratio'
TG_ROI     = 'Parietal'
ROI_CHS    = EEG_CFG.ROI[TG_ROI]   # ['P3','P4']
ORDERS     = [1, 2, 3, 4]           # 1-3 = tVNS, 4 = sham
MIN_N_SO   = 0

ORDER_COLORS = {1: '#F67280', 2: '#C06C84', 3: '#6C5B7B', 4: '#355C7D'}
ORDER_LABELS = {1: '1', 2: '2', 3: '3', 4: '4\n(sham)'}

PARQ = f'Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet'
CSV_OM = f'Data/{exp_type}/{exp_type}_SOSpindle_baseline_diff_cLMM_roi_omnibus.csv'

plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial','Helvetica','DejaVu Sans'],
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
    'lines.linewidth': 0.6,
    'figure.titlesize': 7,
    'figure.titleweight': 'bold',
})

def sig_label(p):
    if pd.isna(p):     return ''
    if p < 0.001:      return '***'
    elif p < 0.01:     return '**'
    elif p < 0.05:     return '*'
    else:              return 'n.s.'

# ===== Load data =====
print(f"=== Baseline Consistency ({exp_type}, {TG_ROI} {TG_METRIC}) ===\n")
print("[1] Loading parquet (baseline only) ...")
df = pd.read_parquet(PARQ)
df = df[(df['stage'] == 'baseline') &
        (df['ch'].isin(ROI_CHS)) &
        (df['n_SO'] >= MIN_N_SO) &
        (df['Order'].isin(ORDERS))].copy()
print(f"  Filtered rows: {len(df):,}")
print(f"  Subjects: {df['ID'].nunique()}")
print(f"  N per Order:")
print(df.drop_duplicates(['ID','Order']).groupby('Order')['ID'].nunique().to_string())

# ROI mean per (ID, Order)
print("\n[2] Computing Parietal ROI mean per (ID, Order) ...")
df_roi = (df.groupby(['ID','Order'])[TG_METRIC].mean().reset_index())
print(f"  ROI rows: {len(df_roi)}")

# ===== Load omnibus χ² =====
print("\n[3] Loading omnibus χ² ...")
df_om = pd.read_csv(CSV_OM)
om_row = df_om[(df_om['metric'] == TG_METRIC) & (df_om['roi'] == TG_ROI)]
if om_row.empty:
    print(f"  WARNING: no omnibus row for {TG_METRIC} × {TG_ROI}")
    omn = dict(chi2=np.nan, p=np.nan, p_fdr=np.nan, df_=np.nan, n_subj=np.nan)
else:
    r = om_row.iloc[0]
    omn = dict(
        chi2   = float(r['chi2']),
        p      = float(r['pval']),
        p_fdr  = float(r['pval_fdr']) if pd.notna(r['pval_fdr']) else np.nan,
        df_    = int(r['df']),
        n_subj = int(r['n_subj']),
    )
print(f"  {TG_METRIC} × {TG_ROI}: χ²({omn['df_']})={omn['chi2']:.3f}, "
      f"p={omn['p']:.4f}, p_FDR={omn['p_fdr']:.4f}, n_subj={omn['n_subj']}")

# ===================================================================
# Plot — single subplot
# ===================================================================
print("\n[4] Drawing plot ...")
fig, ax = plt.subplots(1, 1, figsize=(8/2.54, 5.0/2.54), layout='constrained')

width = 0.55
for order in ORDERS:
    vals = df_roi[df_roi['Order'] == order][TG_METRIC].dropna().values
    if len(vals) == 0:
        print(f"  Order {order}: no data"); continue
    color = ORDER_COLORS[order]
    ax.boxplot(
        vals, positions=[order], widths=width,
        patch_artist=True, showfliers=False,
        medianprops=dict(color='black', linewidth=0.7),
        boxprops=dict(facecolor=color, alpha=0.85, linewidth=0.4),
        whiskerprops=dict(linewidth=0.4),
        capprops=dict(linewidth=0.4),
    )
    np.random.seed(42 + order)
    jitter = np.random.uniform(-0.16, 0.16, len(vals))
    ax.scatter(order + jitter, vals,
               color=color, s=6, alpha=0.7,
               zorder=3, linewidths=0.2, edgecolors='white')
    print(f"  Order {order}: n={len(vals)}, mean={vals.mean():.3f}, median={np.median(vals):.3f}")

# Title with omnibus χ² result
if pd.isna(omn['p_fdr']):
    title_str = '(no test)'
    title_color = 'lightgray'
else:
    title_str = (f"$\chi^2$({omn['df_']}) = {omn['chi2']:.2f},   "
                  f"$p_{{FDR}}$ = {omn['p_fdr']:.3f}   {sig_label(omn['p_fdr'])}")
    title_color = 'red' if omn['p_fdr'] < 0.05 else 'black'
ax.set_title(title_str, color=title_color, fontsize=6, fontweight='normal')

ax.set_xticks(ORDERS)
ax.set_xticklabels([ORDER_LABELS[o] for o in ORDERS])
ax.set_xlim(0.4, max(ORDERS) + 0.6)
ax.set_xlabel('Session') # (1–3 = tVNS, 4 = sham)
ax.set_ylabel(f'{TG_METRIC.replace("_", " ")} ({TG_ROI.lower()})')

fig.suptitle(f'Baseline SO-spindle {TG_METRIC.replace("_", " ")} across session', y=1.04)

# Footnote
# fig.text(0.5, -0.03,
#          'Omnibus Wald χ² test (Order 1 = ref); FDR per metric.',
#          ha='center', fontsize=4.5, color='gray')

fig_path = f'figures/{exp_type}_baseline_consistency_{TG_METRIC}.png'
fig.savefig(fig_path)
plt.show()
print(f"\n  Saved: {fig_path}")

print("\nDONE")
