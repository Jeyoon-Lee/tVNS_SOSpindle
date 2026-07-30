# -*- coding: utf-8 -*-
"""
HRV Step 3 — Stage-matched analysis + figures (TB)
======================================================
Requires HRV_2_compute_stage_matched.py output: TB_HRV_stage_matched_DB.parquet

Analyses (all restricted to N2-matched HRV to control sleep-depth confound):
  A) Between-condition (tVNS vs sham) at each phase (BL / Stim 1 / Rec 1)
       - Mann-Whitney U on raw HRV values
  B) Within-condition trajectory (BL → Stim → Rec) per Condition
       - Paired Wilcoxon between adjacent phases + BL vs Rec

Figures:
  figures/TB_HRV_N2matched_trajectory.png     — BL vs Stim (both conditions overlaid)
  figures/TB_HRV_N2matched_BL_Stim_Rec.png    — 3-phase trajectory per Condition

Result CSV:
  Data/TB/TB_HRV_N2matched_stats.csv          — all Wilcoxon/Mann-Whitney results
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError:
    pass

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu
warnings.filterwarnings('ignore')

# ===== CONFIG =====
EXP_TYPE     = 'TB'
PARQ         = f'Data/{EXP_TYPE}/{EXP_TYPE}_HRV_stage_matched_DB.parquet'
TARGET_STAGE = 'N2'
PHASES       = ['baseline', 'stimulation 1', 'recovery 1']
PLABEL       = {'baseline': 'BL', 'stimulation 1': 'Stim', 'recovery 1': 'Rec'}
METRICS      = ['RMSSD', 'SDNN', 'MeanNN', 'pNN50']   # headline

# Sanity filters (mirror HRV_2)
MIN_N_RR    = 15
MAX_RMSSD_MS = 200
MAX_SDNN_MS  = 200

COND_COLORS = {'tVNS': '#C06C84', 'sham': '#355C7D'}

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
    'figure.titlesize': 11, 'figure.titleweight': 'bold',
})


def sig_marker(p):
    if pd.isna(p):   return ''
    if p < 0.001:    return '***'
    if p < 0.01:     return '**'
    if p < 0.05:     return '*'
    return ''


def paired_arrays(sub, metric, ph1, ph2):
    """Return two paired arrays (same subjects) for phase 1 and phase 2."""
    a = sub[sub.phase == ph1].set_index(['ID', 'Order'])[metric]
    b = sub[sub.phase == ph2].set_index(['ID', 'Order'])[metric]
    ci = a.index.intersection(b.index)
    av, bv = a.loc[ci].dropna(), b.loc[ci].dropna()
    ci2 = av.index.intersection(bv.index)
    return av.loc[ci2].values, bv.loc[ci2].values


# ===================================================================
# 1) Load + filter
# ===================================================================
print(f"=== HRV stage-matched analysis (TB, {TARGET_STAGE}) ===\n")
df = pd.read_parquet(PARQ)
df = df[df.n_RR_used >= MIN_N_RR].copy()
if 'RMSSD' in df.columns: df = df[df.RMSSD.isna() | (df.RMSSD <= MAX_RMSSD_MS)]
if 'SDNN'  in df.columns: df = df[df.SDNN.isna()  | (df.SDNN  <= MAX_SDNN_MS)]

n2 = df[df.sleep_stage == TARGET_STAGE].copy()
print(f"  N2-matched rows: {len(n2)}")
print(f"  Rows per (Condition × phase):")
print(n2.groupby(['Condition', 'phase']).size().unstack('phase', fill_value=0).to_string())
print()


# ===================================================================
# 2) [A] Between-condition (tVNS vs sham) at each phase — Mann-Whitney
# ===================================================================
print("[A] Between-condition Mann-Whitney (tVNS vs sham) at each phase (N2-matched):")
print(f"    {'Metric':<10}{'Phase':<14}{'sham_n':>7}{'sham_med':>10}"
      f"{'tVNS_n':>7}{'tVNS_med':>10}{'U_p':>10}{'sig':>5}")
between_rows = []
for m in METRICS:
    if m not in n2.columns: continue
    for ph in PHASES:
        sh = n2[(n2.phase == ph) & (n2.Condition == 'sham')][m].dropna().values
        tv = n2[(n2.phase == ph) & (n2.Condition == 'tVNS')][m].dropna().values
        if len(sh) < 3 or len(tv) < 5:
            p = np.nan
        else:
            try: _, p = mannwhitneyu(tv, sh, alternative='two-sided')
            except Exception: p = np.nan
        sig = sig_marker(p)
        print(f"    {m:<10}{PLABEL[ph]:<14}{len(sh):>7}"
              f"{(np.median(sh) if len(sh) else np.nan):>10.3f}"
              f"{len(tv):>7}{(np.median(tv) if len(tv) else np.nan):>10.3f}"
              f"{p:>10.4f}{sig:>5}")
        between_rows.append(dict(analysis='between', metric=m, phase=PLABEL[ph],
                                 sham_n=len(sh), sham_med=float(np.median(sh)) if len(sh) else np.nan,
                                 tVNS_n=len(tv), tVNS_med=float(np.median(tv)) if len(tv) else np.nan,
                                 pval=p, sig=sig))


# ===================================================================
# 3) [B] Within-condition trajectory (BL → Stim → Rec) — paired Wilcoxon
# ===================================================================
print(f"\n[B] Within-condition paired Wilcoxon (BL → Stim → Rec, N2-matched):")
print(f"    {'Cond':<6}{'Metric':<10}{'Pair':<14}{'n_pair':>8}{'delta':>10}{'wlx_p':>10}{'sig':>5}")
within_rows = []
PAIRS = [('baseline', 'stimulation 1'),
         ('stimulation 1', 'recovery 1'),
         ('baseline', 'recovery 1')]

for cn in ['tVNS', 'sham']:
    sub = n2[n2.Condition == cn]
    for m in METRICS:
        if m not in sub.columns: continue
        for ph1, ph2 in PAIRS:
            a, b = paired_arrays(sub, m, ph1, ph2)
            if len(a) < 3:
                print(f"    {cn:<6}{m:<10}{f'{PLABEL[ph1]}→{PLABEL[ph2]}':<14}"
                      f"{len(a):>8}{'--':>10}{'--':>10}{'low_n':>5}")
                within_rows.append(dict(analysis='within', condition=cn, metric=m,
                                        pair=f'{PLABEL[ph1]}→{PLABEL[ph2]}',
                                        n_pair=len(a), delta=np.nan, pval=np.nan, sig='low_n'))
                continue
            try: _, p = wilcoxon(b, a)
            except Exception: p = np.nan
            sig = sig_marker(p)
            delta = (b - a).mean()
            print(f"    {cn:<6}{m:<10}{f'{PLABEL[ph1]}→{PLABEL[ph2]}':<14}"
                  f"{len(a):>8}{delta:>+10.3f}{p:>10.4f}{sig:>5}")
            within_rows.append(dict(analysis='within', condition=cn, metric=m,
                                    pair=f'{PLABEL[ph1]}→{PLABEL[ph2]}',
                                    n_pair=len(a), delta=float(delta), pval=p, sig=sig))

# Save all stats
all_rows = between_rows + within_rows
pd.DataFrame(all_rows).to_csv(f'Data/{EXP_TYPE}/{EXP_TYPE}_HRV_N2matched_stats.csv', index=False)
print(f"\n  Saved: Data/{EXP_TYPE}/{EXP_TYPE}_HRV_N2matched_stats.csv")


# ===================================================================
# 4) Figure 1 — BL vs Stim (both conditions, N2-matched)
# ===================================================================
print("\n[Fig 1] BL vs Stim per Condition ...")
fig, axes = plt.subplots(1, len(METRICS), figsize=(3.4*len(METRICS), 4), constrained_layout=True)
for ax, m in zip(axes, METRICS):
    if m not in n2.columns: ax.axis('off'); continue
    for cn, off in [('sham', -0.15), ('tVNS', +0.15)]:
        c = COND_COLORS[cn]
        sub = n2[n2.Condition == cn]
        bs, st = paired_arrays(sub, m, 'baseline', 'stimulation 1')
        for i in range(len(bs)):
            ax.plot([0+off, 1+off], [bs[i], st[i]], color=c, alpha=0.2, lw=0.7, zorder=1)
        for xp, vals in [(0+off, bs), (1+off, st)]:
            if len(vals) == 0: continue
            m_v = vals.mean(); se = vals.std(ddof=1)/np.sqrt(len(vals)) if len(vals) > 1 else 0
            ax.errorbar(xp, m_v, yerr=se, marker='D', markersize=8, color='black',
                        markerfacecolor=c, markeredgecolor='black', markeredgewidth=0.6,
                        capsize=4, capthick=0.8, elinewidth=0.9, zorder=4)
        ax.plot([0+off, 1+off], [bs.mean() if len(bs) else np.nan,
                                  st.mean() if len(st) else np.nan],
                color=c, linewidth=2.0, zorder=3, label=f'{cn} (n={len(bs)})')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['BL', 'Stim 1'], fontsize=9)
    ax.set_xlim(-0.5, 1.5); ax.set_title(m, fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc='best')

fig.suptitle(f'Sleep-stage-matched (N2) HRV: Baseline → Stim per Condition (mean ± SE)',
             fontsize=11, fontweight='bold', y=1.03)
Path('figures').mkdir(exist_ok=True)
fig.savefig('figures/TB_HRV_N2matched_trajectory.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("  Saved: figures/TB_HRV_N2matched_trajectory.png")


# ===================================================================
# 5) Figure 2 — BL → Stim → Rec (3-phase trajectory, N2-matched)
# ===================================================================
print("\n[Fig 2] BL → Stim → Rec per Condition ...")
fig, axes = plt.subplots(1, len(METRICS), figsize=(3.5*len(METRICS), 4), constrained_layout=True)
for ax, m in zip(axes, METRICS):
    if m not in n2.columns: ax.axis('off'); continue
    for cn, off in [('sham', -0.14), ('tVNS', +0.14)]:
        c = COND_COLORS[cn]
        pv = n2[n2.Condition == cn].pivot_table(
            index=['ID', 'Order'], columns='phase', values=m)
        pv_full = pv[PHASES].dropna()
        for i in range(len(pv_full)):
            ax.plot([0+off, 1+off, 2+off], pv_full.iloc[i].values,
                    color=c, alpha=0.15, lw=0.6, zorder=1)
        means = pv_full.mean().values
        sems  = pv_full.std(ddof=1).values / np.sqrt(len(pv_full)) if len(pv_full) > 1 else np.zeros(3)
        for xp, m_v, se in zip([0+off, 1+off, 2+off], means, sems):
            ax.errorbar(xp, m_v, yerr=se, marker='D', markersize=7, color='black',
                        markerfacecolor=c, markeredgecolor='black', markeredgewidth=0.5,
                        capsize=3.5, capthick=0.8, elinewidth=0.9, zorder=4)
        ax.plot([0+off, 1+off, 2+off], means, color=c, linewidth=2.0, zorder=3,
                label=f'{cn} (n={len(pv_full)})')
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['BL', 'Stim', 'Rec'], fontsize=9)
    ax.set_xlim(-0.5, 2.5); ax.set_title(m, fontsize=10, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc='best')

fig.suptitle(f'Sleep-stage-matched (N2) HRV trajectory: Baseline → Stim → Recovery per Condition',
             fontsize=11, fontweight='bold', y=1.03)
fig.savefig('figures/TB_HRV_N2matched_BL_Stim_Rec.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("  Saved: figures/TB_HRV_N2matched_BL_Stim_Rec.png")

print("\nDONE")
