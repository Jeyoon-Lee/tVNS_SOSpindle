# -*- coding: utf-8 -*-
"""
R2 Forest Plot — SO-spindle Specificity at Parietal × Stim 1
==============================================================
Show that of all SO-spindle related metrics, only the coupling-
reallocation indices are significantly modulated by tVNS, and that this
reallocation is visible from BOTH the SO and the spindle reference frame.

Metrics tested (per-subject diff = stim 1 − baseline, then
LMM diff ~ Condition + (1|ID)); FDR over all metrics:

  SO-referenced (count / ratio relative to SOs):
    1) coupled_ratio        — n_coupled / n_SO              (primary)
    2) coupled_density      — n_coupled / min
    3) n_uncoupled          — n_SO − n_coupled              (count)
    4) uncoupled_density    — n_uncoupled / min
    5) SO_density           — n_SO / min
    6) n_coupled            — count (SO-coupling events, 1 / SO)

  Spindle-referenced (count / ratio relative to spindles):
    7) coupled_spindle_ratio     — n_coupled / n_spindle
    8) n_uncoupled_spindle       — n_spindle − n_coupled    (count)
    9) uncoupled_spindle_density — (n_spindle − n_coupled) / min
   10) spindle_density           — n_spindle / min

  Phase:
   11) MRL (coupled strength, MVL)

NOTE on n_coupled: coupling detection records one event per SO (the
single highest-RMS up-state spindle within that SO), so n_coupled counts
SOs that recruited a spindle AND, equivalently, the distinct spindles
that were recruited. coupled_ratio and coupled_spindle_ratio therefore
share the n_coupled numerator and are correlated views of one
reallocation process, not independent effects.

Display: Cohen's d (= β_LMM / SD(diff)) with 95% CI.
Source:  Data/TB/TB_SOSpindle_180_DB.parquet
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')

from utils.eeg_utils.config import EEG_CFG

# ===== CONFIG =====
exp_type   = 'TB'
TG_ROI     = 'Parietal'
ROI_CHS    = EEG_CFG.ROI[TG_ROI]    # ['P3','P4']
BS_STAGE   = 'baseline'
TG_STAGE   = 'stimulation 1'
MIN_N_SO   = 10                     # 분석 일관성 (v2 LMM과 동일)

PARQ = f'Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet'

# (display_label, column_name, frame)
METRIC_DEFS = [
    ('Coupled ratio',             'coupled_ratio',             'SO-referenced'),
    ('Coupled density',           'coupled_density',           'SO-referenced'),
    ('Uncoupled SO count',        'n_uncoupled',               'SO-referenced'),
    ('Uncoupled SO density',      'uncoupled_density',         'SO-referenced'),
    ('SO density',                'SO_density',                'SO-referenced'),
    ('Coupled SO count',          'n_coupled',                 'SO-referenced'),
    ('Coupled spindle ratio',     'coupled_spindle_ratio',     'Spindle-referenced'),
    ('Uncoupled spindle count',   'n_uncoupled_spindle',       'Spindle-referenced'),
    ('Uncoupled spindle density', 'uncoupled_spindle_density', 'Spindle-referenced'),
    ('Spindle density',           'spindle_density',           'Spindle-referenced'),
    ('Mean resultant length',    'MRL',                       'Phase'),
]
FRAME_ORDER = ['SO-referenced', 'Spindle-referenced', 'Phase']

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
    'ytick.labelsize': 6,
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

def sig_marker(p):
    if pd.isna(p): return ''
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''

# ===================================================================
# 1) Load parquet, derive metrics
# ===================================================================
print(f"=== R2 Specificity Forest ({exp_type}, {TG_ROI} × {TG_STAGE}) ===\n")
print("[1] Loading parquet ...")
df = pd.read_parquet(PARQ)
df = df[df.ch.isin(ROI_CHS) &
        df.stage.isin([BS_STAGE, TG_STAGE]) &
        (df.n_SO >= MIN_N_SO)].copy()
df['Condition'] = df['Order'].apply(lambda x: 'sham' if x == 4 else 'tVNS')

_dur = df['duration_sec'] / 60
# SO-referenced
df['n_uncoupled']        = df['n_SO'] - df['n_coupled']
df['SO_density']         = df['n_SO']        / _dur
df['coupled_density']    = df['n_coupled']   / _dur
df['uncoupled_density']  = df['n_uncoupled'] / _dur
# Spindle-referenced
df['spindle_density']          = df['n_spindle'] / _dur
df['n_uncoupled_spindle']      = df['n_spindle'] - df['n_coupled']
df['coupled_spindle_ratio']    = df['n_coupled'] / df['n_spindle'].replace(0, np.nan)
df['uncoupled_spindle_density']= df['n_uncoupled_spindle'] / _dur

print(f"  Filtered rows: {len(df):,}")
print(f"  Subjects: tVNS={df[df.Condition=='tVNS']['ID'].nunique()}, "
      f"sham={df[df.Condition=='sham']['ID'].nunique()}")

# ===================================================================
# 2) Per (ID, Order, Condition) ROI mean → diff (stim − baseline)
#    Then LMM: diff ~ Condition + (1|ID)
# ===================================================================
print("\n[2] Running interaction LMMs (diff ~ Condition + (1|ID)) ...")

def diff_table(df, metric):
    """ROI mean → diff per (ID, Order, Condition)."""
    roi = (df.groupby(['ID','Order','Condition','stage'])[metric]
              .mean().reset_index())
    bs  = roi[roi.stage == BS_STAGE].set_index(['ID','Order','Condition'])[metric].rename('bs')
    stg = roi[roi.stage == TG_STAGE].copy()
    stg = stg.join(bs, on=['ID','Order','Condition'])
    stg['diff'] = stg[metric] - stg['bs']
    return stg.dropna(subset=['diff'])

results = []
for label, col, frame in METRIC_DEFS:
    d = diff_table(df, col)
    if len(d) < 5:
        print(f"  {label}: too few obs (n={len(d)})"); continue
    n_obs   = len(d)
    n_subj  = d.ID.nunique()
    sd_diff = float(d['diff'].std(ddof=1))
    if not np.isfinite(sd_diff) or sd_diff == 0:
        print(f"  {label}: SD(diff) invalid"); continue

    md = None
    for meth in ['lbfgs','bfgs','powell','nm']:
        try:
            md = smf.mixedlm("diff ~ C(Condition, Treatment(reference='sham'))",
                              data=d, groups=d['ID']).fit(method=meth, disp=False)
            break
        except Exception:
            continue
    if md is None:
        print(f"  {label}: LMM failed"); continue

    term = "C(Condition, Treatment(reference='sham'))[T.tVNS]"
    if term not in md.params.index:
        print(f"  {label}: term not found"); continue
    coef = float(md.params[term])
    se   = float(md.bse[term])
    z    = float(md.tvalues[term])
    p    = float(md.pvalues[term])

    d_eff   = coef / sd_diff
    d_se    = se   / sd_diff
    d_ci_lo = d_eff - 1.96 * d_se
    d_ci_hi = d_eff + 1.96 * d_se

    results.append(dict(
        label=label, col=col, frame=frame, n_obs=n_obs, n_subj=n_subj,
        coef=coef, se=se, z=z, pval=p, sd_diff=sd_diff,
        cohens_d=d_eff, d_se=d_se, d_ci_lo=d_ci_lo, d_ci_hi=d_ci_hi,
    ))

# FDR across ALL metrics (single family)
pvals = [r['pval'] for r in results]
_, pvals_fdr, _, _ = multipletests(pvals, alpha=0.05, method='fdr_bh')
for r, pf in zip(results, pvals_fdr):
    r['pval_fdr'] = pf
    r['sig_fdr']  = pf < 0.05

# Order results by frame (preserve METRIC_DEFS order within frame)
results = sorted(results, key=lambda r: (FRAME_ORDER.index(r['frame']),
                                         [m[1] for m in METRIC_DEFS].index(r['col'])))

# Print summary table
print("\n--- Forest plot data (Cohen's d = β / SD(diff)), FDR over all metrics ---")
print(f"{'Metric':<26}{'frame':<20}{'n':>4}{'β':>11}{'p':>9}{'p_FDR':>9}{'sig':>5}{'d':>8}{'95% CI':>20}")
print('-'*120)
for r in results:
    sig = sig_marker(r['pval_fdr'])
    print(f"{r['label']:<26}{r['frame']:<20}{r['n_obs']:>4}"
          f"{r['coef']:>+11.4f}{r['pval']:>9.4f}{r['pval_fdr']:>9.4f}"
          f"{sig:>5}{r['cohens_d']:>+8.3f}  [{r['d_ci_lo']:+5.2f}, {r['d_ci_hi']:+5.2f}]")

# ===================================================================
# 3) Forest plot — grouped by reference frame
# ===================================================================
print("\n[3] Drawing grouped forest plot ...")
n = len(results)

# Assign y positions top→bottom with a gap between frames
GAP = 0.9
y_top_down = []
cur = 0.0
prev_frame = None
for r in results:
    if prev_frame is not None and r['frame'] != prev_frame:
        cur += GAP
    y_top_down.append(cur)
    cur += 1.0
    prev_frame = r['frame']
ymax = max(y_top_down)
y_positions = [ymax - yy for yy in y_top_down]   # invert: first = top

fig, ax = plt.subplots(1, 1, figsize=(8.2/2.54, (2.0 + 0.42 * (n + 2))/2.54),
                        layout='constrained')

all_lo = min(r['d_ci_lo'] for r in results)
all_hi = max(r['d_ci_hi'] for r in results)
xspan  = all_hi - all_lo

FRAME_COLOR = {'SO-referenced': '#2A6F77',
               'Spindle-referenced': '#B5651D',
               'Phase': '#666666'}

for ypos, r in zip(y_positions, results):
    sig_c = '#C44E52' if r['sig_fdr'] else '#999999'
    fc    = '#C44E52' if r['sig_fdr'] else 'white'
    ax.plot([r['d_ci_lo'], r['d_ci_hi']], [ypos, ypos],
             color=sig_c, linewidth=0.9, solid_capstyle='round')
    cap_h = 0.18
    for x_end in (r['d_ci_lo'], r['d_ci_hi']):
        ax.plot([x_end, x_end], [ypos - cap_h, ypos + cap_h],
                 color=sig_c, linewidth=0.9)
    ax.plot(r['cohens_d'], ypos, marker='o', markersize=6,
             markerfacecolor=fc, markeredgecolor=sig_c, markeredgewidth=0.9,
             zorder=3)
    sig = sig_marker(r['pval_fdr'])
    if sig:
        ax.text(r['d_ci_hi'] + xspan * 0.04, ypos, sig,
                fontsize=9, color='#C44E52', va='center', ha='left',
                fontweight='bold')

# Group separators + labels
xleft = all_lo - xspan * 0.12
for fr in FRAME_ORDER:
    ys = [yp for yp, r in zip(y_positions, results) if r['frame'] == fr]
    if not ys:
        continue
    ytop = max(ys)
    ax.text(xleft, ytop + 0.62, fr, fontsize=5.5, style='italic',
            color=FRAME_COLOR[fr], va='bottom', ha='left', fontweight='bold')

ax.axvline(0, color='gray', linewidth=0.5, linestyle='--', alpha=0.7)

ax.set_yticks(y_positions)
ax.set_yticklabels([r['label'] for r in results])
for tick, r in zip(ax.get_yticklabels(), results):
    tick.set_color(FRAME_COLOR[r['frame']])
ax.set_ylim(min(y_positions) - 0.7, max(y_positions) + 1.3)

ax.set_xlabel("Standardized effect size  Cohen's d  (β / SD$_{diff}$)", fontsize=6)
ax.set_xlim(all_lo - xspan * 0.14, all_hi + xspan * 0.22)

fig.suptitle(f'tcVNS vs sham: SO-Spindle metrics (parietal, stimulation phase)',
              fontsize=7, y=1.06)

import os
os.makedirs('figures', exist_ok=True)
fig_path = f'figures/{exp_type}_R2_specificity_forest.png'
fig.savefig(fig_path)
plt.show()
print(f"  Saved: {fig_path}")

# Save table
res_tbl = pd.DataFrame(results)
res_tbl = res_tbl[['label','col','frame','n_obs','n_subj','coef','se','z','pval',
                   'pval_fdr','sig_fdr','sd_diff','cohens_d','d_se','d_ci_lo','d_ci_hi']]
csv_path = f'Data/{exp_type}/{exp_type}_R2_specificity_table.csv'
res_tbl.to_csv(csv_path, index=False)
print(f"  Saved: {csv_path}")
print("\nDONE")
