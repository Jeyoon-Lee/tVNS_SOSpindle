# -*- coding: utf-8 -*-
"""
R3 — Tertile paired-dot (slope) plot
=======================================
Each subject (who has both conditions in a given tertile) is shown as a
line from sham → tVNS. Direction-colored: up=green, down=red, flat=gray.
Mean ± 95% CI overlay per condition.
Star on tertile that is FDR-sig (from per-tertile GEE).

Hypothesis check:
  - Small / Large : lines balanced up/down (no clear shift)
  - Medium        : lines predominantly UP (selective tVNS effect)
"""
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

import warnings, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy import stats
warnings.filterwarnings('ignore')

# ===== CONFIG =====
exp_type        = 'TB'
MIN_EVENTS_SESS = 16
TERTILE_EDGES   = [0, 0.33, 0.66, 1.001]
TERTILE_LABELS  = ['Small', 'Medium', 'Large']

UP_COLOR    = '#2A9D8F'   # green for tVNS > sham
DOWN_COLOR  = '#E76F51'   # red for tVNS < sham
FLAT_COLOR  = '#AAAAAA'
COND_COLORS = {'tVNS':'#FFCCBB','sham':'#003B46'}
COND_EDGES  = {'tVNS':'#A85C4C','sham':'#003B46'}

CSV_EVT = f'Data/{exp_type}/TB_F1_threshold_per_SO_event.csv'

plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial','Helvetica','DejaVu Sans'],
    'font.size': 6, 'axes.labelsize': 6, 'axes.titlesize': 6.5,
    'axes.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 2, 'ytick.major.size': 2,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'lines.linewidth': 0.6,
    'legend.fontsize': 5.5, 'legend.frameon': False,
    'figure.titlesize': 7, 'figure.titleweight': 'bold',
})

def sig_marker(p):
    if pd.isna(p): return 'ns'
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'

# ===== Load + tertile =====
print(f"=== R3 Tertile paired-dot plot ===\n")
df = pd.read_csv(CSV_EVT)
df = df[df.stage == 'stimulation 1'].copy()
df['coupled_int'] = df['coupled'].astype(int)
sess = df.groupby(['ID','Order','ch']).size().rename('n').reset_index()
sess_ok = sess[sess.n >= MIN_EVENTS_SESS][['ID','Order','ch']]
df = df.merge(sess_ok, on=['ID','Order','ch'])
df['amp_pct'] = df.groupby(['ID','Order','ch'])['amp_uV'].rank(pct=True, method='average')
df['cat'] = pd.cut(df.amp_pct, bins=TERTILE_EDGES, labels=TERTILE_LABELS,
                    include_lowest=True, right=True)
print(f"  Events: {len(df):,}  Sessions: {len(sess_ok)}  Subjects: {df.ID.nunique()}")

# ===== Per-tertile GEE for sig markers =====
print(f"\n[1] Per-tertile GEE (for sig markers)")
gee_rows = []
pvals = []
for cat in TERTILE_LABELS:
    sub = df[df.cat == cat]
    try:
        m = smf.gee("coupled_int ~ C(Condition, Treatment('sham'))",
                     groups='ID', data=sub,
                     family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        term = "C(Condition, Treatment('sham'))[T.tVNS]"
        b = float(m.params[term]); p = float(m.pvalues[term]); OR = float(np.exp(b))
    except Exception:
        b, p, OR = np.nan, np.nan, np.nan
    gee_rows.append(dict(cat=cat, beta=b, OR=OR, pval=p))
    pvals.append(p)
pf = np.full(3, np.nan)
valid = [i for i,p in enumerate(pvals) if pd.notna(p)]
if valid:
    _, pf_v, _, _ = multipletests([pvals[i] for i in valid], alpha=0.05, method='fdr_bh')
    for i, v in zip(valid, pf_v):
        pf[i] = v
for i, r in enumerate(gee_rows):
    r['pval_fdr'] = pf[i]
gee_lookup = {r['cat']: r for r in gee_rows}
for r in gee_rows:
    print(f"  {r['cat']:<8}  OR={r['OR']:.2f}  p_raw={r['pval']:.4f}  p_FDR={r['pval_fdr']:.4f}")

# ===== Per-subject, per-tertile, per-condition =====
print(f"\n[2] Building per-subject paired data ...")
subj_tab = (df.groupby(['ID','Condition','cat'], observed=True)
              .agg(p_coupled=('coupled_int','mean'),
                   n=('coupled_int','count'))
              .reset_index())

# Pivot to wide so each subject has both conditions per tertile
wide = subj_tab.pivot_table(index=['ID','cat'], columns='Condition', values='p_coupled', observed=True).reset_index()
# Keep only rows where BOTH conditions present
wide_both = wide.dropna(subset=['tVNS','sham']).copy()
wide_both['delta'] = wide_both['tVNS'] - wide_both['sham']
print(f"  Per-tertile paired observations:")
for cat in TERTILE_LABELS:
    sub = wide_both[wide_both.cat == cat]
    n_up = (sub.delta > 0).sum()
    n_dn = (sub.delta < 0).sum()
    n_eq = (sub.delta == 0).sum()
    rate_up = n_up / len(sub) if len(sub) else np.nan
    print(f"    {cat:<8}: n_pair={len(sub):3d}  up={n_up}  down={n_dn}  flat={n_eq}  "
          f"({rate_up*100:.0f}% up)")

# ===================================================================
# Plot — paired-dot per tertile
# ===================================================================
print(f"\n[3] Drawing paired-dot plot ...")
fig, ax = plt.subplots(1, 1, figsize=(7.5/2.54, 5.5/2.54), layout='constrained')

group_w  = 1.0
within_w = 0.30   # gap between sham/tVNS within a tertile
group_x  = np.arange(len(TERTILE_LABELS)) * 1.2

# Plot per tertile
for gi, cat in enumerate(TERTILE_LABELS):
    sub = wide_both[wide_both.cat == cat].sort_values('delta')
    x_s = group_x[gi] - within_w/2
    x_t = group_x[gi] + within_w/2

    # Lines
    for _, row in sub.iterrows():
        if row.delta > 0:
            color = UP_COLOR; alpha = 0.45
        elif row.delta < 0:
            color = DOWN_COLOR; alpha = 0.40
        else:
            color = FLAT_COLOR; alpha = 0.35
        ax.plot([x_s, x_t], [row.sham, row.tVNS],
                 color=color, linewidth=0.5, alpha=alpha, zorder=2)
        ax.scatter([x_s, x_t], [row.sham, row.tVNS],
                    s=4, color=color, alpha=0.6, zorder=3, edgecolor='white', linewidth=0.2)

    # Group means with 95% CI
    for cond, x in [('sham', x_s), ('tVNS', x_t)]:
        vals = sub[cond].values
        m_v = vals.mean(); se_v = vals.std(ddof=1) / np.sqrt(len(vals))
        ci_lo = m_v - 1.96 * se_v; ci_hi = m_v + 1.96 * se_v
        ax.errorbar(x, m_v, yerr=[[m_v-ci_lo],[ci_hi-m_v]],
                     marker='D', markersize=4, color='black',
                     markerfacecolor=COND_COLORS[cond], markeredgecolor='black',
                     markeredgewidth=0.6, capsize=2.5, capthick=0.5,
                     elinewidth=0.6, zorder=5)

    # Sig marker
    r = gee_lookup[cat]
    sig_str = sig_marker(r['pval_fdr'])
    is_sig = r['pval_fdr'] < 0.05
    color_sig = '#C44E52' if is_sig else 'gray'
    fontsize = 11 if is_sig else 7
    fontweight = 'bold' if is_sig else 'normal'
    # Bracket
    y_top = max(sub.sham.max(), sub.tVNS.max()) * 1.05
    ax.plot([x_s, x_s, x_t, x_t], [y_top, y_top*1.03, y_top*1.03, y_top],
             color=color_sig, linewidth=0.5)
    ax.text(group_x[gi], y_top*1.07, sig_str,
             ha='center', va='bottom', fontsize=fontsize,
             fontweight=fontweight, color=color_sig)
    # OR + p annotation below
    # ax.text(group_x[gi], -0.02, f"OR={r['OR']:.2f}\n$p_{{FDR}}$={r['pval_fdr']:.3f}\n"
    #          f"({(sub.delta>0).sum()}/{len(sub)} ↑)",
    #          ha='center', va='top', fontsize=4.5, color=color_sig,
    #          transform=ax.get_xaxis_transform(),
    #          bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
    #                    edgecolor='lightgray', linewidth=0.3) if is_sig else None)

# Aesthetics
ax.set_xticks(group_x)
ax.set_xticklabels(TERTILE_LABELS)
ax.set_xlabel('SO amp percentile tertile  (within each: sham → tVNS)', fontsize=6)
ax.set_ylabel('P(coupled)', fontsize=6)

# Legend (custom)
from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0],[0], color=UP_COLOR,   linewidth=1.0, label='tVNS > sham'),
    Line2D([0],[0], color=DOWN_COLOR, linewidth=1.0, label='tVNS < sham'),
    Line2D([0],[0], color=FLAT_COLOR, linewidth=1.0, label='no change'),
    Line2D([0],[0], marker='D', linestyle='', color='black',
            markersize=4, label='Mean ± 95% CI'),
]
# ax.legend(handles=legend_elems, fontsize=5, loc='upper left')

# Adjust y-limits to accommodate annotations
y_max = wide_both[['sham','tVNS']].max().max()
ax.set_ylim(-0.05, y_max * 1.20)

fig.suptitle('Per-subject paired-dot plot per tertile',
              fontsize=7, y=1.06)

import os
os.makedirs('figures', exist_ok=True)
fig_path = f'figures/{exp_type}_R3_tertile_paired_dot.png'
fig.savefig(fig_path)
plt.show()
print(f"  Saved: {fig_path}")

# Save table
wide_both.to_csv(f'Data/{exp_type}/{exp_type}_R3_tertile_paired.csv', index=False)
print(f"  Saved: Data/{exp_type}/{exp_type}_R3_tertile_paired.csv")
print('\nDONE')
