# -*- coding: utf-8 -*-
"""
R3 — Threshold lowering with within-session normalized SO amplitude
=====================================================================
Motivation: Absolute SO amplitude (µV) varies across sessions/subjects due to
impedance, electrode-skin contact, anatomy. Per-session percentile rank
normalization removes this scaling factor and lets us compare RELATIVE
SO size within each session.

For each (ID, Order, ch), compute amp percentile rank → per-event amp_pct ∈ [0,1].
Then bin amp_pct in 10 bins of 0.1, run per-bin GEE binomial:
  coupled ~ Condition + cluster=ID

Visualization:
  - Subject-level mean P(coupled) per condition (subject-level errorbars)
  - Stars from per-bin GEE (raw + FDR)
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
warnings.filterwarnings('ignore')

# ===== CONFIG =====
exp_type   = 'TB'
COND_COLORS = {'tVNS':'#FFCCBB','sham':'#003B46'}
COND_EDGES  = {'tVNS':'#A85C4C','sham':'#003B46'}

N_BINS          = 16
MIN_EVENTS_SESS = 16   # min events per session (for stable percentile rank)
MIN_EVENTS_SUBJ = 3
MIN_N_SUBJ      = 3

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
    'lines.linewidth': 0.8,
    'legend.fontsize': 5.5, 'legend.frameon': False,
    'figure.titlesize': 7, 'figure.titleweight': 'bold',
})

def sig_marker(p):
    if pd.isna(p): return ''
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''

# ===== Load and normalize amp =====
print(f"=== R3 Threshold (within-session normalized) ===\n")
df = pd.read_csv(CSV_EVT)
df = df[df.stage == 'stimulation 1'].copy()
df['coupled_int'] = df['coupled'].astype(int)
print(f"  Total stim 1 events: {len(df):,}")
print(f"  ch: {df.ch.unique()}, Conditions: {df.Condition.unique()}")

# Filter sessions with enough events for stable percentile rank
sess_counts = df.groupby(['ID','Order','ch']).size().rename('n_sess').reset_index()
n_sess_before = len(sess_counts)
sess_counts = sess_counts[sess_counts.n_sess >= MIN_EVENTS_SESS]
print(f"  Sessions: {n_sess_before} → {len(sess_counts)} (≥{MIN_EVENTS_SESS} events)")
df = df.merge(sess_counts[['ID','Order','ch']], on=['ID','Order','ch'])
print(f"  Events after session filter: {len(df):,}")

# Compute per-session percentile rank
df['amp_pct'] = df.groupby(['ID','Order','ch'])['amp_uV'].rank(pct=True, method='average')

# Define bins
bin_edges = np.linspace(0, 1, N_BINS + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
df['bin'] = pd.cut(df.amp_pct, bins=bin_edges, labels=bin_centers,
                    include_lowest=True, right=True).astype(float)

print(f"\n  Percentile bins: {N_BINS} bins of {1/N_BINS:.1f}")
print(f"  Sample distribution per bin:")
ev_per_bin = df.groupby(['Condition','bin']).size().unstack(fill_value=0)
print(ev_per_bin.to_string())

# ===== Per-bin GEE =====
print(f"\n[1] Running per-bin GEE binomial (subject cluster) ...")
print(f"{'bin_pct':>8}{'n_t':>7}{'n_s':>7}{'β':>9}{'OR':>7}{'p_raw':>10}{'p_FDR':>10}")
gee_rows = []
for bc in bin_centers:
    sub = df[df.bin == bc]
    n_t = (sub.Condition == 'tVNS').sum()
    n_s = (sub.Condition == 'sham').sum()
    if n_t < 30 or n_s < 30:
        continue
    try:
        m = smf.gee("coupled_int ~ C(Condition, Treatment('sham'))",
                     groups='ID', data=sub,
                     family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        term = "C(Condition, Treatment('sham'))[T.tVNS]"
        b = float(m.params[term]); p = float(m.pvalues[term])
        gee_rows.append(dict(bin_pct=bc, n_tVNS=n_t, n_sham=n_s,
                              beta=b, OR=float(np.exp(b)), pval=p))
    except Exception as e:
        gee_rows.append(dict(bin_pct=bc, n_tVNS=n_t, n_sham=n_s,
                              beta=np.nan, OR=np.nan, pval=np.nan))

gee_df = pd.DataFrame(gee_rows)
gee_df = gee_df[~np.isinf(gee_df.OR)].copy()
mask = gee_df.pval.notna()
if mask.sum() > 0:
    _, pf, _, _ = multipletests(gee_df.loc[mask, 'pval'].values,
                                  alpha=0.05, method='fdr_bh')
    gee_df.loc[mask, 'pval_fdr'] = pf
else:
    gee_df['pval_fdr'] = np.nan

for _, r in gee_df.iterrows():
    sig_raw = sig_marker(r.pval); sig_fdr = sig_marker(r.pval_fdr)
    fdr_flag = ' ☆' if pd.notna(r.pval_fdr) and r.pval_fdr<0.05 else ''
    print(f"  {r.bin_pct:>5.2f}{int(r.n_tVNS):>7}{int(r.n_sham):>7}"
          f"{r.beta:>+9.3f}{r.OR:>7.2f}{r.pval:>9.4f} {sig_raw:>2}{r.pval_fdr:>9.4f} {sig_fdr:>2}{fdr_flag}")

# ===== Subject-level per-bin × condition mean =====
print(f"\n[2] Computing subject-level per-bin means ...")
subj_bin = (df.groupby(['ID','Condition','bin'])
              .agg(n_events=('coupled_int','count'),
                   p_coupled=('coupled_int','mean'))
              .reset_index())
subj_bin = subj_bin[subj_bin.n_events >= MIN_EVENTS_SUBJ].copy()
agg = (subj_bin.groupby(['Condition','bin'])
                 .agg(n_subj=('p_coupled','count'),
                      mean=('p_coupled','mean'),
                      sd=('p_coupled','std'))
                 .reset_index())
agg['se']    = agg['sd'] / np.sqrt(agg['n_subj'])
viable = agg[agg.n_subj >= MIN_N_SUBJ]
print(f"  bin × condition with n_subj>={MIN_N_SUBJ}:")
piv = viable.pivot(index='bin', columns='Condition', values='n_subj').fillna(0).astype(int)
print(piv.to_string())

gee_lookup = gee_df.set_index('bin_pct')

# ===================================================================
# Plot
# ===================================================================
print("\n[3] Drawing figure ...")
fig, ax = plt.subplots(1, 1, figsize=(7.5/2.54, 5.5/2.54), layout='constrained')

for cond in ['sham', 'tVNS']:
    sub = viable[viable.Condition == cond].sort_values('bin')
    color = COND_EDGES[cond]; fc = COND_COLORS[cond]
    ax.errorbar(sub.bin, sub['mean'], yerr=sub.se,
                marker='o', markersize=3.0,
                markerfacecolor=fc, markeredgecolor=color, markeredgewidth=0.6,
                color=color, linewidth=1.0,
                capsize=1.5, capthick=0.5, elinewidth=0.5,
                label=cond, zorder=3 if cond=='tVNS' else 2)

# Stars
y_top = (viable['mean'] + viable.se).max()
y_star_raw = y_top * 1.10
y_star_fdr = y_top * 1.20
for bc in bin_centers:
    if bc not in gee_lookup.index: continue
    r = gee_lookup.loc[bc]
    sig_raw = sig_marker(r.pval); sig_fdr = sig_marker(r.pval_fdr)
    if sig_raw:
        ax.text(bc, y_star_raw, sig_raw, ha='center', va='bottom',
                 fontsize=7, color='black', fontweight='bold')
    if sig_fdr:
        ax.text(bc, y_star_fdr, sig_fdr, ha='center', va='bottom',
                 fontsize=7, color='red', fontweight='bold')

ax.set_xlabel('SO amplitude — within-session percentile (1=largest)', fontsize=6)
ax.set_ylabel('P(coupled) — subject-level mean', fontsize=6)
ax.set_xlim(0, 1)
ax.set_ylim(0, max(0.4, y_star_fdr * 1.10))
ax.legend(loc='upper left')

fig.suptitle(
    'within-session normalized amplitude\n'
    'Black * = raw GEE p<0.05  |  Red * = FDR p<0.05',
    fontsize=6.5, y=1.06)

# fig.text(0.5, -0.03,
#          f'Per-session amp percentile rank.  GEE: coupled ~ Condition, cluster=ID, '
#          f'binomial logit.  Errorbar = subject-level SE.',
#          ha='center', fontsize=4.5, color='gray')

import os
os.makedirs('figures', exist_ok=True)
fig_path = f'figures/{exp_type}_R3_threshold_normalized.png'
fig.savefig(fig_path)
plt.show()
print(f"  Saved: {fig_path}")

agg.to_csv(f'Data/{exp_type}/{exp_type}_R3_threshold_normalized_subjlevel.csv', index=False)
gee_df.to_csv(f'Data/{exp_type}/{exp_type}_R3_threshold_normalized_GEE.csv', index=False)
print(f"  Saved: Data/{exp_type}/{exp_type}_R3_threshold_normalized_*.csv")
print('\nDONE')
