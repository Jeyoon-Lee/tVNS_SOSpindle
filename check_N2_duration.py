# -*- coding: utf-8 -*-
"""
N2 duration trajectory across Orders — diagnosis of duration confound
======================================================================
Question: Why does sham (Order 4) have longer N2 stim duration (+444s)
than tVNS sessions (+280s, p=.062)?

Three competing explanations:
  (A) First-night effect: O1 lab session = unfamiliar environment → shorter N2.
                          By O4, subjects are habituated → longer N2.
                          → predicts monotonic O1 < O2 < O3 < O4 (regardless of stim)
  (B) tVNS-specific:      tVNS micro-arousal disrupts sleep continuity in stim block
                          → predicts O1-O3 (tVNS) all shorter than O4 (sham).
                          → no monotonic trend within Orders 1-3.
  (C) Random sampling:    drop-out / different subjects across Orders.

Tests:
  1. Per-Order N2 duration descriptives (mean ± SEM × stage)
  2. Within-subject paired:
       O1 vs O3 stim: chronic adaptation (both tVNS)
       O3 vs O4 stim: tVNS→sham transition
       O1 vs O4 stim: O1 vs last
  3. LMM per stage: duration_sec ~ Order + (1|ID)
       (tVNS-only Orders 1-3 to test within-tVNS monotonic effect)
  4. Correlation: duration ↔ SO/spindle counts (sanity)
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

EXP_TYPE = 'TB'
ALPHA    = 0.05

# ===== Load — read directly from SOSpindle DB (no xlsx dependency) =====
PARQ = f'Data/{EXP_TYPE}/{EXP_TYPE}_SOSpindle_180_DB.parquet'
df = pd.read_parquet(PARQ)
# Rename to match downstream expectations (script originally used n_SO_180, n_spindle_180)
df = df.rename(columns={'n_SO': 'n_SO_180', 'n_spindle': 'n_spindle_180'})
df['Condition'] = df['Order'].apply(lambda x: 'sham' if x == 4 else 'tVNS')
print(f"Loaded: {len(df)} rows, {df['ID'].nunique()} subjects")

# Duration is identical across channels within a (ID, Order, stage) — dedup by taking mean
dur = df.groupby(['ID', 'Order', 'stage'], as_index=False)['duration_sec'].mean()
dur['Condition'] = dur['Order'].apply(lambda x: 'sham' if x == 4 else 'tVNS')


# ============================================================================
# 1. Per-Order × stage descriptive
# ============================================================================
print("\n" + "="*100)
print("  1. Per-Order N2 duration (sec) — mean ± SEM (n)")
print("="*100)
print(f"  {'Order':<8}{'cond':<6}{'baseline':>20}{'stim 1':>20}{'recov 1':>20}")
for order in [1,2,3,4]:
    cond = 'sham' if order==4 else 'tVNS'
    row_str = f"  {order:<8}{cond:<6}"
    for stage in ['baseline','stimulation 1','recovery 1']:
        sub = dur[(dur['Order']==order) & (dur['stage']==stage)]['duration_sec']
        if len(sub)==0:
            row_str += f"{'--':>20}"
        else:
            row_str += f"  {sub.mean():.0f} ± {sub.std()/np.sqrt(len(sub)):.0f} (n={len(sub)})".rjust(20)
    print(row_str)


# ============================================================================
# 2. Within-subject paired tests
# ============================================================================
print("\n" + "="*100)
print("  2. Within-subject paired tests (stim 1 N2 duration)")
print("="*100)

stim_d = dur[dur['stage']=='stimulation 1'].set_index(['ID','Order'])['duration_sec']
print(f"\n  Pairs available:")

def paired(o_a, o_b, label):
    a_idx = stim_d.index.get_level_values(0)[stim_d.index.get_level_values(1)==o_a]
    b_idx = stim_d.index.get_level_values(0)[stim_d.index.get_level_values(1)==o_b]
    common = sorted(set(a_idx) & set(b_idx))
    if len(common) < 5:
        print(f"  {label}: only {len(common)} paired subjects, skip")
        return
    a = np.array([stim_d.loc[(s, o_a)] for s in common])
    b = np.array([stim_d.loc[(s, o_b)] for s in common])
    t_stat, t_p = stats.ttest_rel(a, b)
    w_stat, w_p = stats.wilcoxon(a, b)
    sig = '**' if min(t_p,w_p)<0.01 else ('*' if min(t_p,w_p)<ALPHA else '')
    print(f"  {label}: O{o_a} μ={a.mean():.0f}s, O{o_b} μ={b.mean():.0f}s, "
          f"diff={b.mean()-a.mean():+.0f}s, t_p={t_p:.4f}, w_p={w_p:.4f}{sig:>3}, n={len(common)}")
    return common, a, b, t_p, w_p

paired(1, 2, "O1 vs O2 (early tVNS)            ")
paired(2, 3, "O2 vs O3 (mid tVNS)              ")
paired(1, 3, "O1 vs O3 (chronic tVNS adaptation)")
paired(3, 4, "O3 vs O4 (last tVNS → sham)      ")
paired(1, 4, "O1 vs O4 (first → last)          ")


# ============================================================================
# 3. LMM per stage: duration ~ Order + (1|ID)
# ============================================================================
print("\n" + "="*100)
print("  3. LMM: duration_sec ~ Order + (1|ID)")
print("="*100)

for stage in ['stimulation 1','recovery 1','baseline']:
    sub = dur[dur['stage']==stage].copy()
    print(f"\n  Stage = {stage}")
    # All Orders 1-4 (mix tVNS and sham)
    try:
        mdf = smf.mixedlm("duration_sec ~ Order", sub, groups=sub['ID']).fit(method='lbfgs', disp=False)
        print(f"    All Orders 1-4: Order coef = {mdf.params['Order']:+.2f}s/Order, "
              f"p = {mdf.pvalues['Order']:.4f}, n={len(sub)}, n_subj={sub['ID'].nunique()}")
    except Exception as e:
        print(f"    All Orders failed: {e}")
    # tVNS only (Orders 1-3)
    sub_t = sub[sub['Order'].isin([1,2,3])].copy()
    try:
        mdf = smf.mixedlm("duration_sec ~ Order", sub_t, groups=sub_t['ID']).fit(method='lbfgs', disp=False)
        print(f"    tVNS only (Orders 1-3): Order coef = {mdf.params['Order']:+.2f}s/Order, "
              f"p = {mdf.pvalues['Order']:.4f}, n={len(sub_t)}, n_subj={sub_t['ID'].nunique()}")
    except Exception as e:
        print(f"    tVNS only failed: {e}")


# ============================================================================
# 4. Diff-score (stim - baseline) by Order
# ============================================================================
print("\n" + "="*100)
print("  4. Δduration (stim - baseline within Order) per Order")
print("="*100)

bs_d = dur[dur['stage']=='baseline'].set_index(['ID','Order'])['duration_sec']
stim_d = dur[dur['stage']=='stimulation 1'].set_index(['ID','Order'])['duration_sec']
common_idx = bs_d.index.intersection(stim_d.index)
diff_d = pd.DataFrame({
    'd_dur': stim_d.loc[common_idx] - bs_d.loc[common_idx]
}).reset_index()
diff_d['Condition'] = diff_d['Order'].apply(lambda x: 'sham' if x==4 else 'tVNS')

print(f"\n  Per Order (Δstim_dur - bs_dur):")
print(f"  {'Order':<8}{'cond':<6}{'mean':>10}{'sem':>10}{'n':>6}")
for order in [1,2,3,4]:
    sub = diff_d[diff_d['Order']==order]['d_dur']
    cond = 'sham' if order==4 else 'tVNS'
    if len(sub)>0:
        print(f"  {order:<8}{cond:<6}{sub.mean():>10.1f}{sub.std()/np.sqrt(len(sub)):>10.1f}{len(sub):>6}")


# ============================================================================
# 5. Correlation: N2 duration ↔ SO/spindle count (sanity check)
# ============================================================================
print("\n" + "="*100)
print("  5. Correlation: N2 duration ↔ SO count (per session, stim 1)")
print("="*100)

so = df[df['stage']=='stimulation 1'][['ID','Order','Condition','duration_sec','n_SO_180','n_spindle_180']]
print(f"  Spearman ρ(duration, n_SO_180):     {stats.spearmanr(so['duration_sec'], so['n_SO_180']).correlation:+.3f}")
print(f"  Spearman ρ(duration, n_spindle_180): {stats.spearmanr(so['duration_sec'], so['n_spindle_180']).correlation:+.3f}")
print(f"  → If high (~0.7+), SO/spindle counts are mostly driven by N2 duration, not generation rate")


# ============================================================================
# Plot
# ============================================================================
plt.rcParams.update({'figure.dpi':150, 'font.size':9})
fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)

COLOR_TVNS = '#C06C84'
COLOR_SHAM = '#355C7D'

# (1) N2 duration per Order × stage (bar)
ax = axes[0,0]
orders = [1,2,3,4]
stages = ['baseline','stimulation 1','recovery 1']
x = np.arange(len(orders))
w = 0.27
for i, stage in enumerate(stages):
    means, sems = [], []
    for o in orders:
        sub = dur[(dur['Order']==o) & (dur['stage']==stage)]['duration_sec']
        means.append(sub.mean() if len(sub)>0 else 0)
        sems.append(sub.std()/np.sqrt(max(len(sub),1)) if len(sub)>0 else 0)
    color = ['#FFCC99','#C06C84','#355C7D'][i]
    ax.bar(x + (i-1)*w, means, w, yerr=sems, capsize=2, color=color, alpha=0.85, label=stage)
ax.set_xticks(x); ax.set_xticklabels(['O1\n(tVNS)','O2\n(tVNS)','O3\n(tVNS)','O4\n(sham)'])
ax.set_ylabel('N2 duration (sec)')
ax.set_title('① N2 duration per Order × stage', fontsize=10)
ax.legend(fontsize=7)

# (2) Δduration (stim - baseline) per Order
ax = axes[0,1]
means, sems = [], []
for o in orders:
    sub = diff_d[diff_d['Order']==o]['d_dur']
    means.append(sub.mean() if len(sub)>0 else 0)
    sems.append(sub.std()/np.sqrt(max(len(sub),1)) if len(sub)>0 else 0)
colors = [COLOR_TVNS]*3 + [COLOR_SHAM]
ax.bar(x, means, yerr=sems, capsize=3, color=colors, alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(['O1','O2','O3','O4 (sham)'])
ax.set_ylabel('Δduration (stim − baseline, sec)')
ax.set_title('② Δduration per Order', fontsize=10)
ax.axhline(0, color='gray', lw=0.4)

# (3) Within-subject trajectory plot — paired O1, O3, O4
ax = axes[1,0]
for sid in stim_d.index.get_level_values(0).unique():
    pts = []
    for o in [1,2,3,4]:
        try:
            v = stim_d.loc[(sid, o)]
            pts.append((o, v))
        except KeyError:
            pass
    if len(pts) < 2: continue
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color='gray', alpha=0.3, lw=0.5)
    ax.scatter(xs, ys, color=[COLOR_TVNS if o<4 else COLOR_SHAM for o in xs], s=12, alpha=0.7)
ax.set_xticks([1,2,3,4])
ax.set_xticklabels(['O1','O2','O3','O4(sham)'])
ax.set_ylabel('N2 stim 1 duration (sec)')
ax.set_title('③ Within-subject trajectory (stim 1)', fontsize=10)

# (4) Scatter: N2 duration vs n_SO at stim 1
ax = axes[1,1]
for cond, color in [('tVNS', COLOR_TVNS), ('sham', COLOR_SHAM)]:
    sub = so[so['Condition']==cond]
    rho, p = stats.spearmanr(sub['duration_sec'], sub['n_SO_180'])
    ax.scatter(sub['duration_sec'], sub['n_SO_180'], color=color, s=18, alpha=0.5,
               label=f'{cond}: ρ={rho:+.2f}, p={p:.3f}, n={len(sub)}')
ax.set_xlabel('N2 stim 1 duration (sec)')
ax.set_ylabel('n_SO_180 per session')
ax.set_title('④ duration ↔ n_SO (sanity)', fontsize=10)
ax.legend(fontsize=8)

fig.suptitle('N2 duration trajectory diagnosis', fontsize=11, y=1.04)

import os
os.makedirs('figures', exist_ok=True)
out_png = f'figures/{EXP_TYPE}_N2_duration_trajectory.png'
fig.savefig(out_png, dpi=200, bbox_inches='tight')
plt.show()
print(f"\nSaved: {out_png}")

print("\nDONE")
