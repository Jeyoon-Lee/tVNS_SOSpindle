# -*- coding: utf-8 -*-
"""
F1 threshold lowering — direct visualization
==============================================
For each SO event in Parietal × stim 1:
  - SO amplitude (from upstate_events cache)
  - Coupled (yes/no) — match trough_sample with F1 coupling events

Then:
  #1) Distribution overlap analysis:
      - Distribution of amp for: BL coupled, BL uncoupled, stim1 coupled, stim1 uncoupled
      - Where do tVNS "newly recruited" SOs fall in this amp range?
  #2) Coupling probability per amp bin:
      - Bin SOs by amplitude (e.g., 20-30, 30-40, 40-50, ..., 100+)
      - P(coupled | amp_bin) per condition (tVNS vs sham)
      - At which amp range is tVNS effect biggest?
"""
#%%
import sys, io, pickle
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

ROI_CHS  = ['P3','P4']
SFREQ    = 125.0
COND_COLORS = {'tVNS':'#C06C84','sham':'#355C7D'}

# ============== Build per-SO labeled dataset ==============
print("[1] Loading caches ...")
with open('Data/TB/TB_SO_upstate_events.pkl','rb') as f:
    so_events = pickle.load(f)
with open('Data/TB/TB_F1_filtered_spindle_v2.pkl','rb') as f:
    f1_rows = pickle.load(f)

# Build coupled set: dict[(ID, Order, stage, ch)] = set of trough_samples that are coupled
coupled_set = defaultdict(set)
for r in f1_rows:
    key = (r['ID'], r['Order'], r['stage'], r['ch'])
    for ev in r['events']:
        coupled_set[key].add(ev['so_id'])
print(f"  Coupled events indexed: {sum(len(v) for v in coupled_set.values())}")

# Tag each SO event as coupled or not
print("\n[2] Labeling each SO event ...")
recs = []
for so in so_events:
    if so['ch'] not in ROI_CHS: continue
    key = (so['ID'], so['Order'], so['stage'], so['ch'])
    trough_sample = int(round(so['trough_time'] * SFREQ))
    coupled = trough_sample in coupled_set.get(key, set())
    # Try ±1 sample tolerance for rounding errors
    if not coupled:
        for delta in [-1, 1]:
            if (trough_sample + delta) in coupled_set.get(key, set()):
                coupled = True
                break
    recs.append(dict(
        ID=so['ID'], Order=so['Order'], Condition='sham' if so['Order']==4 else 'tVNS',
        stage=so['stage'], ch=so['ch'],
        amp_uV=so['amp_uV'], coupled=coupled,
    ))
df = pd.DataFrame(recs)
print(f"  Total SO events at Parietal: {len(df)}")
print(df.groupby(['Condition','stage'])['coupled'].agg(['count','sum','mean']).round(3))

# Filter to typical amp range to remove outliers (> 200 µV likely artifacts)
print(f"\nFiltering amp 20-200 µV (typical SO range, excludes outliers)")
df_typ = df[(df.amp_uV >= 20) & (df.amp_uV <= 200)].copy()
print(f"  Kept: {len(df_typ)} / {len(df)} ({100*len(df_typ)/len(df):.0f}%)")


# ============== #2) Coupling probability per amp bin ==============
print(f"\n=== Coupling probability per SO amplitude bin ===")
amp_bins = np.arange(20, 201, 10)   # 20-30, 30-40, ..., 190-200
bin_centers = (amp_bins[:-1] + amp_bins[1:]) / 2

stim_df = df_typ[df_typ.stage=='stimulation 1'].copy()
print(f"\nStim 1 events: {len(stim_df)}")

# Per condition × amp_bin: coupling probability
results = []
for cn in ['tVNS','sham']:
    sub = stim_df[stim_df.Condition==cn]
    for i in range(len(amp_bins)-1):
        in_bin = (sub.amp_uV >= amp_bins[i]) & (sub.amp_uV < amp_bins[i+1])
        n_total = in_bin.sum()
        n_coup = sub.loc[in_bin, 'coupled'].sum()
        p_coup = n_coup / n_total if n_total>0 else np.nan
        # SE for binomial proportion
        se = np.sqrt(p_coup*(1-p_coup)/n_total) if n_total>0 else np.nan
        results.append(dict(Condition=cn, amp_bin=bin_centers[i],
                            n_total=n_total, n_coupled=n_coup,
                            p_coupled=p_coup, se=se))
res_df = pd.DataFrame(results)

print(f"\n{'amp_bin':>10}{'tVNS_n':>10}{'tVNS_p':>10}{'sham_n':>10}{'sham_p':>10}{'diff':>10}")
for bc in bin_centers:
    t = res_df[(res_df.Condition=='tVNS')&(res_df.amp_bin==bc)].iloc[0]
    s = res_df[(res_df.Condition=='sham')&(res_df.amp_bin==bc)].iloc[0]
    diff = (t.p_coupled - s.p_coupled) if not (np.isnan(t.p_coupled) or np.isnan(s.p_coupled)) else np.nan
    print(f"  {bc:>8.0f}{int(t.n_total):>10}{t.p_coupled:>10.3f}"
          f"{int(s.n_total):>10}{s.p_coupled:>10.3f}{diff:>+10.3f}")

# Per-subject version (proper paired test)
print(f"\n=== Per-subject coupling probability per amp bin (paired Wilcoxon) ===")
print(f"{'amp_bin':>10}{'tVNS μ':>11}{'sham μ':>11}{'diff':>10}{'wlx_p':>10}{'sig':>5}{'n_pair':>8}")
subj_p = []
for bc, lo, hi in zip(bin_centers, amp_bins[:-1], amp_bins[1:]):
    subj_data = []
    for ID in stim_df.ID.unique():
        sub_id = stim_df[stim_df.ID==ID]
        for cn in ['tVNS','sham']:
            sub_cn = sub_id[sub_id.Condition==cn]
            in_bin = (sub_cn.amp_uV >= lo) & (sub_cn.amp_uV < hi)
            n_tot = in_bin.sum()
            if n_tot >= 3:   # min 3 events per bin per subject
                p = sub_cn.loc[in_bin, 'coupled'].mean()
                subj_data.append(dict(ID=ID, Condition=cn, p_coupled=p))
    subj_df = pd.DataFrame(subj_data)
    if len(subj_df)<5: continue
    paired = subj_df.groupby(['ID','Condition'])['p_coupled'].mean().unstack().dropna()
    if 'tVNS' in paired.columns and 'sham' in paired.columns and len(paired)>=5:
        try: _, p = wilcoxon(paired.tVNS, paired.sham)
        except: p = float('nan')
        sig = '**' if p<0.01 else ('*' if p<0.05 else '')
        diff = (paired.tVNS - paired.sham).mean()
        print(f"  {bc:>8.0f}{paired.tVNS.mean():>11.3f}{paired.sham.mean():>11.3f}"
              f"{diff:>+10.3f}{p:>10.4f}{sig:>5}{len(paired):>8}")
        subj_p.append(dict(amp_bin=bc, tVNS=paired.tVNS.mean(), sham=paired.sham.mean(),
                           diff=diff, p=p, n_pair=len(paired)))
subj_p_df = pd.DataFrame(subj_p)


# ============== #1) Distribution overlap (event-level) ==============
print(f"\n=== Distribution overlap (event-level) ===")
print(f"{'group':<35}{'n':>8}{'amp_med':>10}{'amp_mean':>10}{'amp_p25':>9}{'amp_p75':>9}")
for label, mask in [
    ('Baseline UNCOUPLED (any cond)',  (df_typ.stage=='baseline') & (~df_typ.coupled)),
    ('Baseline COUPLED (any cond)',    (df_typ.stage=='baseline') & (df_typ.coupled)),
    ('Stim1 UNCOUPLED — sham',         (df_typ.stage=='stimulation 1') & (df_typ.Condition=='sham') & (~df_typ.coupled)),
    ('Stim1 COUPLED — sham',           (df_typ.stage=='stimulation 1') & (df_typ.Condition=='sham') & (df_typ.coupled)),
    ('Stim1 UNCOUPLED — tVNS',         (df_typ.stage=='stimulation 1') & (df_typ.Condition=='tVNS') & (~df_typ.coupled)),
    ('Stim1 COUPLED — tVNS',           (df_typ.stage=='stimulation 1') & (df_typ.Condition=='tVNS') & (df_typ.coupled)),
]:
    arr = df_typ.loc[mask, 'amp_uV'].values
    if len(arr)==0: continue
    print(f"  {label:<33}{len(arr):>8}{np.median(arr):>10.1f}{arr.mean():>10.1f}"
          f"{np.percentile(arr,25):>9.1f}{np.percentile(arr,75):>9.1f}")


# ============== Plot ==============
print(f"\n[Plotting ...]")
plt.rcParams.update({'figure.dpi':150, 'font.size':10})

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)

# --- Panel 1: Coupling probability per amp bin ---
ax = axes[0]
for cn in ['tVNS','sham']:
    sub = res_df[res_df.Condition==cn].copy()
    sub = sub[sub.n_total >= 30]   # min events for reliable estimate
    color = COND_COLORS[cn]
    ax.errorbar(sub.amp_bin, sub.p_coupled, yerr=sub.se,
                marker='o', ms=6, color=color, lw=1.8, capsize=3,
                label=f'{cn} (event-level)')
# Mark sig bins (subj-level)
if len(subj_p_df) > 0:
    for _, r in subj_p_df.iterrows():
        if r['p'] < 0.05:
            ax.text(r['amp_bin'], 0.3, '*', ha='center', fontsize=14, color='red', fontweight='bold')
ax.set_xlabel('SO amplitude (µV, bin midpoint)')
ax.set_ylabel('P(coupled | amp_bin)')
ax.set_title('Coupling probability per SO amplitude bin (stim 1)\n'
             '★ = subj-level paired Wilcoxon p<.05', fontsize=10)
ax.legend()
ax.grid(alpha=0.3)

# --- Panel 2: Distribution overlap (KDE-like histograms) ---
ax = axes[1]
amp_bins_plot = np.arange(20, 201, 5)
groups_to_plot = [
    ('BL UNCOUPLED', (df_typ.stage=='baseline') & (~df_typ.coupled), 'lightgray', '--'),
    ('BL COUPLED', (df_typ.stage=='baseline') & (df_typ.coupled), 'gray', '-'),
    ('Stim1 sham COUPLED', (df_typ.stage=='stimulation 1') & (df_typ.Condition=='sham') & (df_typ.coupled), COND_COLORS['sham'], '-'),
    ('Stim1 tVNS COUPLED', (df_typ.stage=='stimulation 1') & (df_typ.Condition=='tVNS') & (df_typ.coupled), COND_COLORS['tVNS'], '-'),
]
for label, mask, color, ls in groups_to_plot:
    arr = df_typ.loc[mask, 'amp_uV'].values
    if len(arr)<10: continue
    counts, _ = np.histogram(arr, bins=amp_bins_plot, density=True)
    ax.plot((amp_bins_plot[:-1]+amp_bins_plot[1:])/2, counts, color=color, lw=1.8,
            ls=ls, label=f'{label} (n={len(arr)})')
ax.set_xlabel('SO amplitude (µV)')
ax.set_ylabel('Density')
ax.set_title('SO amplitude distributions — overlap analysis')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

fig.suptitle(f'F1 threshold lowering — direct visualization (Parietal × stim 1, amp 20-200 µV)',
             fontsize=12, fontweight='bold')

import os
os.makedirs('figures', exist_ok=True)
fig.savefig('figures/TB_F1_threshold.png', dpi=200, bbox_inches='tight')
plt.show()
print(f"Saved: figures/TB_F1_threshold.png")

# Save data
df_typ.to_csv('Data/TB/TB_F1_threshold_per_SO_event.csv', index=False)
res_df.to_csv('Data/TB/TB_F1_threshold_amp_bin_event_level.csv', index=False)
if len(subj_p_df) > 0:
    subj_p_df.to_csv('Data/TB/TB_F1_threshold_amp_bin_subj_level.csv', index=False)
print("DONE")
