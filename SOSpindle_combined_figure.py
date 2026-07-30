# -*- coding: utf-8 -*-
"""
R1 Main Figure: tVNS-induced selective increase in SO-spindle coupling
========================================================================
Outputs (3 separate figure files):
  Fig 1 — Panel A (tVNS topomap) + Panel B (sham topomap), shared colorbar
          Per-channel LMM β (Stim1 vs Baseline). No sig markers.
  Fig 2 — Panel C: per-channel interaction LMM β (Stim1 × tVNS).
          Stars only on Parietal channels (P3, P4) — based on ROI-level FDR sig.
  Fig 3 — Panel D: Parietal ROI box+scatter (tVNS LEFT, sham RIGHT)

Data sources:
  - Data/TB/TB_SOSpindle_acute_LMM_results.csv          → Panel A
  - Data/TB/TB_SOSpindle_sham_LMM_results.csv           → Panel B
  - Data/TB/TB_SOSpindle_acute_vs_sham_results.csv      → Panel C
  - Data/TB/TB_SOSpindle_180_interaction_LMM_roi_v2_results.csv → Panel D stats
  - Data/TB/TB_SOSpindle_180_DB.parquet                 → Panel D raw d_cr (viz only)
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
import mne
from scipy import stats
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')

from utils.eeg_utils.config import EEG_CFG
from utils.eeg_utils.viz import plot_topo

# ===== CONFIG =====
exp_type   = 'TB'
TG_METRIC  = 'coupled_ratio'
BS_STAGE   = 'baseline'
TG_STAGE   = 'stimulation 1'
TG_ROI     = 'Parietal'
ROIS       = EEG_CFG.ROI            # all ROI defs
ROI_CHS    = EEG_CFG.ROI[TG_ROI]    # ['P3','P4']
MIN_N_SO   = 10                     # ROI v2 LMM 기준과 동일

# Panel D colors
COLORS = {'tVNS': '#FFCCBB', 'sham': '#003B46'}

# LMM term strings
TERM_TVNS_STIM  = f"C(stage, Treatment(reference='{BS_STAGE}'))[T.{TG_STAGE}]"
TERM_INTER_STIM = (f"C(stage, Treatment(reference='{BS_STAGE}'))[T.{TG_STAGE}]"
                    f":C(Condition, Treatment(reference='sham'))[T.tVNS]")

CSV_TVNS  = f'Data/{exp_type}/{exp_type}_SOSpindle_acute_LMM_results.csv'
CSV_SHAM  = f'Data/{exp_type}/{exp_type}_SOSpindle_sham_LMM_results.csv'
CSV_INTER = f'Data/{exp_type}/{exp_type}_SOSpindle_180_interaction_LMM_v2_results.csv'
CSV_ROI   = f'Data/{exp_type}/{exp_type}_SOSpindle_180_interaction_LMM_roi_v2_results.csv'
PARQ      = f'Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet'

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
    'lines.linewidth': 0.8,
    'legend.fontsize': 5,
    'legend.frameon': False,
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
# 1) Load EEG info (channel positions for topomap)
# ===================================================================
print(f"=== R1 Figure ({exp_type}, metric={TG_METRIC}) ===\n")
df_power = pd.read_parquet(f'Data/{exp_type}/{exp_type}_Power_Sleep_DB.parquet').dropna()
sample_fpath = df_power['f_path'].dropna().iloc[0]
ep = mne.read_epochs(sample_fpath, preload=True, verbose='CRITICAL')
info = ep.pick('eeg').info.copy()
ch_names = info['ch_names']
print(f"  EEG channels: {len(ch_names)}")

# ===================================================================
# 2) Compute per-channel β FRESH from _180_ DB
#    (CSVs acute_LMM_results / sham_LMM_results / acute_vs_sham_results
#     were built from an old, now-deleted SOSpindle_DB.parquet and are
#     inconsistent with the _180_ headline; we recompute here so all
#     panels match the ROI / interaction headline.)
#    Panel A : within-tVNS   coupled_ratio ~ C(stage) + (1|ID)  → stim1 β
#    Panel B : within-sham   same
#    Panel C : interaction   diff(stim1−baseline) ~ C(Condition) + (1|ID)
# ===================================================================
print("\n--- Computing per-channel β from _180_ DB ---")
TERM_STAGE = f"C(stage, Treatment(reference='{BS_STAGE}'))[T.{TG_STAGE}]"
TERM_COND  = "C(Condition, Treatment(reference='sham'))[T.tVNS]"

df_db = pd.read_parquet(PARQ)
df_db = df_db[df_db.stage.isin([BS_STAGE, TG_STAGE]) & (df_db.n_SO >= MIN_N_SO)].copy()
df_db['Condition'] = df_db['Order'].apply(lambda x: 'sham' if x == 4 else 'tVNS')

def _fit(formula, data):
    for m in ['lbfgs', 'bfgs', 'powell', 'nm']:
        try:
            return smf.mixedlm(formula, data, groups=data['ID']).fit(method=m, disp=False)
        except Exception:
            continue
    return None

def within_coef(cond):
    """per-channel within-condition stim1−baseline β (coupled_ratio ~ C(stage))."""
    out = {}
    sub = df_db[df_db.Condition == cond]
    for ch in ch_names:
        d = sub[sub.ch == ch][['ID', 'Order', 'stage', TG_METRIC]].dropna()
        md = _fit(f"{TG_METRIC} ~ C(stage, Treatment(reference='{BS_STAGE}'))", d) if d.ID.nunique() >= 5 else None
        out[ch] = float(md.params[TERM_STAGE]) if (md is not None and TERM_STAGE in md.params.index) else np.nan
    return out

def interaction_coef():
    """per-channel interaction β: diff(stim1−baseline) ~ C(Condition) + (1|ID)."""
    out = {}
    for ch in ch_names:
        d = df_db[df_db.ch == ch]
        roi = d.groupby(['ID', 'Order', 'Condition', 'stage'])[TG_METRIC].mean().reset_index()
        bs  = roi[roi.stage == BS_STAGE].set_index(['ID', 'Order', 'Condition'])[TG_METRIC].rename('bs')
        stg = roi[roi.stage == TG_STAGE].join(bs, on=['ID', 'Order', 'Condition'])
        stg['diff'] = stg[TG_METRIC] - stg['bs']
        stg = stg.dropna(subset=['diff'])
        md = _fit("diff ~ C(Condition, Treatment(reference='sham'))", stg) \
            if (set(stg.Condition.unique()) == {'tVNS', 'sham'} and stg.ID.nunique() >= 5) else None
        out[ch] = float(md.params[TERM_COND]) if (md is not None and TERM_COND in md.params.index) else np.nan
    return out

tvns_d, sham_d, inter_d = within_coef('tVNS'), within_coef('sham'), interaction_coef()
tvns_coef  = np.array([tvns_d[ch]  for ch in ch_names])
sham_coef  = np.array([sham_d[ch]  for ch in ch_names])
inter_coef = np.array([inter_d[ch] for ch in ch_names])

n_tvns_subj = df_db[df_db.Condition == 'tVNS'].ID.nunique()
n_sham_subj = df_db[df_db.Condition == 'sham'].ID.nunique()
print(f"  within-tVNS subjects={n_tvns_subj}, within-sham subjects={n_sham_subj}")
print(f"\n  Per-channel β (Stim1 vs Baseline within-condition; interaction = tVNS−sham Δ):")
for ch in ch_names:
    print(f"    {ch:>4}: tVNS β={tvns_d[ch]:+.4f}  |  sham β={sham_d[ch]:+.4f}  |  inter β={inter_d[ch]:+.4f}")

vlim_AB = float(np.nanmax(np.abs(np.concatenate([tvns_coef, sham_coef]))))
vlim_C  = float(np.nanmax(np.abs(inter_coef)))
print(f"\n  Color scale Panels A,B: ±{vlim_AB:.4f}")
print(f"  Color scale Panel  C:   ±{vlim_C:.4f}")

# ===================================================================
# 3) FIGURE 1 — Panel A (tVNS LMM β) + Panel B (Sham LMM β), shared colorbar
# ===================================================================
print("\n--- Drawing Fig 1: Panel A (tVNS) + Panel B (Sham) — per-channel LMM β ---")
fig1, axes1 = plt.subplots(1, 2, figsize=(7.0/2.54, 3.5/2.54), layout='constrained')

for ax, coef, title in [
    (axes1[0], tvns_coef, 'tVNS'),
    (axes1[1], sham_coef, 'Sham'),
]:
    _, ax, im = plot_topo(coef, info, ax=ax,
                           vlim=(-vlim_AB, vlim_AB))
    ax.set_title(title)

cbar = fig1.colorbar(im, ax=axes1, shrink=0.8, location='right',
                      format='%.3f', fraction=0.04, pad=0.02)
cbar.ax.tick_params(length=1, labelsize=4.5)
cbar.set_label(f'LMM β', fontsize=5)

fig1.suptitle(f'{TG_METRIC.replace("_", " ")} LMM β (Stim vs Baseline)', fontsize=6.5)
save1 = f'figures/{exp_type}_R1_AB_topo.png'
fig1.savefig(save1)
plt.show()
print(f"  Saved: {save1}")

# ===================================================================
# 4) FIGURE 5 — Panel C (interaction topomap) + Panel D (parietal box)
#    combined into one figure (C left, D right).
#    Panel C: descriptive per-channel interaction β (no markers).
#    Panel D: ROI-level interaction inference (parietal), p_FDR over the
#             5 ROIs at the stimulation phase (primary).
# ===================================================================
from statsmodels.stats.multitest import multipletests
print("\n--- Drawing Figure 5: Panel C (interaction topo) + Panel D (parietal box) ---")

# --- Panel D data: ROI interaction stats (5-ROI stim FDR) + per-subject d_cr ---
df_roi   = pd.read_csv(CSV_ROI)
stim_roi = df_roi[(df_roi.metric == TG_METRIC) & (df_roi.stage == TG_STAGE)].copy()
_ok = stim_roi['pval'].notna()
stim_roi.loc[_ok, 'pfdr5'] = multipletests(stim_roi.loc[_ok, 'pval'], method='fdr_bh')[1]
roi_row  = stim_roi[stim_roi.roi == TG_ROI].iloc[0]
roi_beta = float(roi_row['coef'])
roi_p    = float(roi_row['pval'])
roi_pfdr = float(roi_row['pfdr5'])     # FDR over 5 ROIs at stimulation
print(f"  Parietal × {TG_STAGE} interaction: β={roi_beta:+.4f}, p={roi_p:.4f}, "
      f"p_FDR(5-ROI, stim)={roi_pfdr:.4f}")

df_par = pd.read_parquet(PARQ)
df_par = df_par[df_par.ch.isin(ROI_CHS) &
                 df_par.stage.isin([BS_STAGE, TG_STAGE]) &
                 (df_par.n_SO >= MIN_N_SO)].copy()
df_par['Condition'] = df_par['Order'].apply(lambda x: 'sham' if x == 4 else 'tVNS')
roi_mean = (df_par.groupby(['ID','Order','Condition','stage'])[TG_METRIC]
                  .mean().reset_index())
pv = roi_mean.pivot_table(index=['ID','Order','Condition'],
                            columns='stage', values=TG_METRIC).reset_index()
pv['d_cr'] = pv[TG_STAGE] - pv[BS_STAGE]
pv = pv.dropna(subset=['d_cr'])
parietal_subj = pv.groupby(['ID','Condition'], as_index=False)['d_cr'].mean()
tvns_vals = parietal_subj[parietal_subj.Condition == 'tVNS']['d_cr'].values
sham_vals = parietal_subj[parietal_subj.Condition == 'sham']['d_cr'].values
print(f"  Per-subject Parietal d_cr: tVNS n={len(tvns_vals)} mean={tvns_vals.mean():+.4f}; "
      f"sham n={len(sham_vals)} mean={sham_vals.mean():+.4f}")

# --- Combined figure: C (left) + D (right) ---
fig5, (axC, axD) = plt.subplots(
    1, 2, figsize=(11.5/2.54, 5.0/2.54),
    gridspec_kw={'width_ratios': [1.15, 1.0]}, layout='constrained')

# Panel C — interaction topomap (descriptive, no markers)
_, axC, im = plot_topo(inter_coef, info, ax=axC, vlim=(-vlim_C, vlim_C))
cbarC = fig5.colorbar(im, ax=axC, shrink=0.8, aspect=18, location='right',
                      format='%.3f', pad=0.02)
cbarC.ax.tick_params(length=1.5, labelsize=5)
cbarC.set_label('β (Stim × tVNS)', fontsize=5.5)
axC.set_title('Interaction β (tVNS − sham)', fontsize=6.5, y=1.06)

# Panel D — parietal ROI box+scatter (tVNS left, sham right)
for cond, vals, pos in [('tVNS', tvns_vals, 0), ('sham', sham_vals, 1)]:
    axD.boxplot([vals], positions=[pos], widths=0.5, patch_artist=True,
                boxprops=dict(facecolor=COLORS[cond], alpha=0.55, linewidth=0.6,
                              edgecolor='black'),
                medianprops=dict(color='black', linewidth=1.0),
                whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6),
                flierprops=dict(marker='o', markersize=2.5, alpha=0.5))
    np.random.seed(42 + pos)
    jitter = np.random.uniform(-0.12, 0.12, len(vals))
    axD.scatter(np.full(len(vals), pos) + jitter, vals, color=COLORS[cond],
                s=11, alpha=0.95, edgecolor='dimgray', linewidth=0.3, zorder=3)

axD.axhline(0, color='gray', lw=0.4, ls='--', alpha=0.7)
axD.set_xticks([0, 1]); axD.set_xticklabels(['tVNS', 'Sham'])
axD.set_ylabel(f'Δ {TG_METRIC} (Stim − Baseline)', fontsize=5.5)

sig_str = sig_marker(roi_pfdr)
y_max = max(np.max(tvns_vals), np.max(sham_vals))
y_min = min(np.min(tvns_vals), np.min(sham_vals))
y_bar = y_max + (y_max - y_min) * 0.05
axD.plot([0, 1], [y_bar, y_bar], color='black', lw=0.6)
axD.text(0.5, y_bar + (y_max - y_min) * 0.02,
         f'β = {roi_beta:+.3f}\np = {roi_p:.3f} ($p_{{FDR}}$ = {roi_pfdr:.3f}) {sig_str}',
         ha='center', va='bottom', fontsize=5)
axD.set_title(f'{TG_ROI} Δ {TG_METRIC}', fontsize=6.5, fontweight='bold', y=1.05)
fig5.suptitle('tcVNS-specific effect on parietal SO-spindle coupled ratio',
              fontsize=7, x=0.57, y=1.1)
save5 = f'figures/{exp_type}_R1_interaction.png'
fig5.savefig(save5)
plt.show()
print(f"  Saved: {save5}")

# ===================================================================
# 6) Left-Right asymmetry within Parietal ROI (P3 vs P4) [확인용]
# ===================================================================
print("\n--- Left-Right asymmetry (P3 vs P4) within Parietal ROI ---")
# For each subject (tVNS sessions), compute P3 d_cr and P4 d_cr separately
df_par_lr = pd.read_parquet(PARQ)
df_par_lr = df_par_lr[df_par_lr.ch.isin(['P3','P4']) &
                       df_par_lr.stage.isin([BS_STAGE, TG_STAGE]) &
                       (df_par_lr.n_SO >= MIN_N_SO)].copy()
df_par_lr['Condition'] = df_par_lr['Order'].apply(lambda x: 'sham' if x == 4 else 'tVNS')

ch_mean = (df_par_lr.groupby(['ID','Order','Condition','stage','ch'])[TG_METRIC]
                    .mean().reset_index())
pv_ch = ch_mean.pivot_table(index=['ID','Order','Condition','ch'],
                              columns='stage', values=TG_METRIC).reset_index()
pv_ch['d_cr'] = pv_ch[TG_STAGE] - pv_ch[BS_STAGE]
pv_ch = pv_ch.dropna(subset=['d_cr'])
subj_ch = pv_ch.groupby(['ID','Condition','ch'], as_index=False)['d_cr'].mean()

for cond in ['tVNS','sham']:
    sub = subj_ch[subj_ch.Condition == cond]
    pivot = sub.pivot_table(index='ID', columns='ch', values='d_cr').dropna()
    if len(pivot) < 5:
        print(f"  {cond}: not enough subjects with both P3 and P4 (n={len(pivot)})")
        continue
    p3 = pivot['P3'].values
    p4 = pivot['P4'].values
    # Paired t-test (P3 vs P4)
    t_stat, p_val_t = stats.ttest_rel(p3, p4)
    # Wilcoxon
    w_stat, p_val_w = stats.wilcoxon(p3, p4)
    print(f"  {cond} (n={len(pivot)} subjects): "
          f"P3 mean={p3.mean():+.4f}, P4 mean={p4.mean():+.4f}, "
          f"diff (P3 − P4) = {(p3 - p4).mean():+.4f}")
    print(f"    Paired t-test: t={t_stat:+.2f}, p={p_val_t:.3f} | Wilcoxon: W={w_stat:.0f}, p={p_val_w:.3f}")

print("\nDONE")
