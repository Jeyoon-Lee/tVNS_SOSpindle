# -*- coding: utf-8 -*-
"""
SO-Spindle: LMM + Contrast Topomap Plot
=========================================
Figure 1: Topomap — Stim vs Baseline / Recov vs Baseline (FDR sig 채널에 *)
Figure 2: Topomap — Contrast (Recov − Stim)

CONFIG에서 metric 선택:
  'coupled_ratio' | 'spindle_density' | 'SO_density' | 'MRL'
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
import mne
from utils.eeg_utils.config import EEG_CFG
from utils.eeg_utils.viz import plot_topo

# ===== CONFIG =====
exp_type  = 'TB' # 'TB', 'TB+VIP'
TG_METRIC = 'coupled_ratio'   # 'coupled_ratio' | 'spindle_density' | 'SO_density' | 'MRL'
BS_STAGE  = 'baseline'
TG_STAGES = ['stimulation 1', 'recovery 1']

METRIC_LABELS = {
    'coupled_ratio':   'coef (Coupled Ratio)',
    'spindle_density': 'coef (Spindle Density)',
    'SO_density':      'coef (SO Density)',
    'MRL':             'coef (MRL)',
}

TERMS = {
    stg: f"C(stage, Treatment(reference='{BS_STAGE}'))[T.{stg}]"
    for stg in TG_STAGES
}

plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],

    'font.size': 5,
    'axes.labelsize': 5,
    'axes.titlesize': 5.5,

    'axes.linewidth': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'bold',

    'xtick.labelsize': 4.5,
    'ytick.labelsize': 4.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 2,
    'ytick.major.size': 2,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.minor.size': 1,
    'ytick.minor.size': 1,

    'lines.linewidth': 0.8,

    'legend.fontsize': 4.5,
    'legend.frameon': False,
    'legend.handlelength': 1.0,
    'legend.handleheight': 0.5,
    'legend.handletextpad': 0.3,
    'legend.borderpad': 0.3,
    'legend.labelspacing': 0.2,

    'figure.subplot.wspace': 0.3,
    'figure.titlesize': 6,
    'figure.titleweight': 'bold',
})

# ===== MNE info for topomap coords =====
df_power     = pd.read_parquet('Data/TB/TB_Power_Sleep_DB.parquet').dropna()
sample_fpath = df_power['f_path'].dropna().iloc[0]
ep           = mne.read_epochs(sample_fpath, preload=True, verbose='CRITICAL')
info         = ep.pick('eeg').info.copy()
ch_names     = info['ch_names']

# ===== Load data =====
df_lmm = pd.read_csv(f'Data/{exp_type}/{exp_type}_SOSpindle_acute_LMM_results.csv')
df_ct  = pd.read_csv(f'Data/{exp_type}/{exp_type}_SOSpindle_acute_contrast_results.csv')

df_lmm = df_lmm[df_lmm['metric'] == TG_METRIC]
df_ct  = df_ct[df_ct['metric']   == TG_METRIC]

stim_lmm  = df_lmm[df_lmm['term'] == TERMS['stimulation 1']].set_index('ch')
recov_lmm = df_lmm[df_lmm['term'] == TERMS['recovery 1']].set_index('ch')
ct        = df_ct.set_index('ch')

# ===== 채널별 array 구성 =====
stim_coef  = np.array([stim_lmm.loc[ch,  'coef']    if ch in stim_lmm.index  else np.nan for ch in ch_names])
recov_coef = np.array([recov_lmm.loc[ch, 'coef']    if ch in recov_lmm.index else np.nan for ch in ch_names])
ct_effect  = np.array([ct.loc[ch,        'effect']  if ch in ct.index        else np.nan for ch in ch_names])

stim_mask  = np.array([stim_lmm.loc[ch,  'sig_fdr'] if ch in stim_lmm.index  else False  for ch in ch_names])
recov_mask = np.array([recov_lmm.loc[ch, 'sig_fdr'] if ch in recov_lmm.index else False  for ch in ch_names])
ct_mask    = np.array([ct.loc[ch,         'sig']    if ch in ct.index        else False  for ch in ch_names])

vlim_lr = np.nanmax(np.abs(np.concatenate([stim_coef, recov_coef])))
vlim_ct = np.nanmax(np.abs(ct_effect))

mask_params = dict(marker='*', markerfacecolor='k', markersize=4.5, markeredgecolor='k')

# =============================================
# Figure 1: Stim / Recov topomap
# =============================================
fig1, axes1 = plt.subplots(1, 2, figsize=(6.6/2.54, 3.3/2.54), layout='constrained')

topo_lr = [
    (stim_coef,  stim_mask,  vlim_lr, False, '',                       'Stimulation'),
    (recov_coef, recov_mask, vlim_lr, True,  METRIC_LABELS[TG_METRIC], 'Recovery'),
]
for ax, (coef, mask, vlim, show_cbar, cbar_label, title) in zip(axes1, topo_lr):
    _, ax, im = plot_topo(coef, info, ax=ax, mask=mask,
                          vlim=(-vlim, vlim), mask_params=mask_params)
    if show_cbar:
        cbar = fig1.colorbar(im, ax=ax, shrink=0.8, location='right', format='%.3f')
        cbar.ax.tick_params(length=1, labelsize=4)
        cbar.set_label(cbar_label, fontsize=4)
    ax.set_title(title)

fig1.suptitle(f'SO-Spindle {TG_METRIC}: LMM Stim/Recov vs Baseline')
save1 = f'figures/{exp_type}_SOSpindle_{TG_METRIC}_LMM_topo.png'
fig1.savefig(save1)
plt.show()
print(f"Saved: {save1}")

# =============================================
# Figure 2: Contrast topomap
# =============================================
fig2, ax2 = plt.subplots(1, 1, figsize=(3.3/2.54, 3.3/2.54), layout='constrained')

_, ax2, im = plot_topo(ct_effect, info, ax=ax2, mask=ct_mask,
                       vlim=(-vlim_ct, vlim_ct), mask_params=mask_params)
cbar = fig2.colorbar(im, ax=ax2, shrink=0.8, location='right', format='%.3f')
cbar.ax.tick_params(length=1, labelsize=4)
cbar.set_label(METRIC_LABELS[TG_METRIC], fontsize=4)
ax2.set_title('Recov vs Stim')

fig2.suptitle(f'SO-Spindle {TG_METRIC}: Contrast (Recov − Stim)')
save2 = f'figures/{exp_type}_SOSpindle_{TG_METRIC}_contrast_topo.png'
fig2.savefig(save2)
plt.show()
print(f"Saved: {save2}")
