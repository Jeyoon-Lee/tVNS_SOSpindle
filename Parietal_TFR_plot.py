# -*- coding: utf-8 -*-
"""
R2 supplementary — Per-subject paired TFR (smoothness85)
==========================================================
Demonstrates the SPECIFICITY claim: tVNS does NOT modulate sigma-band
power around SO trough (no significant cluster), supporting that the
coupled_ratio change is not driven by oscillation-amplitude changes.

Pipeline:
  1) Load master COUPLED cache (events with smoothness ≥ 0.85)
  2) Per (ID, Order) at stim 1: pool P3+P4 epochs, compute TFR + baseline-correct
  3) Paired subjects (both tVNS + sham at stim 1) → subject-level diff
  4) Cluster-based permutation test (focal: full TFR + sigma-band test)
  5) Plot 3 panels: tVNS | sham | diff (with SO ERP overlay + cluster contour)

Output style matched to R1 paper figures (Arial, small font).
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

import warnings, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import defaultdict
from mne.time_frequency import tfr_array_morlet
from mne.stats import permutation_cluster_1samp_test
from scipy import stats as sstats
warnings.filterwarnings('ignore')

# ============== CONFIG ==============
exp_type           = 'TB'
ROI_CHS            = ['P3', 'P4']
SMOOTHNESS_THR     = 0.85           # ← R2 supplementary
MIN_N_COUPLED_SESS = 5
FREQS              = np.linspace(2, 25, 48)   # compute full
FREQ_MAX_DISPLAY   = 18                        # display crop only
N_CYCLES           = FREQS * 1.7
SIGMA_BAND         = (12, 16)
N_PERM             = 2000
SFREQ              = 125.0
BL_TMIN, BL_TMAX   = -1.5, -1.0
UP_LO, UP_HI       =  0.0,  0.5     # focal up-state window for sigma test

OUT_TAG  = f'R2_TFR_smooth{int(SMOOTHNESS_THR*100):02d}'
FIG_PATH = Path(f'figures/TB_{OUT_TAG}.png')

# Paper-style rcParams (matches R1)
plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial','Helvetica','DejaVu Sans'],
    'font.size': 5, 'axes.labelsize': 5, 'axes.titlesize': 6,
    'axes.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 4.5, 'ytick.labelsize': 4.5,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 2, 'ytick.major.size': 2,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'lines.linewidth': 0.8,
    'figure.titlesize': 6.5, 'figure.titleweight': 'bold',
})

COND_COLORS = {'tVNS':'#FFCCBB','sham':'#003B46'}

# ============== Load + filter ==============
print(f"=== R2 supplementary TFR (smoothness ≥ {SMOOTHNESS_THR}) ===\n")
print("Loading master COUPLED cache ...")
with open('Data/TB/TB_master_COUPLED.pkl', 'rb') as f:
    d = pickle.load(f)
cache = d['cache']; times = d['times']
print(f"  Cache entries: {len(cache)}")

# Pool channels per (ID, Order) at stim 1
sess_epochs = defaultdict(list)
for (ID, o, stg, ch), x in cache.items():
    if stg != 'stimulation 1' or ch not in ROI_CHS: continue
    if x['erp_smoothness'] < SMOOTHNESS_THR: continue
    sess_epochs[(ID, o)].append(x['erps'])

sess_eps = {}
for k, ep_list in sess_epochs.items():
    ep = np.concatenate(ep_list, axis=0)
    if len(ep) < MIN_N_COUPLED_SESS: continue
    sess_eps[k] = ep
print(f"Sessions kept: {len(sess_eps)} "
      f"(sham={sum(o==4 for (_,o) in sess_eps)}, tVNS={sum(o!=4 for (_,o) in sess_eps)})")

# ============== Per-session TFR + baseline correction ==============
print(f"\nComputing TFR + event-level baseline-correct ({BL_TMIN}~{BL_TMAX}s) ...")
bl_mask = (times >= BL_TMIN) & (times < BL_TMAX)

def compute(epochs):
    arr = epochs[:, np.newaxis, :]
    cplx = tfr_array_morlet(arr, sfreq=SFREQ, freqs=FREQS, n_cycles=N_CYCLES,
                             output='complex', verbose=False)[:,0,:,:]
    power_db = 10 * np.log10(np.abs(cplx).mean(axis=0)**2 + 1e-30)
    power_db_bc = power_db - power_db[:, bl_mask].mean(axis=1, keepdims=True)
    return power_db_bc

sess_pwr = {k: compute(ep) for k, ep in sess_eps.items()}

# ============== Per-subject (paired only) ==============
subj_pwr = defaultdict(lambda: defaultdict(list))
subj_erp = defaultdict(lambda: defaultdict(list))   # for SO trace overlay
for (ID, o), p in sess_pwr.items():
    cn = 'sham' if o==4 else 'tVNS'
    subj_pwr[ID][cn].append(p)
    subj_erp[ID][cn].append(sess_eps[(ID, o)].mean(axis=0))

paired = sorted([ID for ID in subj_pwr
                 if 'tVNS' in subj_pwr[ID] and 'sham' in subj_pwr[ID]])
print(f"Paired subjects (both tVNS+sham): {len(paired)}")

def stack(d_subj, paired):
    t_st, s_st = [], []
    for ID in paired:
        t_st.append(np.mean(d_subj[ID]['tVNS'], axis=0))
        s_st.append(np.mean(d_subj[ID]['sham'], axis=0))
    return np.array(t_st), np.array(s_st)

paired_t_pwr, paired_s_pwr = stack(subj_pwr, paired)
paired_t_erp, paired_s_erp = stack(subj_erp, paired)

# Per-subject diff (used for cluster perm + grand mean diff)
diff_stack = paired_t_pwr - paired_s_pwr

# ============== Cluster-perm on full TFR diff ==============
print(f"\n[Cluster permutation test on diff (n={len(paired)}, n_perm={N_PERM})]")
n = diff_stack.shape[0]
t_thresh = float(sstats.t.ppf(1 - 0.025, df=n - 1))
T_obs, clusters, cl_p, _ = permutation_cluster_1samp_test(
    diff_stack, n_permutations=N_PERM, threshold=t_thresh, tail=0,
    adjacency=None, n_jobs=1, out_type='mask', seed=42, verbose=False)
n_sig = int(sum(1 for p in cl_p if p < 0.05))
min_p = float(min(cl_p)) if len(cl_p) else float('nan')
print(f"  n_clusters={len(clusters)}, n_sig(p<0.05)={n_sig}, min cluster p={min_p:.4f}")

sig_mask = np.zeros_like(diff_stack[0], dtype=bool)
for cl, pv in zip(clusters, cl_p):
    if pv < 0.05: sig_mask |= cl

# ============== Focal sigma × up-state test ==============
print(f"\n[Focal test — sigma {SIGMA_BAND[0]}-{SIGMA_BAND[1]} Hz × up-state {UP_LO}-{UP_HI}s]")
sigma_mask = (FREQS >= SIGMA_BAND[0]) & (FREQS <= SIGMA_BAND[1])
up_mask    = (times >= UP_LO) & (times <= UP_HI)
t_focal = paired_t_pwr[:, sigma_mask][:, :, up_mask].mean(axis=(1,2))
s_focal = paired_s_pwr[:, sigma_mask][:, :, up_mask].mean(axis=(1,2))
W, p_w = sstats.wilcoxon(t_focal, s_focal)
T_t, p_t = sstats.ttest_rel(t_focal, s_focal)
print(f"  tVNS = {t_focal.mean():+.4f} dB,  sham = {s_focal.mean():+.4f} dB")
print(f"  diff = {(t_focal-s_focal).mean():+.4f} dB")
print(f"  Wilcoxon W={W:.0f}, p={p_w:.4f}  |  paired t={T_t:+.2f}, p={p_t:.4f}")

# ============== Plot ==============
print(f"\n[Drawing 1×3 paper-style figure ...]")
mt_p = paired_t_pwr.mean(axis=0)
ms_p = paired_s_pwr.mean(axis=0)
md_p = mt_p - ms_p

vp  = float(np.nanpercentile(np.abs(np.concatenate([mt_p.ravel(), ms_p.ravel()])), 95))
vd  = float(np.nanpercentile(np.abs(md_p), 90))
print(f"  vlim BLC: ±{vp:.2f} dB,  diff: ±{vd:.2f} dB")

# Crop FREQS for display
disp_mask = FREQS <= FREQ_MAX_DISPLAY
FREQS_DISPLAY = FREQS[disp_mask]
print(f"  Display freq range: {FREQS_DISPLAY[0]:.1f}–{FREQS_DISPLAY[-1]:.1f} Hz "
      f"({len(FREQS_DISPLAY)}/{len(FREQS)} bins)")

class CenteredPowerNorm(mcolors.Normalize):
    def __init__(self, vmax, gamma=2.0):
        super().__init__(vmin=-vmax, vmax=vmax); self.gamma = gamma
    def __call__(self, value, clip=None):
        v = np.clip(value / self.vmax, -1, 1)
        v_pow = np.sign(v) * np.abs(v) ** self.gamma
        return np.ma.masked_array((v_pow + 1) / 2)

GAMMA = 2.0
norm_p  = CenteredPowerNorm(vmax=vp, gamma=GAMMA)
norm_dp = CenteredPowerNorm(vmax=vd, gamma=GAMMA)

# SO ERP overlay (paired subset average per condition)
erp_t = paired_t_erp.mean(axis=0) * 1e6   # V → µV
erp_s = paired_s_erp.mean(axis=0) * 1e6
sem_t = paired_t_erp.std(axis=0, ddof=1) / np.sqrt(len(paired)) * 1e6
sem_s = paired_s_erp.std(axis=0, ddof=1) / np.sqrt(len(paired)) * 1e6

PANELS = [
    ('tVNS', 'tcVNS',          'blc',  mt_p[disp_mask], erp_t, sem_t),
    ('sham', 'Sham',           'blc',  ms_p[disp_mask], erp_s, sem_s),
    ('diff', 'tcVNS − Sham',   'diff', md_p[disp_mask], None,  None),
]
sig_mask_disp = sig_mask[disp_mask]

fig, axes = plt.subplots(1, 3, figsize=(11.0/2.54, 4.0/2.54), layout='constrained')
last_im_p, last_im_dp = None, None

for col, (key, label, kind, data, erp, sem) in enumerate(PANELS):
    ax = axes[col]
    if kind == 'blc':
        im = ax.imshow(data, origin='lower', aspect='auto',
                        extent=[times[0], times[-1], FREQS_DISPLAY[0], FREQS_DISPLAY[-1]],
                        cmap='RdBu_r', norm=norm_p)
        last_im_p = im
    else:
        im = ax.imshow(data, origin='lower', aspect='auto',
                        extent=[times[0], times[-1], FREQS_DISPLAY[0], FREQS_DISPLAY[-1]],
                        cmap='RdBu_r', norm=norm_dp)
        last_im_dp = im
        if sig_mask_disp.any():
            ax.contour(times, FREQS_DISPLAY, sig_mask_disp.astype(float),
                        levels=[0.5], colors='black', linewidths=0.7, zorder=6)

    # Sigma band markers
    for f in SIGMA_BAND:
        ax.axhline(f, color='black', lw=0.5, linestyle='--', alpha=0.5, zorder=4)
    ax.axvline(0, color='black', lw=0.5, linestyle='--', alpha=0.6, zorder=4)
    ax.axvspan(BL_TMIN, BL_TMAX, color='gray', alpha=0.15, zorder=2)

    # SO ERP overlay (BL panels only) — scaled to displayed freq range
    if kind == 'blc' and erp is not None:
        so_norm   = (erp - erp.min()) / (erp.max() - erp.min() + 1e-30)
        so_freq   = so_norm * (FREQS_DISPLAY[-1] - FREQS_DISPLAY[0]) * 0.75 + FREQS_DISPLAY[0]
        sem_scale = sem / (erp.max() - erp.min() + 1e-30) * (FREQS_DISPLAY[-1] - FREQS_DISPLAY[0]) * 0.75
        ax.plot(times, so_freq, color='black', lw=0.8, zorder=5)
        ax.fill_between(times, so_freq - sem_scale, so_freq + sem_scale,
                         color='black', alpha=0.15, zorder=4)

    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(FREQS[0], FREQS_DISPLAY[-1])
    ax.set_xticks([-1.0, -0.5, 0, 0.5, 1.0])
    ax.set_xticklabels(['-1','-0.5','0','0.5','1'])
    ax.set_xlabel('Time (s, from SO trough)')
    if col == 0:
        ax.set_ylabel('Freq (Hz)')
        ax.set_yticks([5, 10, 15])
    else:
        ax.set_yticks([]); ax.spines['left'].set_visible(False)

    title_color = COND_COLORS.get(key, 'black')
    ax.set_title(label, y=1.02, color='black')

from matplotlib.ticker import MaxNLocator

cbar_p = fig.colorbar(last_im_p, ax=axes[1], shrink=1, pad=0.03,
                      format='%.1f', location='right')
cbar_p.ax.tick_params(length=1.5, labelsize=3.5, pad=1)
cbar_p.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
cbar_p.set_label('Δ Power (dB, vs baseline)', fontsize=4, labelpad=2)

cbar_dp = fig.colorbar(last_im_dp, ax=axes[2], shrink=1, pad=0.03,
                       format='%.1f', location='right')
cbar_dp.ax.tick_params(length=1.5, labelsize=3.5, pad=1)
cbar_dp.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
cbar_dp.set_label('Δ$_{tcVNS}$ − Δ$_{sham}$', fontsize=4, labelpad=2)

fig.suptitle(f'Parietal Coupled SO-Spindle TFR @ stim 1', y=1.07)

# cl_p_str = f'min cluster p = {min_p:.3f}' if len(cl_p) else 'no clusters formed'
# fig.text(0.5, -0.04,
#          f'Cluster-perm: {n_sig} sig clusters (p<.05), {cl_p_str}.  '
#          f'Focal sigma×up-state Wilcoxon p = {p_w:.3f} (paired t p = {p_t:.3f}).  ',
#          ha='center', fontsize=4, color='gray')

import os
os.makedirs('figures', exist_ok=True)
fig.savefig(FIG_PATH)
plt.show()
print(f"\nSaved: {FIG_PATH}")
print('DONE')
