# -*- coding: utf-8 -*-
"""
Method figure — SO/spindle detection illustration & QC (3 separate panels)
===========================================================================
Panel A : single N2 window — broadband EEG + SO-band overlay, detected SO
          troughs/peaks marked, spindle onset–offset shaded (coupled green
          / uncoupled orange).
Panel B : grand-average SO waveform (SO-band, locked to negative trough),
          mean ± SEM, pooled across sessions.
Panel C : spindle-peak-locked time–frequency (Morlet), pooled across
          sessions, showing sigma-band (12–16 Hz) power concentration.

Outputs (separate files):
  figures/Method_panelA_example.png
  figures/Method_panelB_SO_average.png
  figures/Method_panelC_spindle_TFR.png
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError:
    pass

import warnings, glob
import numpy as np
import mne
import matplotlib.pyplot as plt
from mne.time_frequency import tfr_array_morlet
warnings.filterwarnings('ignore')
mne.set_log_level('ERROR')

from utils.eeg_utils.config import EEG_CFG
from utils.eeg_utils.eeg_preprocess import bad_annot_mask
from utils.eeg_utils.SO_Spindle_coupling import (
    detect_SOs, detect_spindles, detect_coupling, bandpass_filter)
from utils.eeg_utils.utils import group_consecutive

# ===== CONFIG =====
CH            = 'C4'
TG_STAGE      = 'stimulation 1'
TG_SLEEP      = 'N2'
SO_BAND       = (0.16, 1.25)
SP_BAND       = (12.0, 16.0)
UP_WIN_DEG    = 180.0
N_POOL_FILES  = 18           # sessions to pool for panels B / C
SO_HALF       = 1.5          # s, SO average half-window
SP_HALF       = 1.0          # s, spindle TFR half-window
SLEEP_MAP     = EEG_CFG.sleep_staging.stage_mapping

COL_SO     = '#003B46'
COL_BB     = '#9AA7AD'
COL_COUP   = '#2A9D8F'
COL_UNCOUP = '#E76F51'

plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6.5, 'axes.labelsize': 7, 'axes.titlesize': 7.5,
    'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'lines.linewidth': 0.9, 'legend.fontsize': 6, 'legend.frameon': False,
})


def extract_N2_raw(raw, stage, sleep_label, sleep_mapping):
    """Crop to a stage annotation, keep only N2 samples, concatenate segments."""
    target = sleep_mapping[sleep_label]
    annot = next((a for a in raw.annotations if a['description'] == stage), None)
    if annot is None:
        return None
    onset, dur = annot['onset'], annot['duration']
    seg = raw.copy().crop(tmin=onset, tmax=min(onset + dur, raw.times[-1]))
    sleep_data = seg.get_data(picks='sleep')[0]
    idx = np.where(sleep_data == target)[0]
    if len(idx) == 0:
        return None
    groups = group_consecutive(idx)
    segs = [seg.copy().crop(tmin=seg.times[g[0]], tmax=seg.times[g[-1]]) for g in groups if len(g)]
    return mne.concatenate_raws(segs) if segs else None


def detect_on(raw):
    """Return SOs, spindles, coupling_events, bad_mask, sfreq for channel CH."""
    bad = bad_annot_mask(raw)
    SOs = detect_SOs(raw, bad, CH, l_freq=SO_BAND[0], h_freq=SO_BAND[1])
    sps = detect_spindles(raw, bad, CH, l_freq=SP_BAND[0], h_freq=SP_BAND[1])
    cpl = detect_coupling(SOs, sps, raw=raw, ch_name=CH, up_state_window_deg=UP_WIN_DEG)
    return SOs, sps, cpl, bad, raw.info['sfreq']


# ===================================================================
# Load files
# ===================================================================
files = sorted(glob.glob('Data/TB/**/*_raw_fin.fif', recursive=True))
print(f"raw_fin files found: {len(files)}")

# -------- Panel A : find a clean window in one session --------
print("\n[Panel A] searching for a clean window with coupled + uncoupled events ...")
panelA = None
for fp in files:
    try:
        raw = mne.io.read_raw_fif(fp, preload=True, verbose='ERROR')
        slp = extract_N2_raw(raw, TG_STAGE, TG_SLEEP, SLEEP_MAP)
        if slp is None:
            continue
        SOs, sps, cpl, bad, sf = detect_on(slp)
        if len(SOs) < 3 or len(sps) < 3 or len(cpl) < 1:
            continue
        coupled_peaks = {ev['spindle']['peak_sample'] for ev in cpl}
        bb = slp.get_data(picks=CH)[0] * 1e6          # broadband µV
        so_f = bandpass_filter(slp, CH, *SO_BAND) * 1e6
        # window around a coupling event; require an uncoupled spindle inside, no bad
        half = int(8 * sf)
        for ev in cpl:
            c = ev['spindle']['peak_sample']
            s0, s1 = c - half, c + half
            if s0 < 0 or s1 >= len(bb):
                continue
            if bad[s0:s1].any():
                continue
            sps_in = [sp for sp in sps if s0 <= sp['peak_sample'] < s1]
            unc_in = [sp for sp in sps_in if sp['peak_sample'] not in coupled_peaks]
            so_in  = [so for so in SOs if s0 <= so['trough_sample'] < s1]
            if len(unc_in) >= 1 and len(so_in) >= 1:
                panelA = dict(bb=bb[s0:s1], so_f=so_f[s0:s1], sf=sf, s0=s0,
                              SOs=so_in, sps=sps_in, coupled_peaks=coupled_peaks, fp=fp)
                break
        if panelA:
            print(f"  window found in {fp}")
            break
    except Exception as e:
        continue

# ===================================================================
# Panel A figure
# ===================================================================
if panelA:
    bb, so_f, sf, s0 = panelA['bb'], panelA['so_f'], panelA['sf'], panelA['s0']
    t = np.arange(len(bb)) / sf
    fig, ax = plt.subplots(figsize=(13/2.54, 4.5/2.54), layout='constrained')
    ax.plot(t, bb, color=COL_BB, lw=0.5, label='Broadband EEG (0.5–50 Hz)', zorder=1)
    ax.plot(t, so_f, color=COL_SO, lw=1.2, label='SO band (0.16–1.25 Hz)', zorder=2)
    # spindle shading
    seen_c = seen_u = False
    for sp in panelA['sps']:
        a = (sp['start_sample'] - s0) / sf
        b = (sp['end_sample'] - s0) / sf
        coupled = sp['peak_sample'] in panelA['coupled_peaks']
        col = COL_COUP if coupled else COL_UNCOUP
        lab = None
        if coupled and not seen_c:
            lab, seen_c = 'Coupled spindle', True
        elif (not coupled) and not seen_u:
            lab, seen_u = 'Uncoupled spindle', True
        ax.axvspan(a, b, color=col, alpha=0.25, zorder=0, label=lab)
    # SO trough (down) + peak (up) markers
    for so in panelA['SOs']:
        tt = (so['trough_sample'] - s0) / sf
        pp = (so['peak_sample'] - s0) / sf
        ax.plot(tt, so_f[int(tt * sf)], marker='v', color=COL_SO, markersize=5,
                markeredgecolor='white', markeredgewidth=0.4, zorder=4)
        ax.plot(pp, so_f[int(pp * sf)], marker='^', color='#C44E52', markersize=5,
                markeredgecolor='white', markeredgewidth=0.4, zorder=4)
    ax.plot([], [], marker='v', linestyle='', color=COL_SO, markersize=5, label='SO trough (down-state)')
    ax.plot([], [], marker='^', linestyle='', color='#C44E52', markersize=5, label='SO peak (up-state)')
    ax.set_xlabel('Time (s)'); ax.set_ylabel(f'{CH}  (µV)')
    ax.set_title(f'Detected SOs and spindles in a single N2 window ({CH})')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=5.5)
    ax.set_xlim(0, t[-1])
    fig.savefig('figures/Method_panelA_example.png')
    plt.close(fig)
    print("  Saved: figures/Method_panelA_example.png")
else:
    print("  [Panel A] no suitable window found")

# ===================================================================
# Panels B & C : pool SO / spindle epochs across sessions
# ===================================================================
print(f"\n[Panels B/C] pooling across up to {N_POOL_FILES} sessions ...")
so_half = int(SO_HALF * 125); sp_half = int(SP_HALF * 125)   # placeholder; per-file sf used
so_epochs = []          # SO-band, trough-locked
sp_epochs = []          # broadband, spindle-peak-locked
sf_ref = None
n_used = 0
for fp in files:
    if n_used >= N_POOL_FILES:
        break
    try:
        raw = mne.io.read_raw_fif(fp, preload=True, verbose='ERROR')
        slp = extract_N2_raw(raw, TG_STAGE, TG_SLEEP, SLEEP_MAP)
        if slp is None:
            continue
        SOs, sps, cpl, bad, sf = detect_on(slp)
        if sf_ref is None:
            sf_ref = sf
        soh, sph = int(SO_HALF * sf), int(SP_HALF * sf)
        so_f = bandpass_filter(slp, CH, *SO_BAND) * 1e6
        bb   = slp.get_data(picks=CH)[0] * 1e6
        n = len(bb)
        for so in SOs:
            c = so['trough_sample']
            if c - soh >= 0 and c + soh < n:
                so_epochs.append(so_f[c - soh:c + soh])
        for sp in sps:
            c = sp['peak_sample']
            if c - sph >= 0 and c + sph < n:
                sp_epochs.append(bb[c - sph:c + sph])
        n_used += 1
    except Exception:
        continue
print(f"  sessions used: {n_used}  |  SO epochs: {len(so_epochs)}  spindle epochs: {len(sp_epochs)}")

sf = sf_ref
soh, sph = int(SO_HALF * sf), int(SP_HALF * sf)

# -------- Panel B : SO grand-average --------
L = min(len(e) for e in so_epochs)
so_arr = np.vstack([e[:L] for e in so_epochs])
t_so = (np.arange(L) - L // 2) / sf
mean_so = so_arr.mean(0); sem_so = so_arr.std(0, ddof=1) / np.sqrt(len(so_arr))
fig, ax = plt.subplots(figsize=(7/2.54, 5/2.54), layout='constrained')
ax.fill_between(t_so, mean_so - sem_so, mean_so + sem_so, color=COL_SO, alpha=0.25, lw=0)
ax.plot(t_so, mean_so, color=COL_SO, lw=1.4)
ax.axvline(0, color='gray', ls='--', lw=0.5)
ax.axhline(0, color='gray', ls='-', lw=0.4, alpha=0.5)
ax.set_xlabel('Time from SO trough (s)'); ax.set_ylabel(f'{CH}  (µV)')
ax.set_title(f'Grand-average SO waveform\n(n = {len(so_arr):,} SOs, {n_used} sessions)')
ax.set_xlim(-SO_HALF, SO_HALF)
fig.savefig('figures/Method_panelB_SO_average.png')
plt.close(fig)
print("  Saved: figures/Method_panelB_SO_average.png")

# -------- Panel C : spindle-peak-locked TFR --------
Lc = min(len(e) for e in sp_epochs)
sp_arr = np.vstack([e[:Lc] for e in sp_epochs])
t_sp = (np.arange(Lc) - Lc // 2) / sf
freqs = np.arange(5, 25.5, 0.5)
n_cycles = freqs / 2.0
power = tfr_array_morlet(sp_arr[:, None, :], sfreq=sf, freqs=freqs,
                         n_cycles=n_cycles, output='power')   # (n_ep, 1, n_freq, n_time)
power = power[:, 0].mean(0)                                   # (n_freq, n_time)
# baseline: pre-spindle window (isolates the sigma bump at t=0)
bl_mask = (t_sp >= -1.0) & (t_sp <= -0.6)
base = power[:, bl_mask].mean(1, keepdims=True)
bstd = power[:, bl_mask].std(1, keepdims=True)
power_z = (power - base) / bstd
fig, ax = plt.subplots(figsize=(7.5/2.54, 5/2.54), layout='constrained')
vmax = np.percentile(np.abs(power_z), 99)
im = ax.imshow(power_z, aspect='auto', origin='lower', cmap='RdBu_r',
               extent=[t_sp[0], t_sp[-1], freqs[0], freqs[-1]], vmin=-vmax, vmax=vmax)
ax.axvline(0, color='k', ls='--', lw=0.5)
for f in SP_BAND:
    ax.axhline(f, color='k', ls=':', lw=0.5, alpha=0.7)
ax.set_xlabel('Time from spindle peak (s)'); ax.set_ylabel('Frequency (Hz)')
ax.set_title(f'Spindle-locked time–frequency\n(n = {len(sp_arr):,} spindles, {n_used} sessions)')
cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03)
cbar.set_label('Power (z)', fontsize=6); cbar.ax.tick_params(labelsize=5)
fig.savefig('figures/Method_panelC_spindle_TFR.png')
#plt.close(fig)
print("  Saved: figures/Method_panelC_spindle_TFR.png")
print('\nDONE')
