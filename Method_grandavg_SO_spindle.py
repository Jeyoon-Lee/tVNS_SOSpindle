# -*- coding: utf-8 -*-
"""
Method figure — Grand-average SO waveform & spindle average (parietal, stim 1)
==============================================================================
SO panel      : grand-average SO waveform (broadband, SO-trough-locked),
                Mean ± SEM. Reuses the cached SO-locked ERP pool from
                _temp_envelope_deep_check (Data/TB/TB_envelope_deep_check.pkl,
                n = 22,137 SOs, parietal P3/P4, all sessions).
Spindle panel : grand-average spindle SIGMA ENVELOPE (spindle-peak-locked),
                Mean ± SEM, + one example single-spindle sigma waveform.
                (A raw peak-locked waveform average cancels because spindle
                 phase varies; the envelope shows the canonical burst.)
                Extracted across all sessions and cached separately.

Outputs:
  figures/Method_SO_grandavg.png
  figures/Method_spindle_grandavg.png
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError:
    pass

import warnings, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
from scipy.signal import hilbert
import mne
warnings.filterwarnings('ignore'); mne.set_log_level('ERROR')

from utils.eeg_utils.eeg_preprocess import bad_annot_mask
from utils.eeg_utils.utils import group_consecutive
from utils.eeg_utils.SO_Spindle_coupling import detect_SOs, detect_spindles, bandpass_filter
from utils.eeg_utils.config import EEG_CFG

# ===== CONFIG =====
exp_type   = 'TB'
TG_STAGE   = 'stimulation 1'
TG_SLEEP   = 'N2'
ROI_CHS    = ['P3', 'P4']
ORDERS     = [1, 2, 3, 4]
SP_BAND    = (12.0, 16.0)
ENV_HALF   = 1.0          # s, spindle envelope half-window
WAV_HALF   = 0.4          # s, example waveform half-window
SLEEP_MAP  = EEG_CFG.sleep_staging.stage_mapping

SO_PKL  = Path(f'Data/{exp_type}/{exp_type}_envelope_deep_check.pkl')   # existing SO cache
SP_PKL  = Path(f'Data/{exp_type}/{exp_type}_spindle_peaklocked.pkl')    # new spindle cache

COL_SO = '#003B46'
COL_SP = '#A8327D'

plt.rcParams.update({
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6.5, 'axes.labelsize': 7, 'axes.titlesize': 7.5,
    'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'lines.linewidth': 1.0, 'legend.fontsize': 6, 'legend.frameon': False,
})


def extract_N2_raw(raw, stage, sleep_label, sleep_mapping):
    target = sleep_mapping[sleep_label]
    a = next((x for x in raw.annotations if x['description'] == stage), None)
    if a is None:
        return None
    seg = raw.copy().crop(tmin=a['onset'], tmax=min(a['onset'] + a['duration'], raw.times[-1]))
    sd = seg.get_data(picks='sleep')[0]
    idx = np.where(sd == target)[0]
    if len(idx) == 0:
        return None
    groups = group_consecutive(idx)
    segs = [seg.copy().crop(tmin=seg.times[g[0]], tmax=seg.times[g[-1]]) for g in groups if len(g)]
    return mne.concatenate_raws(segs) if segs else None


# ===================================================================
# 1) SO grand-average — from existing cache
# ===================================================================
print("[1] SO grand-average from cache ...")
so_cache = pickle.load(open(SO_PKL, 'rb'))
so_erp = so_cache['erps']['ALL'] * 1e6        # (n, T) broadband µV, trough-locked
so_t   = so_cache['times']
so_mean = so_erp.mean(0)
so_sem  = so_erp.std(0, ddof=1) / np.sqrt(len(so_erp))
n_so = len(so_erp)
print(f"   SO n = {n_so:,}")

print(f"   SO max|SEM| = {np.abs(so_sem).max():.3f} µV")
fig, ax = plt.subplots(figsize=(7/2.54, 5/2.54), layout='constrained')
ax.fill_between(so_t, so_mean - so_sem, so_mean + so_sem, color='#7FB2B8', alpha=0.9, lw=0,
                zorder=1, label='Mean ± SEM')
ax.plot(so_t, so_mean, color=COL_SO, lw=0.8, zorder=2)
ax.axvline(0, color='gray', ls='--', lw=0.5); ax.axhline(0, color='gray', lw=0.4, alpha=0.5)
ax.set_xlabel('Time from SO trough (s)'); ax.set_ylabel('Parietal (µV)')
ax.set_title(f'Grand-average SO waveform\n(n = {n_so:,} SOs, parietal, all sessions)')
ax.set_xlim(so_t[0], so_t[-1])
fig.savefig('figures/Method_SO_grandavg.png'); plt.close(fig)
print("   Saved: figures/Method_SO_grandavg.png")


# ===================================================================
# 2) Spindle peak-locked extraction (cache) → envelope average + example
# ===================================================================
if SP_PKL.exists():
    print("\n[2] Loading spindle cache ...")
    spd = pickle.load(open(SP_PKL, 'rb'))
    env_arr = spd['env']; wav_examples = spd['wav_examples']; sp_t_env = spd['t_env']; sp_t_wav = spd['t_wav']
else:
    print("\n[2] Extracting spindle-peak-locked sigma (all sessions) ...")
    md = pd.read_excel('Data/Recording_metadata.xlsx')
    md = md.loc[md['Exp_type'] == exp_type, ['ID', 'Timestamp', 'epo_path']]
    md['Timestamp'] = pd.to_datetime(md['Timestamp'], errors='coerce')
    md = md.sort_values(['ID', 'Timestamp'])
    md['Order'] = md.groupby('ID').cumcount() + 1
    md = md.dropna().reset_index(drop=True)

    env_list, wav_examples = [], []
    t_env = t_wav = None
    for _, row in tqdm(md.iterrows(), total=len(md), desc='subjects'):
        order = int(row['Order'])
        if order not in ORDERS:
            continue
        raw_path = row['epo_path'].replace('_epo.fif', '_raw_fin.fif')
        if not Path(raw_path).exists():
            continue
        try:
            raw = mne.io.read_raw_fif(raw_path, preload=True, verbose='ERROR')
        except Exception:
            continue
        slp = extract_N2_raw(raw, TG_STAGE, TG_SLEEP, SLEEP_MAP)
        if slp is None:
            continue
        bad = bad_annot_mask(slp)
        sf = slp.info['sfreq']
        eh, wh = int(ENV_HALF * sf), int(WAV_HALF * sf)
        if t_env is None:
            t_env = np.arange(-eh, eh) / sf
            t_wav = np.arange(-wh, wh) / sf
        for ch in ROI_CHS:
            if ch not in slp.ch_names:
                continue
            try:
                sps = detect_spindles(slp, bad, ch, l_freq=SP_BAND[0], h_freq=SP_BAND[1])
            except Exception:
                continue
            sig = bandpass_filter(slp, ch, *SP_BAND) * 1e6
            env = np.abs(hilbert(sig))
            n = len(sig)
            for sp in sps:
                c = sp['peak_sample']
                if c - eh >= 0 and c + eh < n:
                    env_list.append(env[c - eh:c + eh])
                # collect a few clean example waveforms
                if len(wav_examples) < 60 and c - wh >= 0 and c + wh < n:
                    wav_examples.append(sig[c - wh:c + wh])
    env_arr = np.vstack([e[:min(map(len, env_list))] for e in env_list])
    sp_t_env, sp_t_wav = t_env, t_wav
    SP_PKL.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(env=env_arr, wav_examples=wav_examples, t_env=sp_t_env, t_wav=sp_t_wav),
                open(SP_PKL, 'wb'))
    print(f"   Saved: {SP_PKL}")

n_sp = len(env_arr)
env_mean = env_arr.mean(0); env_sem = env_arr.std(0, ddof=1) / np.sqrt(n_sp)
print(f"   Spindle n = {n_sp:,}   max|SEM| = {np.abs(env_sem).max():.3f} µV")

# ---- spindle figure: envelope average (+ example waveform inset) ----
fig, ax = plt.subplots(figsize=(7.5/2.54, 5/2.54), layout='constrained')
ax.fill_between(sp_t_env, env_mean - env_sem, env_mean + env_sem, color='#E0A8CC', alpha=0.95, lw=0,
                zorder=1, label='Mean ± SEM')
ax.plot(sp_t_env, env_mean, color=COL_SP, lw=0.8, zorder=2)
ax.axvline(0, color='gray', ls='--', lw=0.5)
ax.set_xlabel('Time from spindle peak (s)'); ax.set_ylabel('Sigma envelope (µV)')
ax.set_title(f'Grand-average spindle (sigma envelope)\n(n = {n_sp:,} spindles, parietal, all sessions)')
ax.set_xlim(sp_t_env[0], sp_t_env[-1])

# inset: example single-spindle sigma waveform with clear waxing-waning
def _waxwane_score(w):
    w = np.asarray(w); e = np.abs(hilbert(w)); L = len(e); th = L // 3
    center = e[th:2 * th].mean()
    edges = np.concatenate([e[:th], e[2 * th:]]).mean()
    return center / max(edges, 1e-9)
if len(wav_examples) > 0:
    ex = max(wav_examples, key=_waxwane_score)   # most tent-shaped (waxing-waning)
    axin = ax.inset_axes([0.62, 0.62, 0.36, 0.34])
    axin.plot(sp_t_wav[:len(ex)], ex, color=COL_SP, lw=0.7)
    axin.set_title('example spindle', fontsize=5, pad=1)
    axin.set_xticks([-0.4, 0, 0.4]); axin.tick_params(labelsize=4, length=1.5)
    axin.set_yticks([])
    for s in ('top', 'right'):
        axin.spines[s].set_visible(False)

fig.savefig('figures/Method_spindle_grandavg.png'); plt.close(fig)
print("   Saved: figures/Method_spindle_grandavg.png")
print('\nDONE')
