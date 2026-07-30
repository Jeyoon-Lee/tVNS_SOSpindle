# -*- coding: utf-8 -*-
"""
Extract SO-trough-locked broadband epochs pooled across TB sessions
=====================================================================
Produces the cache consumed by Method_grandavg_SO_spindle.py (Figure 3d):
  Data/TB/TB_envelope_deep_check.pkl

Structure of the pickle:
    {
      'erps': {
          'ALL'      : ndarray (n_SO_all,       n_times),  # in Volts
          'COUPLED'  : ndarray (n_SO_coupled,   n_times),
          'UNCOUPLED': ndarray (n_SO_uncoupled, n_times),
      },
      'times': ndarray (n_times,)   # seconds relative to SO trough
    }

Design:
  - Pooled across parietal channels (P3, P4), all TB sessions, all phases
    (Method figure text says "n = 22,137 SOs, parietal P3/P4, all sessions")
  - For each SO: extract broadband epoch [-1.5, +1.5] s around the trough
  - Tag as COUPLED if a spindle falls within the ±90° up-state window, else UNCOUPLED
  - Bad-segment epochs are dropped by extract_coupling_epochs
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
import mne
from tqdm import tqdm

from utils.eeg_utils.eeg_preprocess import bad_annot_mask
from utils.eeg_utils.utils import group_consecutive
from utils.eeg_utils.SO_Spindle_coupling import (
    detect_SOs, detect_spindles, detect_coupling, extract_coupling_epochs)
from utils.eeg_utils.config import EEG_CFG

warnings.filterwarnings('ignore')
mne.set_log_level('ERROR')

# ===== CONFIG =====
EXP_TYPE     = 'TB'
EXCEL_PATH   = 'Data/Recording_metadata.xlsx'
ROI_CHS      = ['P3', 'P4']
PHASES       = ['baseline', 'stimulation 1', 'recovery 1']
TG_SLEEP     = 'N2'
TMIN, TMAX   = -1.5, 1.5
UP_WIN_DEG   = 180.0
SLEEP_MAP    = EEG_CFG.sleep_staging.stage_mapping

OUT_PKL = Path(f'Data/{EXP_TYPE}/{EXP_TYPE}_envelope_deep_check.pkl')


def extract_N2_raw(raw, stage, sleep_label, sleep_mapping):
    target_val = sleep_mapping[sleep_label]
    stage_annot = next((a for a in raw.annotations if a['description'] == stage), None)
    if stage_annot is None:
        return None
    onset, duration = stage_annot['onset'], stage_annot['duration']
    seg = raw.copy().crop(tmin=onset, tmax=min(onset + duration, raw.times[-1]))
    sleep_data = seg.get_data(picks='sleep')[0]
    slp_idx = np.where(sleep_data == target_val)[0]
    if len(slp_idx) == 0:
        return None
    groups = group_consecutive(slp_idx)
    parts = [seg.copy().crop(tmin=seg.times[g[0]], tmax=seg.times[g[-1]])
             for g in groups if len(g)]
    return mne.concatenate_raws(parts) if parts else None


# ===== Main =====
if OUT_PKL.exists():
    print(f"[CACHE] {OUT_PKL} exists — remove it to force re-extract.")
    raise SystemExit

print(f"Loading metadata: {EXCEL_PATH}")
meta = pd.read_excel(EXCEL_PATH)
meta = meta.loc[meta['Exp_type'] == EXP_TYPE,
                ['ID', 'Timestamp', 'epo_path']].dropna(subset=['epo_path'])
meta = meta.dropna(subset=['epo_path']).reset_index(drop=True)
print(f"  {len(meta)} sessions  |  {meta['ID'].nunique()} subjects")

all_epochs, coupled_epochs, uncoupled_epochs = [], [], []
times_ref = None

for _, row in tqdm(meta.iterrows(), total=len(meta), desc='sessions'):
    raw_path = row['epo_path'].replace('_epo.fif', '_raw_fin.fif')
    if not Path(raw_path).exists():
        continue
    try:
        raw = mne.io.read_raw_fif(raw_path, preload=True, verbose='ERROR')
    except Exception:
        continue

    for stage in PHASES:
        slp_cat = extract_N2_raw(raw, stage, TG_SLEEP, SLEEP_MAP)
        if slp_cat is None:
            continue
        bad_mask = bad_annot_mask(slp_cat)

        for ch in ROI_CHS:
            if ch not in slp_cat.ch_names:
                continue
            try:
                SOs = detect_SOs(slp_cat, bad_mask, ch)
                spindles = detect_spindles(slp_cat, bad_mask, ch)
                coupling_events = detect_coupling(
                    SOs, spindles, raw=slp_cat, ch_name=ch,
                    up_state_window_deg=UP_WIN_DEG)
            except Exception:
                continue
            if not SOs:
                continue

            # trough-locked broadband epochs for ALL SOs
            eps_all, times = extract_coupling_epochs(
                slp_cat, SOs, bad_mask, ch, TMIN, TMAX)
            if len(eps_all) == 0:
                continue
            if times_ref is None:
                times_ref = times
            all_epochs.append(eps_all)

            # Split into COUPLED / UNCOUPLED by matching trough_sample
            coupled_ts = {ev['trough_sample'] for ev in coupling_events}
            # Rebuild coupled/uncoupled sub-lists in the same order as extract_coupling_epochs
            # (Which drops out-of-bounds and bad-overlap epochs — we need to filter SOs the same way.)
            sfreq = slp_cat.info['sfreq']
            pre = int(abs(TMIN) * sfreq); post = int(TMAX * sfreq)
            n_total = len(slp_cat.get_data(picks=ch)[0])
            kept_SOs = []
            for so in SOs:
                c = so['trough_sample']
                s, e = c - pre, c + post
                if s < 0 or e > n_total: continue
                if bad_mask[s:e].any(): continue
                kept_SOs.append(so)
            if len(kept_SOs) != len(eps_all):
                # Fallback: skip splitting if lengths mismatch (very rare)
                continue
            is_coupled = np.array([so['trough_sample'] in coupled_ts for so in kept_SOs])
            if is_coupled.any():
                coupled_epochs.append(eps_all[is_coupled])
            if (~is_coupled).any():
                uncoupled_epochs.append(eps_all[~is_coupled])

def _concat(lst):
    return np.concatenate(lst, axis=0) if lst else np.empty((0,))

all_arr = _concat(all_epochs)
cpl_arr = _concat(coupled_epochs)
uncp_arr = _concat(uncoupled_epochs)

OUT_PKL.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_PKL, 'wb') as f:
    pickle.dump({
        'erps': {'ALL': all_arr, 'COUPLED': cpl_arr, 'UNCOUPLED': uncp_arr},
        'times': times_ref,
    }, f)

print(f"\n  Saved: {OUT_PKL}")
print(f"  n_SO ALL       = {len(all_arr):,}")
print(f"  n_SO COUPLED   = {len(cpl_arr):,}")
print(f"  n_SO UNCOUPLED = {len(uncp_arr):,}")
print("DONE")
