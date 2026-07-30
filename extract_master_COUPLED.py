# -*- coding: utf-8 -*-
"""
Extract per-session SO-trough-locked broadband epochs for COUPLED events (TB)
=============================================================================
Produces the cache consumed by R2_Parietal_TFR_plot.py (Figure 12):
  Data/TB/TB_master_COUPLED.pkl

Structure of the pickle:
    {
      'cache': {
          (ID, Order, stage, ch): {
              'erps'          : ndarray (n_events, n_times)   # broadband µV around SO trough
              'erp_smoothness': float in [0, 1]                # trial-to-mean similarity
              'n_events'      : int
          },
          ...
      },
      'times': ndarray (n_times,)   # time in seconds relative to SO trough
    }

Design:
  - Scope = parietal channels (P3, P4) at three phases (baseline, stimulation 1, recovery 1)
    (sufficient for R2 TFR analysis; extend the ROI/PHASES lists to broaden)
  - Only COUPLED events (a spindle in the SO up-state window, ±90° default)
  - Time window ±1.5 s around SO trough (matches R2 analysis window)
  - erp_smoothness = mean trial-to-mean Pearson r; used as a QC gate (thresh 0.85 in R2)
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
from scipy.stats import pearsonr

from utils.eeg_utils.eeg_preprocess import bad_annot_mask
from utils.eeg_utils.utils import group_consecutive
from utils.eeg_utils.SO_Spindle_coupling import Compute_SO_spindle_coupling
from utils.eeg_utils.config import EEG_CFG

warnings.filterwarnings('ignore')
mne.set_log_level('ERROR')

# ===== CONFIG =====
EXP_TYPE     = 'TB'
EXCEL_PATH   = 'Data/Recording_metadata.xlsx'
ROI_CHS      = ['P3', 'P4']                        # parietal (R2 scope)
PHASES       = ['baseline', 'stimulation 1', 'recovery 1']
TG_SLEEP     = 'N2'
TMIN, TMAX   = -1.5, 1.5                            # SO-trough-locked window
UP_WIN_DEG   = 180.0                                # ±90° up-state window
SLEEP_MAP    = EEG_CFG.sleep_staging.stage_mapping

OUT_PKL = Path(f'Data/{EXP_TYPE}/{EXP_TYPE}_master_COUPLED.pkl')


def extract_N2_raw(raw, stage, sleep_label, sleep_mapping):
    """Return concatenated N2 raw for the given stage annotation, or None."""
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


def erp_smoothness(epochs: np.ndarray) -> float:
    """Trial-to-mean Pearson r, averaged across trials. Range ~[0, 1].
    High = individual trials look like the mean ERP (consistent SO waveform)."""
    if len(epochs) < 3:
        return np.nan
    mean_erp = epochs.mean(axis=0)
    if np.std(mean_erp) == 0:
        return np.nan
    rs = []
    for ep in epochs:
        if np.std(ep) == 0:
            continue
        r, _ = pearsonr(ep, mean_erp)
        rs.append(r)
    return float(np.mean(rs)) if rs else np.nan


# ===== Main =====
if OUT_PKL.exists():
    print(f"[CACHE] {OUT_PKL} exists — remove it to force re-extract.")
    raise SystemExit

print(f"Loading metadata: {EXCEL_PATH}")
meta = pd.read_excel(EXCEL_PATH)
meta = meta.loc[meta['Exp_type'] == EXP_TYPE,
                ['ID', 'Timestamp', 'epo_path']].dropna(subset=['epo_path'])
meta['Timestamp'] = pd.to_datetime(meta['Timestamp'], errors='coerce')
meta = meta.sort_values(['ID', 'Timestamp']).reset_index(drop=True)
meta['Order'] = meta.groupby('ID').cumcount() + 1
print(f"  {len(meta)} sessions  |  {meta['ID'].nunique()} subjects")

cache = {}
times_ref = None

for _, row in tqdm(meta.iterrows(), total=len(meta), desc='sessions'):
    ID, order = row['ID'], int(row['Order'])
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
                out = Compute_SO_spindle_coupling(
                    slp_cat, bad_mask=bad_mask, ch_name=ch,
                    tmin=TMIN, tmax=TMAX, up_state_window_deg=UP_WIN_DEG,
                    plot_results=False, print_summary=False)
            except Exception:
                continue

            epochs = out['epochs']    # (n_coupled, n_times) already broadband µV
            if epochs is None or len(epochs) == 0:
                continue
            if times_ref is None:
                times_ref = out['times']

            cache[(ID, order, stage, ch)] = {
                'erps'          : np.asarray(epochs),
                'erp_smoothness': erp_smoothness(np.asarray(epochs)),
                'n_events'      : int(len(epochs)),
            }

OUT_PKL.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_PKL, 'wb') as f:
    pickle.dump({'cache': cache, 'times': times_ref}, f)

n_events_total = sum(v['n_events'] for v in cache.values())
n_pass = sum(1 for v in cache.values() if v['erp_smoothness'] >= 0.85)
print(f"\n  Saved: {OUT_PKL}")
print(f"  Cells: {len(cache)}  |  events: {n_events_total:,}")
print(f"  Cells passing smoothness ≥ 0.85: {n_pass}/{len(cache)}")
print("DONE")
