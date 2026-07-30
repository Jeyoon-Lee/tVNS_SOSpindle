# -*- coding: utf-8 -*-
"""
HRV Step 4 — Sleep-stage-matched HRV (control for sleep-deepening confound)
=============================================================================
Motivation: within-condition baseline→stim HRV changes are contaminated by
natural sleep-deepening effects. Comparing HRV ONLY between same-stage windows
(e.g. baseline-N2 vs stim-N2) isolates tVNS-specific effects.

Pipeline per session:
  1) Whole-recording R-peak detection (nk.ecg_process) — robust
  2) For each (phase × sleep_stage):
       - Sample-level valid mask = in_phase AND in_stage AND NOT bad
       - Keep R-peaks that fall in valid mask
       - Keep RR intervals where the whole interval is in valid mask
       - Physiological RR filter + Kubios correction
       - Time-domain HRV (manual) + freq-domain (nk best-effort)
  3) Save per (ID × Order × Condition × phase × sleep_stage) row

Output: Data/TB/TB_HRV_stage_matched_DB.parquet
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError:
    pass

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import neurokit2 as nk
from tqdm import tqdm

from utils.eeg_utils.eeg_preprocess import bad_annot_mask
from utils.eeg_utils.config import EEG_CFG

warnings.filterwarnings('ignore')
mne.set_log_level('ERROR')

# ===== CONFIG =====
EXP_TYPE     = 'TB'
EXCEL_PATH   = 'Data/Recording_metadata.xlsx'
PHASES       = ['baseline', 'stimulation 1', 'recovery 1']
SLEEP_STAGES = ['N2', 'N3', 'R']    # sleep stages of interest for matching
OUT_PARQ     = Path(f'Data/{EXP_TYPE}/{EXP_TYPE}_HRV_stage_matched_DB.parquet')

# Physiological RR bounds
RR_MIN_S = 0.3
RR_MAX_S = 2.0
# Min RR intervals in a (phase, stage) cell for HRV to be computed
MIN_RR_FOR_HRV = 15    # relaxed to match Step 3
# Min duration for frequency-domain HRV
MIN_DUR_FOR_FREQ_S = 120.0


# ===== Helpers =====
def get_phase_window_samples(raw, phase_name, sfreq):
    for a in raw.annotations:
        if a['description'] == phase_name:
            s = int(round(float(a['onset']) * sfreq))
            e = int(round((float(a['onset'] + a['duration'])) * sfreq))
            return s, e
    return None


def contiguous_groups(mask):
    if not mask.any(): return []
    diff = np.diff(mask.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts, ends))


def compute_hrv_from_rr(rr_sec, r_peaks_kept=None, sfreq=None,
                        do_frequency=False):
    """Manual time-domain + optional frequency-domain HRV."""
    out = {}
    if len(rr_sec) < 5:
        return out
    rr_ms = np.asarray(rr_sec) * 1000.0
    out['MeanNN']   = float(np.mean(rr_ms))
    out['MedianNN'] = float(np.median(rr_ms))
    out['SDNN']     = float(np.std(rr_ms, ddof=1))
    diff_ms = np.diff(rr_ms)
    if len(diff_ms) > 0:
        out['RMSSD'] = float(np.sqrt(np.mean(diff_ms ** 2)))
        out['pNN50'] = float(100.0 * np.sum(np.abs(diff_ms) > 50) / len(diff_ms))
    # frequency-domain: best-effort using nk.hrv_frequency on kept R-peaks
    if do_frequency and r_peaks_kept is not None and sfreq is not None and len(r_peaks_kept) >= 20:
        try:
            hrv_f = nk.hrv_frequency(r_peaks_kept, sampling_rate=int(sfreq),
                                     show=False, normalize=True)
            for c in ['HRV_LF', 'HRV_HF', 'HRV_LFHF', 'HRV_LFn', 'HRV_HFn', 'HRV_TP']:
                if c in hrv_f.columns:
                    out[c.replace('HRV_', '')] = float(hrv_f.iloc[0][c])
        except Exception:
            pass
    return out


def valid_rr_and_peaks(r_peaks_all, valid_mask, sfreq):
    """Given global R-peaks + a boolean valid_mask over samples,
       return (rr_sec_list, r_peaks_kept)."""
    if len(r_peaks_all) < 2 or not valid_mask.any():
        return np.array([]), np.array([], dtype=int)

    # Keep R-peaks in valid_mask
    in_valid = valid_mask[np.clip(r_peaks_all, 0, len(valid_mask) - 1)]
    r_peaks_v = r_peaks_all[in_valid]
    if len(r_peaks_v) < 2:
        return np.array([]), r_peaks_v

    # Build RRs only where the entire interval is in valid_mask
    rr_kept = []
    peaks_kept = [r_peaks_v[0]]
    for i in range(1, len(r_peaks_v)):
        p_prev = peaks_kept[-1]
        p_curr = r_peaks_v[i]
        if valid_mask[p_prev:p_curr].all():
            rr = (p_curr - p_prev) / sfreq
            if RR_MIN_S <= rr <= RR_MAX_S:
                rr_kept.append(rr)
                peaks_kept.append(p_curr)
        else:
            # Discontinuity — break the chain but keep p_curr as new start
            peaks_kept.append(p_curr)

    # Kubios correction
    peaks_arr = np.array(peaks_kept, dtype=int)
    if len(peaks_arr) >= 5:
        try:
            _, peaks_fixed = nk.signal_fixpeaks(
                peaks=peaks_arr, sampling_rate=int(sfreq),
                iterative=True, method='Kubios')
            peaks_arr = np.asarray(peaks_fixed, dtype=int)
        except Exception:
            pass

    # Rebuild RR from corrected peaks (with validity re-check)
    rr_final = []
    peaks_final = [peaks_arr[0]]
    for i in range(1, len(peaks_arr)):
        p_prev = peaks_final[-1]
        p_curr = peaks_arr[i]
        if 0 <= p_prev < len(valid_mask) and 0 <= p_curr < len(valid_mask):
            if valid_mask[p_prev:p_curr].all():
                rr = (p_curr - p_prev) / sfreq
                if RR_MIN_S <= rr <= RR_MAX_S:
                    rr_final.append(rr); peaks_final.append(p_curr)
                else:
                    peaks_final.append(p_curr)
            else:
                peaks_final.append(p_curr)

    return np.array(rr_final), np.array(peaks_final, dtype=int)


# ===== Main =====
OUT_PARQ.parent.mkdir(parents=True, exist_ok=True)

sleep_map = EEG_CFG.sleep_staging.stage_mapping
stage_vals = {s: sleep_map[s] for s in SLEEP_STAGES if s in sleep_map}
print(f"Sleep stage mapping: {stage_vals}")

print(f"\nLoading metadata: {EXCEL_PATH}")
meta = pd.read_excel(EXCEL_PATH)
meta = meta.loc[meta['Exp_type'] == EXP_TYPE,
                ['ID', 'Timestamp', 'epo_path']].dropna(subset=['epo_path'])
meta['Timestamp'] = pd.to_datetime(meta['Timestamp'], errors='coerce')
meta = meta.sort_values(['ID', 'Timestamp']).reset_index(drop=True)
meta['Order'] = meta.groupby('ID').cumcount() + 1
print(f"  Sessions: {len(meta)}  Subjects: {meta['ID'].nunique()}")

rows = []
for _, row in tqdm(meta.iterrows(), total=len(meta), desc='HRV stage-matched'):
    ID = row['ID']; order = int(row['Order'])
    condition = 'sham' if order == 4 else 'tVNS'

    # Prefer QC'd fif, fall back to raw_fin
    qc_fif  = row['epo_path'].replace('_epo.fif', '_raw_fin_ecg_qc.fif')
    fin_fif = row['epo_path'].replace('_epo.fif', '_raw_fin.fif')
    fif = qc_fif if Path(qc_fif).exists() else fin_fif
    if not Path(fif).exists():
        continue

    try:
        raw = mne.io.read_raw_fif(fif, preload=True, verbose='ERROR')
    except Exception:
        continue
    if 'ecg' not in raw.ch_names or 'sleep' not in raw.ch_names:
        continue

    sfreq = raw.info['sfreq']
    ecg_idx = raw.ch_names.index('ecg')
    slp_idx = raw.ch_names.index('sleep')
    ecg = raw.get_data(picks=[ecg_idx])[0]
    slp = raw.get_data(picks=[slp_idx])[0]
    bad = bad_annot_mask(raw)
    n = len(ecg)

    # Whole-recording R-peak detection
    try:
        _, info = nk.ecg_process(ecg, sampling_rate=int(sfreq))
        r_peaks_all = np.asarray(info.get('ECG_R_Peaks', []), dtype=int)
    except Exception:
        r_peaks_all = np.array([], dtype=int)
    if len(r_peaks_all) < 20:
        continue

    for phase in PHASES:
        win = get_phase_window_samples(raw, phase, sfreq)
        if win is None: continue
        p_s, p_e = win
        p_e = min(p_e, n)
        in_phase = np.zeros(n, dtype=bool); in_phase[p_s:p_e] = True

        for stage_name, stage_val in stage_vals.items():
            in_stage = (slp == stage_val)
            valid = in_phase & in_stage & (~bad)
            dur_valid = valid.sum() / sfreq

            base = dict(ID=ID, Order=order, Condition=condition, phase=phase,
                        sleep_stage=stage_name,
                        dur_valid_sec=float(dur_valid),
                        n_R_all=int(len(r_peaks_all)),
                        n_R_used=0, n_RR_used=0,
                        f_path=fif)

            if dur_valid < 30.0:   # too little data to compute HRV meaningfully
                rows.append(base); continue

            rr_sec, peaks_kept = valid_rr_and_peaks(r_peaks_all, valid, sfreq)
            base['n_R_used']  = int(len(peaks_kept))
            base['n_RR_used'] = int(len(rr_sec))
            if len(rr_sec) < MIN_RR_FOR_HRV:
                rows.append(base); continue

            do_freq = dur_valid >= MIN_DUR_FOR_FREQ_S
            metrics = compute_hrv_from_rr(rr_sec,
                                           r_peaks_kept=peaks_kept,
                                           sfreq=sfreq, do_frequency=do_freq)
            base.update(metrics)
            rows.append(base)

df_hrv = pd.DataFrame(rows)
df_hrv.to_parquet(OUT_PARQ, index=False)

print(f"\n  Saved: {OUT_PARQ}  ({len(df_hrv)} rows)")

# Availability summary
print("\nRows with HRV computed per (Condition × phase × sleep_stage):")
avail = df_hrv[df_hrv.n_RR_used >= MIN_RR_FOR_HRV].groupby(
    ['Condition', 'sleep_stage', 'phase']).size().unstack('phase', fill_value=0)
print(avail.to_string())

print("\nMedians per Condition × phase × sleep_stage (RMSSD, HF):")
for m in ['RMSSD', 'HF']:
    if m in df_hrv.columns:
        s = df_hrv.dropna(subset=[m]).groupby(['Condition','sleep_stage','phase'])[m].median().unstack('phase')
        print(f'\n  {m}:'); print(s.round(3).to_string())

print("\nDONE")
