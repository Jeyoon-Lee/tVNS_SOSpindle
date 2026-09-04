# -*- coding: utf-8 -*-
"""
Extract SO up-state slope & duration per event (Parietal P3+P4)
================================================================
For each detected SO:
  up_slope_uVps   : (peak_value - trough_value) / (peak_time - trough_time)  [μV/s]
                    = rising slope during trough → peak transition
  up_dur_rise_s   : peak_time - trough_time                                  [s]
                    = time of rising up-state (trough → peak)
  up_dur_zc_s     : duration of positive portion around peak (zero-crossings) [s]
                    = full up-state duration when signal > 0
  trough_value_uV : SO trough value (negative peak)                          [μV]
  peak_value_uV   : SO peak value (positive peak)                            [μV]
  amplitude_uV    : peak - trough                                            [μV] (sanity check)

All using SO band-pass filtered signal (matches phase calculation).
Saved per-event and per-session aggregates.
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import mne
from scipy.signal import hilbert
from tqdm import tqdm

from utils.eeg_utils.config import EEG_CFG
from utils.eeg_utils.eeg_preprocess import bad_annot_mask
from utils.eeg_utils.SO_Spindle_coupling import detect_SOs, bandpass_filter
from utils.eeg_utils.utils import group_consecutive

EXP_TYPE      = 'TB'
EXCEL_PATH    = 'Data/Recording_metadata.xlsx'
TG_STAGES     = ['baseline', 'stimulation 1', 'recovery 1']
TG_SLEEP      = 'N2'
ROI_CHS       = ['P3', 'P4']
SLEEP_MAPPING = EEG_CFG.sleep_staging.stage_mapping
SO_BAND       = (0.16, 1.25)   # match SO detection band

OUT_PKL = f'Data/{EXP_TYPE}/{EXP_TYPE}_SO_upstate_events.pkl'
OUT_CSV = f'Data/{EXP_TYPE}/{EXP_TYPE}_SO_upstate_session.csv'


# ===== Helpers =====
def extract_N2_raw(raw, stage, sleep_label, sleep_mapping):
    target_val = sleep_mapping[sleep_label]
    stage_annot = next((a for a in raw.annotations if a['description'] == stage), None)
    if stage_annot is None:
        return None
    onset, duration = stage_annot['onset'], stage_annot['duration']
    seg = raw.copy().crop(tmin=onset, tmax=min(onset + duration, raw.times[-1]))
    sleep_data = seg.get_data(picks='sleep')[0]
    slp_indice = np.where(sleep_data == target_val)[0]
    if len(slp_indice) == 0:
        return None
    seg_indices = group_consecutive(slp_indice)
    if not seg_indices:
        return None
    parts = []
    for idx in seg_indices:
        parts.append(seg.copy().crop(
            tmin=seg.times[idx[0]], tmax=seg.times[idx[-1]]
        ))
    return mne.concatenate_raws(parts) if parts else None


def compute_up_state_metrics(filt_signal, sfreq, trough_sample, peak_sample, start_sample, end_sample):
    """
    Returns dict with up-state slope, durations, and trough/peak values.
    """
    trough_value = float(filt_signal[trough_sample])
    peak_value   = float(filt_signal[peak_sample])
    amp_uV       = (peak_value - trough_value) * 1e6

    # 1. Up-state rising slope (trough → peak)
    rise_dt_s = (peak_sample - trough_sample) / sfreq
    if rise_dt_s > 1e-6:
        up_slope_uVps = amp_uV / rise_dt_s
    else:
        up_slope_uVps = np.nan

    # 2. Up-state rising duration
    up_dur_rise_s = rise_dt_s

    # 3. Up-state zero-crossing duration: find nearest zero crossings on either side of peak
    # within the SO event boundary
    seg = filt_signal[start_sample:end_sample]
    peak_in_seg = peak_sample - start_sample
    # Find rising zero crossing before peak
    pre = seg[:peak_in_seg]
    sign_changes_pre = np.where(np.diff(np.sign(pre)) > 0)[0]  # positive crossings
    zc_pre_in_seg = sign_changes_pre[-1] if len(sign_changes_pre) > 0 else None
    # Find falling zero crossing after peak
    post = seg[peak_in_seg:]
    sign_changes_post = np.where(np.diff(np.sign(post)) < 0)[0]  # negative crossings
    zc_post_in_seg = peak_in_seg + sign_changes_post[0] if len(sign_changes_post) > 0 else None

    if zc_pre_in_seg is not None and zc_post_in_seg is not None:
        up_dur_zc_s = (zc_post_in_seg - zc_pre_in_seg) / sfreq
    else:
        up_dur_zc_s = np.nan

    return dict(
        trough_value_uV=trough_value*1e6,
        peak_value_uV=peak_value*1e6,
        amp_uV=amp_uV,
        up_slope_uVps=up_slope_uVps,
        up_dur_rise_s=up_dur_rise_s,
        up_dur_zc_s=up_dur_zc_s,
    )


# ===== Main extraction =====
if Path(OUT_PKL).exists():
    print(f"[CACHE] Reusing {OUT_PKL}")
    with open(OUT_PKL, 'rb') as f:
        all_events = pickle.load(f)
    print(f"  {len(all_events):,} SO events loaded.")
else:
    print(f"Loading metadata: {EXCEL_PATH}")
    meta_df = pd.read_excel(EXCEL_PATH)
    meta_df = meta_df.loc[meta_df['Exp_type'] == EXP_TYPE,
                          ['ID', 'Timestamp', 'epo_path']]
    meta_df['Timestamp'] = pd.to_datetime(meta_df['Timestamp'], errors="coerce")
    meta_df = meta_df.sort_values(['ID', 'Timestamp'])
    meta_df['Order'] = meta_df.groupby('ID').cumcount() + 1
    meta_df = meta_df.dropna().reset_index(drop=True)
    print(f"  {len(meta_df)} sessions  |  {meta_df['ID'].nunique()} subjects")

    print(f"\nExtracting SO up-state metrics  |  ROI={ROI_CHS}  |  N2 only ...")
    all_events = []

    for _, row in tqdm(meta_df.iterrows(), total=len(meta_df), desc='subjects'):
        ID = row['ID']
        order = int(row['Order'])
        raw_path = row['epo_path'].replace('_epo.fif', '_raw_fin.fif')
        if not Path(raw_path).exists():
            continue
        try:
            raw = mne.io.read_raw_fif(raw_path, preload=True, verbose='ERROR')
        except Exception:
            continue

        for stage in TG_STAGES:
            slp_cat = extract_N2_raw(raw, stage, TG_SLEEP, SLEEP_MAPPING)
            if slp_cat is None:
                continue
            bad_mask = bad_annot_mask(slp_cat)
            duration_sec = float(slp_cat.times[-1] - slp_cat.times[0])

            for ch in ROI_CHS:
                if ch not in slp_cat.ch_names:
                    continue
                try:
                    SOs = detect_SOs(slp_cat, bad_mask, ch)
                except Exception:
                    continue
                if not SOs:
                    continue

                # Filter raw for up-state metric calculation
                filt = bandpass_filter(slp_cat, ch, *SO_BAND)
                sfreq = slp_cat.info['sfreq']

                for so in SOs:
                    metrics = compute_up_state_metrics(
                        filt, sfreq,
                        so['trough_sample'], so['peak_sample'],
                        so['start_sample'], so['end_sample']
                    )
                    all_events.append(dict(
                        ID=ID, Order=order, stage=stage, ch=ch,
                        trough_time=so['trough_time'],
                        peak_time=so['peak_time'],
                        full_duration_sec=(so['end_sample'] - so['start_sample']) / sfreq,
                        duration_sec=duration_sec,
                        **metrics,
                        f_path=raw_path,
                    ))

    Path(OUT_PKL).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PKL, 'wb') as f:
        pickle.dump(all_events, f)
    print(f"\nSaved per-event pkl: {OUT_PKL}  ({len(all_events):,} events)")


# ===== Per-session aggregate =====
df_ev = pd.DataFrame(all_events)
df_ev['Condition'] = df_ev['Order'].apply(lambda x: 'sham' if x==4 else 'tVNS')
print(f"\nEvents per stage × Condition:")
print(df_ev.groupby(['stage','Condition']).size().unstack(fill_value=0))

agg_rows = []
for (ID, Order, stage), grp in df_ev.groupby(['ID','Order','stage']):
    cond = 'sham' if Order==4 else 'tVNS'
    duration_sec = grp['duration_sec'].iloc[0]
    agg_rows.append(dict(
        ID=ID, Order=Order, Condition=cond, stage=stage,
        n_SO=len(grp),
        duration_sec=duration_sec,
        # Up-state metrics — mean & SD across events
        up_slope_mean=grp['up_slope_uVps'].mean(),
        up_slope_sd=grp['up_slope_uVps'].std(ddof=1),
        up_dur_rise_mean=grp['up_dur_rise_s'].mean(),
        up_dur_rise_sd=grp['up_dur_rise_s'].std(ddof=1),
        up_dur_zc_mean=grp['up_dur_zc_s'].mean(),
        up_dur_zc_sd=grp['up_dur_zc_s'].std(ddof=1),
        # SO morphology basics
        trough_value_mean_uV=grp['trough_value_uV'].mean(),
        peak_value_mean_uV=grp['peak_value_uV'].mean(),
        amp_mean_uV=grp['amp_uV'].mean(),
        full_duration_mean=grp['full_duration_sec'].mean(),
    ))

df_session = pd.DataFrame(agg_rows)
df_session.to_csv(OUT_CSV, index=False)
print(f"\nSaved per-session csv: {OUT_CSV}  ({len(df_session)} rows)")
print(df_session.head(3).T.to_string())

print("\nDONE")
