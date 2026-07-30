# -*- coding: utf-8 -*-
"""
HRV Step 1 — ECG Quality Check per TB session
=================================================
For each TB `_raw_fin.fif`:
  1) Load ECG channel
  2) Combine existing raw.annotations (BAD_AMP, BAD_Delta from EEG preprocessing)
     with ECG-specific bad detection:
        - Flat segments (std < threshold in rolling window)
        - Clipping / saturation (values at rail)
        - Gross artifact (|z| > threshold, held for > min duration)
  3) Save:
        - Per-session QC summary → Data/TB/TB_ECG_QC.parquet
        - Per-session diagnostic figure → figures/TB_ECG_QC/{ID}_{Order}_ecg_qc.png
        - Updated raw with 'BAD_ECG' annotations → keeps track for Step 2

Design goal: FAST visual + quantitative QC so you can decide which sessions
to exclude before running HRV analysis.

Output structure:
  Data/TB/TB_ECG_QC.parquet
    cols: ID, Order, f_path, dur_sec, bad_ecg_sec, bad_eeg_sec,
          bad_total_sec, bad_total_pct, n_flat_seg, n_clip_seg, n_artifact_seg,
          quality_score, quality_class

  figures/TB_ECG_QC/{ID}_O{Order}_ecg_qc.png
    Signal overview + zoomed view + bad segment overlay
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError:
    pass

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from tqdm import tqdm

from utils.eeg_utils.eeg_preprocess import bad_annot_mask

mne.set_log_level('ERROR')

# ===== CONFIG =====
EXP_TYPE     = 'TB'
EXCEL_PATH   = 'Data/Recording_metadata.xlsx'
OUT_PARQUET  = Path(f'Data/{EXP_TYPE}/{EXP_TYPE}_ECG_QC.parquet')
FIG_DIR      = Path(f'figures/{EXP_TYPE}_ECG_QC')

# Bad segment detection thresholds
FLAT_STD_UV        = 3.0        # std < 3 uV over rolling window = flat
FLAT_WIN_SEC       = 1.0        # rolling window for flat detection
CLIP_QUANTILE      = 0.999      # signal >= this quantile of |x| = potential clip
CLIP_MIN_SEC       = 0.5        # held for > this = flagged
ARTIFACT_Z         = 8.0        # |z| threshold for gross artifact
ARTIFACT_MIN_SEC   = 0.1

# Quality classification thresholds (on bad_total_pct across full recording)
QUAL_THRESH = {'good': 5.0, 'usable': 20.0}   # bad% <= 5 → good, <= 20 → usable, else poor


# ===== Helpers =====
def contiguous_groups(mask):
    """Return list of (start_idx, end_idx) for True runs in boolean mask."""
    if not mask.any():
        return []
    diff = np.diff(mask.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts, ends))


def detect_flat(ecg, sfreq, win_sec=1.0, std_thresh_uV=3.0):
    """Flag samples where rolling std < threshold. Returns boolean mask."""
    win = int(round(win_sec * sfreq))
    if win < 2: win = 2
    # rolling std via pandas
    s = pd.Series(ecg * 1e6)   # V → µV for std comparison
    rstd = s.rolling(window=win, min_periods=win, center=True).std().to_numpy()
    mask = np.nan_to_num(rstd, nan=std_thresh_uV + 1) < std_thresh_uV
    return mask


def detect_clip(ecg, sfreq, q=0.999, min_sec=0.5):
    """Flag samples where |ecg| holds >= q-quantile of |ecg| for > min_sec."""
    absx = np.abs(ecg)
    thr = np.quantile(absx, q)
    hit = absx >= thr
    # Only flag runs longer than min_sec
    mask = np.zeros_like(hit, dtype=bool)
    for s, e in contiguous_groups(hit):
        if (e - s) / sfreq >= min_sec:
            mask[s:e] = True
    return mask


def detect_artifact(ecg, sfreq, z_thresh=8.0, min_sec=0.1):
    """Flag samples where |z-score| > threshold, held for min_sec."""
    mu, sd = np.median(ecg), np.median(np.abs(ecg - np.median(ecg))) * 1.4826
    if sd == 0: return np.zeros_like(ecg, dtype=bool)
    z = np.abs((ecg - mu) / sd)
    hit = z > z_thresh
    mask = np.zeros_like(hit, dtype=bool)
    for s, e in contiguous_groups(hit):
        if (e - s) / sfreq >= min_sec:
            mask[s:e] = True
    return mask


def classify_quality(bad_pct):
    if bad_pct <= QUAL_THRESH['good']:   return 'good'
    if bad_pct <= QUAL_THRESH['usable']: return 'usable'
    return 'poor'


def make_qc_figure(t, ecg, bad_eeg, bad_ecg, save_path, title):
    """Overview + zoomed diagnostic figure."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), constrained_layout=True)

    # Top: full trace + bad regions
    ax = axes[0]
    ax.plot(t, ecg * 1e3, color='#333', linewidth=0.3)   # V → mV
    # shade bad regions
    for mask, color, label in [(bad_eeg, '#FFC0AA', 'BAD_EEG'),
                                (bad_ecg, '#FF6060', 'BAD_ECG')]:
        for s, e in contiguous_groups(mask):
            ax.axvspan(t[s], t[e-1], color=color, alpha=0.5, zorder=-1)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('ECG (mV)')
    ax.set_title(title, fontsize=10)
    ax.set_xlim(t[0], t[-1])

    # Bottom: a random 30s window inside a "clean" section for visual check
    good_mask = ~(bad_eeg | bad_ecg)
    if good_mask.any():
        # find a 30s clean window near middle of recording
        target = int(len(t) / 2)
        # find nearest good index
        cand = np.where(good_mask)[0]
        cand_center = cand[np.argmin(np.abs(cand - target))]
        win = int(30 * (1 / (t[1] - t[0])))   # 30s window in samples
        s = max(0, cand_center - win // 2)
        e = min(len(t), s + win)
        ax = axes[1]
        ax.plot(t[s:e], ecg[s:e] * 1e3, color='#333', linewidth=0.6)
        ax.set_xlabel('Time (s)'); ax.set_ylabel('ECG (mV)')
        ax.set_title('30-s clean window (visual check)', fontsize=9)
    else:
        axes[1].text(0.5, 0.5, 'No clean window found', ha='center', va='center',
                     transform=axes[1].transAxes, fontsize=10, color='red')
        axes[1].axis('off')

    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


# ===== Main =====
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

print(f"Loading metadata: {EXCEL_PATH}")
meta = pd.read_excel(EXCEL_PATH)
meta = meta.loc[meta['Exp_type'] == EXP_TYPE,
                ['ID', 'Timestamp', 'epo_path']].dropna(subset=['epo_path'])
meta['Timestamp'] = pd.to_datetime(meta['Timestamp'], errors='coerce')
meta = meta.sort_values(['ID', 'Timestamp']).reset_index(drop=True)
meta['Order'] = meta.groupby('ID').cumcount() + 1
print(f"  Sessions: {len(meta)}  Subjects: {meta['ID'].nunique()}")

rows = []
for _, row in tqdm(meta.iterrows(), total=len(meta), desc='ECG QC'):
    ID = row['ID']; order = int(row['Order'])
    raw_p = row['epo_path'].replace('_epo.fif', '_raw_fin.fif')
    if not Path(raw_p).exists():
        rows.append(dict(ID=ID, Order=order, f_path=raw_p, error='not found'))
        continue

    try:
        raw = mne.io.read_raw_fif(raw_p, preload=True, verbose='ERROR')
    except Exception as e:
        rows.append(dict(ID=ID, Order=order, f_path=raw_p, error=str(e)[:80]))
        continue

    if 'ecg' not in raw.ch_names:
        rows.append(dict(ID=ID, Order=order, f_path=raw_p, error='no ecg channel'))
        continue

    sfreq = raw.info['sfreq']
    ecg_idx = raw.ch_names.index('ecg')  # avoid str/type ambiguity
    ecg = raw.get_data(picks=[ecg_idx])[0]   # V units
    n = len(ecg)
    dur = n / sfreq

    # EEG-side bads
    bad_eeg = bad_annot_mask(raw)   # boolean, same length as data
    if len(bad_eeg) != n:
        # align if length mismatch (rare)
        bad_eeg = bad_eeg[:n] if len(bad_eeg) > n else np.pad(bad_eeg, (0, n - len(bad_eeg)))

    # ECG-side bads
    flat = detect_flat(ecg, sfreq, FLAT_WIN_SEC, FLAT_STD_UV)
    clip = detect_clip(ecg, sfreq, CLIP_QUANTILE, CLIP_MIN_SEC)
    artf = detect_artifact(ecg, sfreq, ARTIFACT_Z, ARTIFACT_MIN_SEC)
    bad_ecg = flat | clip | artf

    bad_total = bad_eeg | bad_ecg

    bad_eeg_sec = bad_eeg.sum() / sfreq
    bad_ecg_sec = bad_ecg.sum() / sfreq
    bad_total_sec = bad_total.sum() / sfreq
    bad_total_pct = 100.0 * bad_total_sec / dur

    # QC figure
    fig_path = FIG_DIR / f'{ID}_O{order}_ecg_qc.png'
    title = (f'{ID}  Order={order}  dur={dur:.0f}s  '
             f'bad_eeg={bad_eeg_sec:.0f}s  bad_ecg={bad_ecg_sec:.0f}s  '
             f'total_bad={bad_total_pct:.1f}%')
    t = np.arange(n) / sfreq
    make_qc_figure(t, ecg, bad_eeg, bad_ecg, fig_path, title)

    # Save updated raw with BAD_ECG annotations (append, don't overwrite)
    new_annots = []
    for s, e in contiguous_groups(bad_ecg):
        new_annots.append((t[s], (e - s) / sfreq, 'BAD_ECG'))
    if new_annots:
        onsets = [a[0] for a in new_annots]
        durs   = [a[1] for a in new_annots]
        descs  = [a[2] for a in new_annots]
        raw.annotations.append(onsets, durs, descs)
        # Save as *_ecg_qc.fif (don't overwrite the original)
        qc_fif = raw_p.replace('_raw_fin.fif', '_raw_fin_ecg_qc.fif')
        raw.save(qc_fif, overwrite=True, verbose='ERROR')

    quality_class = classify_quality(bad_total_pct)
    rows.append(dict(
        ID=ID, Order=order, f_path=raw_p, sfreq=sfreq,
        dur_sec=dur,
        bad_eeg_sec=bad_eeg_sec, bad_ecg_sec=bad_ecg_sec,
        bad_total_sec=bad_total_sec, bad_total_pct=bad_total_pct,
        n_flat_seg=len(contiguous_groups(flat)),
        n_clip_seg=len(contiguous_groups(clip)),
        n_artifact_seg=len(contiguous_groups(artf)),
        quality_class=quality_class,
        error=None,
    ))

df_qc = pd.DataFrame(rows)
df_qc.to_parquet(OUT_PARQUET, index=False)

print(f"\n  Saved: {OUT_PARQUET}  ({len(df_qc)} rows)")
print(f"  QC figures: {FIG_DIR}/*.png")
print()
print("Quality classification summary:")
print(df_qc['quality_class'].value_counts(dropna=False).to_string())
print()
print("Sessions with high bad % (top 10):")
print(df_qc.nlargest(10, 'bad_total_pct')[['ID', 'Order', 'dur_sec',
                                            'bad_total_pct', 'quality_class']].to_string(index=False))
print("\nDONE")
