# -*- coding: utf-8 -*-
"""
F1 (coupled_ratio) robustness check: filter spindles by peak frequency
=======================================================================
Hypothesis: ~25% of detected spindles have broadband peak <10 Hz (alpha/SO
contamination). Does F1's tVNS > sham effect at stim 1 survive when we
require spindle peak frequency to be in 10-18 Hz?

Per session × channel:
  1) Detect SOs + spindles + coupling (deg=180, ±90° from SO peak)
  2) For each coupling_event's spindle, compute peak freq via Welch (±0.5s)
  3) Filter: keep coupling_events where spindle peak freq in [10, 18] Hz
  4) Recompute coupled_ratio = n_unique_coupled_SO / n_SO   (unfiltered + filtered)
  5) Per session aggregate (mean across P3, P4)
  6) Paired Wilcoxon: tVNS sessions vs sham sessions (matched by subject)

Compare to original F1 (unfiltered) result.
"""
#%%
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
from scipy.signal import welch
from scipy.stats import wilcoxon, mannwhitneyu
import mne

from utils.eeg_utils.eeg_preprocess import bad_annot_mask
from utils.eeg_utils.utils import group_consecutive
from utils.eeg_utils.SO_Spindle_coupling import Compute_SO_spindle_coupling
from utils.eeg_utils.config import EEG_CFG

# ===== CONFIG =====
exp_type      = 'TB'
STAGES        = ['baseline', 'stimulation 1']   # need both for diff-score LMM
TG_SLEEP      = 'N2'
PARIETAL_CHS  = ['P3', 'P4']
ORDERS        = [1, 2, 3, 4]
CONDITIONS    = {
    'tVNS': {'orders': [1, 2, 3]},
    'sham': {'orders': [4]},
}
UP_STATE_WINDOW_DEG = 180.0   # F1 original: ±90° from SO peak
TMIN, TMAX = -1.5, 1.5

# Filter thresholds for spindle peak freq (Welch ±0.5s of spindle peak)
PEAK_FILTERS = [(10, 18), (12, 16)]   # try both

SLEEP_MAPPING = EEG_CFG.sleep_staging.stage_mapping

OUT_PKL = Path(f'Data/{exp_type}/{exp_type}_F1_filtered_spindle_v2.pkl')   # v2: includes baseline
FIG_PATH = Path(f'figures/{exp_type}_F1_filtered_spindle.png')


def extract_N2_raw(raw, stage, sleep_label, sleep_mapping):
    target_val = sleep_mapping[sleep_label]
    stage_annot = next((a for a in raw.annotations if a['description'] == stage), None)
    if stage_annot is None: return None
    seg = raw.copy().crop(tmin=stage_annot['onset'],
                          tmax=min(stage_annot['onset']+stage_annot['duration'], raw.times[-1]))
    sleep_data = seg.get_data(picks='sleep')[0]
    slp = np.where(sleep_data == target_val)[0]
    if len(slp) == 0: return None
    segs = group_consecutive(slp)
    if not segs: return None
    return mne.concatenate_raws([
        seg.copy().crop(tmin=seg.times[s[0]], tmax=seg.times[s[-1]]) for s in segs
    ])


def spindle_peak_freq(raw_data, peak_sample, sfreq, win_sec=1.0, fmin=8, fmax=25):
    win_samp = int(win_sec * sfreq) // 2
    s = max(0, peak_sample - win_samp)
    e = min(len(raw_data), peak_sample + win_samp)
    seg = raw_data[s:e]
    if len(seg) < int(0.5 * sfreq): return np.nan
    freqs, psd = welch(seg, fs=sfreq, nperseg=min(len(seg), int(sfreq)), window='hann')
    band_mask = (freqs >= fmin) & (freqs <= fmax)
    if band_mask.sum() < 3: return np.nan
    return float(freqs[band_mask][np.argmax(psd[band_mask])])


# ==================================================================
# 1. Re-extract per session × channel
# ==================================================================
if OUT_PKL.exists():
    print(f"[1] Loading cache: {OUT_PKL}")
    with open(OUT_PKL, 'rb') as f:
        rows = pickle.load(f)
else:
    print("[1] Re-extracting (deg=180, with peak-freq lookup) ...")
    md = pd.read_excel('Data/Recording_metadata.xlsx')
    md = md.loc[md['Exp_type'] == exp_type, ['ID', 'Timestamp', 'epo_path']]
    md['Timestamp'] = pd.to_datetime(md['Timestamp'], errors='coerce')
    md = md.sort_values(['ID', 'Timestamp'])
    md['Order'] = md.groupby('ID').cumcount() + 1
    md = md.dropna().reset_index(drop=True)

    rows = []
    for _, row in tqdm(md.iterrows(), total=len(md), desc='subjects'):
        ID, order = row['ID'], int(row['Order'])
        if order not in ORDERS: continue
        raw_path = row['epo_path'].replace('_epo.fif', '_raw_fin.fif')
        if not Path(raw_path).exists(): continue
        cn_match = [cn for cn, cfg in CONDITIONS.items() if order in cfg['orders']]
        if not cn_match: continue
        cn = cn_match[0]

        try:
            raw = mne.io.read_raw_fif(raw_path, preload=True, verbose='ERROR')
        except Exception: continue

        for stage in STAGES:
            slp_cat = extract_N2_raw(raw, stage, TG_SLEEP, SLEEP_MAPPING)
            if slp_cat is None: continue
            bad_mask = bad_annot_mask(slp_cat)
            sfreq = slp_cat.info['sfreq']

            for ch in PARIETAL_CHS:
                if ch not in slp_cat.ch_names: continue
                try:
                    out = Compute_SO_spindle_coupling(
                        slp_cat, bad_mask=bad_mask, ch_name=ch,
                        tmin=TMIN, tmax=TMAX,
                        up_state_window_deg=UP_STATE_WINDOW_DEG,
                        plot_results=False, print_summary=False,
                    )
                except Exception: continue
                n_so = len(out['SOs'])
                ch_data = slp_cat.get_data(picks=ch)[0]

                ev_data = []
                for ev in out['coupling_events']:
                    sp = ev['spindle']
                    pkf = spindle_peak_freq(ch_data, sp['peak_sample'], sfreq)
                    ev_data.append(dict(
                        so_id=int(ev['trough_sample']),
                        spindle_peak_sample=int(sp['peak_sample']),
                        spindle_peak_freq=pkf,
                    ))

                rows.append(dict(
                    ID=ID, Order=order, Condition=cn, stage=stage, ch=ch,
                    n_so=n_so,
                    events=ev_data,
                ))

    OUT_PKL.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PKL, 'wb') as f:
        pickle.dump(rows, f)
    print(f"  Saved: {OUT_PKL}")


# ==================================================================
# 2. Compute coupled_ratio (unfiltered + per filter)
# ==================================================================
print(f"\n[2] Computing coupled_ratio per session × channel "
      f"({len(rows)} entries)...")

def coupled_ratio_with_filter(events, n_so, freq_band=None):
    """Return (n_unique_coupled_SO, coupled_ratio) with optional spindle freq filter."""
    if n_so == 0: return 0, 0.0
    if freq_band is None:
        kept_events = events
    else:
        lo, hi = freq_band
        kept_events = [e for e in events
                       if e['spindle_peak_freq'] is not None
                       and not np.isnan(e['spindle_peak_freq'])
                       and lo <= e['spindle_peak_freq'] <= hi]
    coupled_so_ids = set(e['so_id'] for e in kept_events)
    return len(coupled_so_ids), len(coupled_so_ids) / n_so

agg_rows = []
for r in rows:
    n_unfilt, cr_unfilt = coupled_ratio_with_filter(r['events'], r['n_so'])
    base = dict(ID=r['ID'], Order=r['Order'], Condition=r['Condition'],
                stage=r['stage'], ch=r['ch'], n_so=r['n_so'],
                n_coupled_unfilt=n_unfilt, cr_unfilt=cr_unfilt)
    for f_lo, f_hi in PEAK_FILTERS:
        n_f, cr_f = coupled_ratio_with_filter(r['events'], r['n_so'], (f_lo, f_hi))
        base[f'n_coupled_{f_lo}_{f_hi}'] = n_f
        base[f'cr_{f_lo}_{f_hi}'] = cr_f
    agg_rows.append(base)
agg_df = pd.DataFrame(agg_rows)

# Filter low-N SO sessions (matches original F1 LMM script: MIN_N_SO=10)
agg_df = agg_df[agg_df['n_so'] >= 10]
print(f"  After n_so >= 10 filter: {len(agg_df)} rows (session × ch × stage)")

# Average across P3, P4 → per-session × stage
sess_df = agg_df.groupby(['ID', 'Order', 'Condition', 'stage'], as_index=False).mean(numeric_only=True)
print(f"  Per (session × stage): {len(sess_df)}")
print(sess_df.groupby(['Condition','stage']).size().unstack(fill_value=0))

# Compute diff = stim 1 - baseline per (ID, Order, Condition)
cr_cols = ['cr_unfilt'] + [f'cr_{lo}_{hi}' for lo, hi in PEAK_FILTERS]
bs = sess_df[sess_df['stage']=='baseline'].set_index(['ID','Order','Condition'])[cr_cols]
st = sess_df[sess_df['stage']=='stimulation 1'].set_index(['ID','Order','Condition'])[cr_cols]
common = bs.index.intersection(st.index)
diff_df = (st.loc[common] - bs.loc[common]).reset_index()
diff_df.columns = ['ID','Order','Condition'] + [f'd_{c}' for c in cr_cols]
print(f"\n  Diff-score df: {len(diff_df)} sessions ({(diff_df.Condition=='tVNS').sum()} tVNS, "
      f"{(diff_df.Condition=='sham').sum()} sham), {diff_df.ID.nunique()} subjects")


# ==================================================================
# 3. Statistical tests — LMM on diff-score (matches original F1)
# ==================================================================
print(f"\n[3] LMM: diff_coupled_ratio ~ Condition (random intercept ID) ...")

import statsmodels.formula.api as smf
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', category=UserWarning)

cols_to_test = [f'd_{c}' for c in cr_cols]
print(f"\n  {'metric':<18}{'tVNS_eff':>11}{'sham_intercept':>16}{'z':>8}{'pval':>10}{'sig':>5}{'n_obs':>8}{'n_subj':>8}")
print("  " + "-" * 85)
results = []
for col in cols_to_test:
    sub = diff_df.dropna(subset=[col])
    try:
        m = smf.mixedlm(f'{col} ~ C(Condition, Treatment(reference="sham"))',
                        data=sub, groups=sub['ID']).fit(method='lbfgs')
        coef = m.params['C(Condition, Treatment(reference="sham"))[T.tVNS]']
        intc = m.params['Intercept']
        z = m.tvalues['C(Condition, Treatment(reference="sham"))[T.tVNS]']
        p = m.pvalues['C(Condition, Treatment(reference="sham"))[T.tVNS]']
        sig = '**' if p<0.01 else ('*' if p<0.05 else '')
        print(f"  {col:<18}{coef:>+11.5f}{intc:>+16.5f}{z:>8.3f}{p:>10.4f}{sig:>5}{len(sub):>8}{sub.ID.nunique():>8}")
        results.append(dict(metric=col, tVNS_effect=coef, sham_intercept=intc,
                            z=z, pval=p, sig=sig, n_obs=len(sub), n_subj=sub.ID.nunique()))
    except Exception as e:
        print(f"  {col:<18}LMM failed: {e}")

# Also: paired Wilcoxon (subject-mean diff)
print(f"\n  Paired Wilcoxon (subject-mean diff):")
print(f"  {'metric':<18}{'tVNS μ':>10}{'sham μ':>10}{'diff':>10}{'wlx_p':>10}{'n_pair':>8}")
for col in cols_to_test:
    subj_mean = diff_df.groupby(['ID','Condition'])[col].mean().unstack().dropna()
    if 'tVNS' in subj_mean.columns and 'sham' in subj_mean.columns:
        t = subj_mean['tVNS'].values; s = subj_mean['sham'].values
        try: _, p = wilcoxon(t, s)
        except: p = np.nan
        sig = '**' if (not np.isnan(p) and p<0.01) else ('*' if (not np.isnan(p) and p<0.05) else '')
        print(f"  {col:<18}{t.mean():>+10.4f}{s.mean():>+10.4f}{(t-s).mean():>+10.4f}{p:>9.4f}{sig:>3}{len(subj_mean):>8}")

pd.DataFrame(results).to_csv(f'Data/{exp_type}/{exp_type}_F1_filtered_spindle_results.csv', index=False)


# ==================================================================
# 4. Plot — diff-score per subject by condition
# ==================================================================
print(f"\n[4] Plotting diff-score comparison ...")
plt.rcParams.update({'figure.dpi': 150, 'font.size': 10})

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
COND_COLORS = {'tVNS': '#C06C84', 'sham': '#355C7D'}
labels = ['Unfiltered', 'Filter 10-18 Hz', 'Filter 12-16 Hz']

for ai, (col, lbl) in enumerate(zip(cols_to_test, labels)):
    ax = axes[ai]
    pos = {'tVNS': 0, 'sham': 1}
    for cn in ['tVNS', 'sham']:
        v = diff_df[diff_df['Condition']==cn][col].dropna().values
        ax.boxplot(v, positions=[pos[cn]], widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor=COND_COLORS[cn], alpha=0.5),
                   medianprops=dict(color='black'),
                   flierprops=dict(marker='o', markersize=3))
        ax.scatter(np.full(len(v), pos[cn]) + np.random.uniform(-0.10, 0.10, len(v)),
                   v, color=COND_COLORS[cn], alpha=0.6, s=18, zorder=4)
    ax.axhline(0, color='gray', lw=0.7, ls='--')
    r = next((rr for rr in results if rr['metric']==col), None)
    if r:
        sig = r['sig'] if r['sig'] else 'ns'
        ax.set_title(f'{lbl}\nLMM tVNS effect = {r["tVNS_effect"]:+.4f}\n'
                     f'p={r["pval"]:.4f} {sig}  (n_obs={r["n_obs"]}, n_subj={r["n_subj"]})',
                     fontsize=9)
    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels(['tVNS', 'sham'])
    ax.set_ylabel('Δ coupled_ratio  (stim1 − baseline)')

fig.suptitle(f'F1 robustness check — diff-score LMM with spindle peak freq filter | '
             f'Parietal × Stim 1', fontsize=11, fontweight='bold')

import os
os.makedirs('figures', exist_ok=True)
fig.savefig(FIG_PATH, dpi=200, bbox_inches='tight')
plt.show()
print(f"\nSaved: {FIG_PATH}")
print("\nDONE")
