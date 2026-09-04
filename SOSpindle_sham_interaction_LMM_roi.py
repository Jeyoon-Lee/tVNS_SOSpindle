# -*- coding: utf-8 -*-
"""
SO-Spindle Coupling: Sham Internal + tVNS vs Sham Interaction (ROI-level) v2
=============================================================================
v1과의 차이: Difference Score 모델링
  - 종속변수: diff = stage_value − baseline_value (same Order 내에서 사전 계산)
  - Script 1 (Sham):   diff ~ 1         + (1|ID)  → Intercept ≠ 0 검정
                        + Contrast: diff_recov − diff_stim ~ 1 + (1|ID)
  - Script 2 (Inter):  diff ~ Condition + (1|ID)  → Condition[T.tVNS] 주효과
    → Condition 주효과 = tVNS vs sham 변화량 차이
  - 루프: metric × ROI × stage (stage별 별도 모델)
  - FDR correction per (metric, stage)

UNIT 분기:
  - 'session' : (ID × Order) 관측치 — LMM random intercept가 처리
  - 'subject' : Order 평균 후 ID 단위

Output:
    - Data/{exp_type}/{exp_type}_SOSpindle_sham_LMM_roi_v2_results.csv
    - Data/{exp_type}/{exp_type}_SOSpindle_sham_contrast_roi_v2_results.csv
    - Data/{exp_type}/{exp_type}_SOSpindle_interaction_LMM_roi_v2_results.csv
      (written as {exp_type}_SOSpindle_180_interaction_LMM_roi_v2_results.csv
       because the name carries int(UP_STATE_WINDOW_DEG))

Consumed by:
  - SOSpindle_combined_figure.py (README 3.7, thesis Figure 4) reads
    {exp_type}_SOSpindle_180_interaction_LMM_roi_v2_results.csv for the
    Panel D Parietal ROI statistics (beta + FDR stars). That script FAILS
    without this one, so run this before the combined figure.
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

import numpy as np
import pandas as pd
from itertools import product
import warnings
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from utils.eeg_utils.config import EEG_CFG
from utils.eeg_utils.eeg_analysis import apply_FDR

# ===== CONFIG =====
exp_type    = 'TB'
BS_STAGE    = 'baseline'
TG_STAGES   = ['stimulation 1', 'recovery 1']
ROIS        = EEG_CFG.ROI
ALPHA       = 0.05
N_SUBJ      = 5
MIN_N_SO    = 10   # 저품질(noisy) 세션 필터
METRICS     = ['coupled_ratio', 'spindle_density', 'SO_density']

UNIT        = 'session'
# 'session' : each (ID × Order) treated as independent observation
# 'subject' : average across Orders per subject first

UP_STATE_WINDOW_DEG = 180.0 # 180.0 or 360.0
TERM_SHAM  = 'Intercept'
TERM_INTER = "C(Condition, Treatment(reference='sham'))[T.tVNS]"

sham_path  = f"Data/{exp_type}/{exp_type}_SOSpindle_{int(UP_STATE_WINDOW_DEG)}_sham_LMM_roi_v2_results.csv"
ct_path    = f"Data/{exp_type}/{exp_type}_SOSpindle_{int(UP_STATE_WINDOW_DEG)}_sham_contrast_roi_v2_results.csv"
inter_path = f"Data/{exp_type}/{exp_type}_SOSpindle_{int(UP_STATE_WINDOW_DEG)}_interaction_LMM_roi_v2_results.csv"

# ===== Load data =====
print(f"{exp_type} | MIN_N_SO: {MIN_N_SO} | {UNIT}")
print("Loading data ...")
if exp_type == 'TB+VIP':
    tb_df  = pd.read_parquet(f"Data/TB/TB_SOSpindle_DB.parquet")
    vip_df = pd.read_parquet(f"Data/VIP/VIP_SOSpindle_DB.parquet")
    tb_df['Exp_type']  = 'TB'
    vip_df['Exp_type'] = 'VIP'
    df_all = pd.concat([tb_df, vip_df], ignore_index=True)
else:
    df_all = pd.read_parquet(f'Data/{exp_type}/{exp_type}_SOSpindle_{int(UP_STATE_WINDOW_DEG)}_DB.parquet')

df_all = df_all[df_all['stage'].isin([BS_STAGE] + TG_STAGES)]

df_all['spindle_density'] = df_all['n_spindle'] / (df_all['duration_sec'] / 60)
df_all['SO_density']      = df_all['n_SO']      / (df_all['duration_sec'] / 60)
df_all['Condition']       = df_all['Order'].apply(lambda x: 'sham' if x == 4 else 'tVNS')

# Filter low-n_SO sessions (noise reduction)
n_before = len(df_all)
df_all = df_all[df_all['n_SO'] >= MIN_N_SO]
print(f"  n_SO ≥ {MIN_N_SO} filter: {n_before:,} → {len(df_all):,} rows ({100*len(df_all)/n_before:.1f}% kept)")

print(f"  Total subjects: {df_all['ID'].nunique()}")
print(f"  tVNS subjects:  {df_all[df_all['Condition']=='tVNS']['ID'].nunique()}")
print(f"  Sham subjects:  {df_all[df_all['Condition']=='sham']['ID'].nunique()}")

# ===== ROI 평균 계산 (Order 보존) =====
print("\nComputing ROI means ...")
roi_dfs = []
for roi_name, roi_chs in ROIS.items():
    sub_roi = df_all[df_all['ch'].isin(roi_chs)].copy()
    roi_mean = (
        sub_roi.groupby(['ID', 'Order', 'Condition', 'stage'])[METRICS]
               .mean().reset_index()
    )
    roi_mean['roi'] = roi_name
    roi_dfs.append(roi_mean)
df_roi = pd.concat(roi_dfs, ignore_index=True)


# ===== Difference score 사전 계산 (same Order 내에서 stage − baseline) =====
print("Computing difference scores (stage − baseline, within Order) ...")
bs = (
    df_roi[df_roi['stage'] == BS_STAGE]
    [['ID', 'Order', 'Condition', 'roi'] + METRICS]
    .rename(columns={m: f'{m}_bs' for m in METRICS})
)
df_stg = df_roi[df_roi['stage'] != BS_STAGE].copy()
df_stg = df_stg.merge(
    bs, on=['ID', 'Order', 'Condition', 'roi'], how='left'
)
for metric in METRICS:
    df_stg[f'diff_{metric}'] = df_stg[metric] - df_stg[f'{metric}_bs']

df_stg = df_stg.dropna(subset=[f'diff_{m}' for m in METRICS], how='all')


# ===== Helper: fallback LMM fit =====
def fit_lmm(formula, data, groups):
    md = smf.mixedlm(formula, data, groups=groups)
    mdf = None
    for method_opt in [['lbfgs'], ['bfgs'], ['nm'], ['cg']]:
        try:
            mdf = md.fit(method=method_opt, disp=False)
            break
        except Exception:
            continue
    return mdf


# ===================================================================
# Script 1: Sham Internal LMM  —  diff ~ 1 + (1|ID)
#   + Contrast: diff_recov − diff_stim ~ 1 + (1|ID)
# ===================================================================
print("\n[1] Running Sham internal LMM v2 (ROI-level) ...")

df_sham = df_stg[df_stg['Condition'] == 'sham'].copy()

rows_sham   = []
rows_ct     = []
errors_sham = []

for metric, roi_name in product(METRICS, ROIS.keys()):
    sub_all = df_sham[df_sham['roi'] == roi_name][
        ['ID', 'Order', 'stage', f'diff_{metric}']
    ].copy().rename(columns={f'diff_{metric}': 'diff'})

    for stage in TG_STAGES:
        sub_stage = sub_all[sub_all['stage'] == stage]
        if UNIT == 'subject':
            sub_stg = (
                sub_stage.groupby('ID')['diff'].mean()
                         .reset_index()
                         .rename(columns={'diff': 'diff_y'})
            )
        else:  # 'session'
            sub_stg = (
                sub_stage[['ID', 'Order', 'diff']]
                .rename(columns={'diff': 'diff_y'})
            )
        sub_stg = sub_stg.dropna(subset=['diff_y']).reset_index(drop=True)
        if sub_stg['ID'].nunique() < N_SUBJ:
            continue

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                warnings.filterwarnings("ignore",
                                        message="Random effects covariance is singular")

                mdf = fit_lmm("diff_y ~ 1", sub_stg, sub_stg['ID'])
                if mdf is None:
                    errors_sham.append(dict(
                        metric=metric, roi=roi_name, stage=stage,
                        error='All optimization methods failed'
                    ))
                    continue

            rows_sham.append(dict(
                metric=metric, roi=roi_name, stage=stage,
                term=TERM_SHAM,
                coef=float(mdf.params['Intercept']),
                z=float(mdf.tvalues['Intercept']),
                pval=float(mdf.pvalues['Intercept']),
                sig=mdf.pvalues['Intercept'] < ALPHA,
                n_obs=sub_stg.shape[0],
                n_subj=int(sub_stg['ID'].nunique()),
                converged=bool(mdf.converged),
            ))

        except Exception as e:
            errors_sham.append(dict(
                metric=metric, roi=roi_name, stage=stage, error=repr(e)
            ))
            continue

    # Contrast: diff_recov − diff_stim ~ 1
    if UNIT == 'subject':
        sub_stim = (
            sub_all[sub_all['stage'] == 'stimulation 1']
            .groupby('ID')['diff'].mean().rename('diff_stim')
        )
        sub_recov = (
            sub_all[sub_all['stage'] == 'recovery 1']
            .groupby('ID')['diff'].mean().rename('diff_recov')
        )
        common = sub_stim.index.intersection(sub_recov.index)
        if len(common) < N_SUBJ:
            continue
        ct_df = pd.DataFrame({
            'ID':       common,
            'contrast': (sub_recov.loc[common] - sub_stim.loc[common]).values,
        }).dropna().reset_index(drop=True)
    else:  # 'session' — pair stim/recov within same Order
        stim_df = (
            sub_all[sub_all['stage'] == 'stimulation 1']
            [['ID', 'Order', 'diff']].rename(columns={'diff': 'diff_stim'})
        )
        recov_df = (
            sub_all[sub_all['stage'] == 'recovery 1']
            [['ID', 'Order', 'diff']].rename(columns={'diff': 'diff_recov'})
        )
        ct_df = stim_df.merge(recov_df, on=['ID', 'Order'], how='inner')
        ct_df['contrast'] = ct_df['diff_recov'] - ct_df['diff_stim']
        ct_df = ct_df.dropna(subset=['contrast']).reset_index(drop=True)
        if ct_df['ID'].nunique() < N_SUBJ:
            continue

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            warnings.filterwarnings("ignore",
                                    message="Random effects covariance is singular")
            mdf_ct = fit_lmm("contrast ~ 1", ct_df, ct_df['ID'])
            if mdf_ct is None:
                continue

        rows_ct.append(dict(
            metric=metric, roi=roi_name,
            contrast='recovery 1 - stimulation 1',
            effect=float(mdf_ct.params['Intercept']),
            z=float(mdf_ct.tvalues['Intercept']),
            pval=float(mdf_ct.pvalues['Intercept']),
            sig=mdf_ct.pvalues['Intercept'] < ALPHA,
            n_obs=ct_df.shape[0],
            n_subj=int(ct_df['ID'].nunique()),
            converged=bool(mdf_ct.converged),
        ))

    except Exception as e:
        errors_sham.append(dict(
            metric=metric, roi=roi_name, stage='contrast', error=repr(e)
        ))

print(f"  Done: {len(rows_sham):,} stage tests, {len(rows_ct):,} contrast tests")

df_sham_out = pd.DataFrame(rows_sham)
df_sham_out = apply_FDR(df_sham_out, filter=['metric', 'stage'])
df_sham_out.to_csv(sham_path, index=False)

df_ct_out = pd.DataFrame(rows_ct)
if not df_ct_out.empty:
    df_ct_out['converged'] = True
    df_ct_out = apply_FDR(df_ct_out, filter=['metric'])
df_ct_out.to_csv(ct_path, index=False)
print(f"  Saved: {sham_path}")
print(f"  Saved: {ct_path}")


# ===================================================================
# Script 2: tVNS vs Sham Interaction LMM  —  diff ~ Condition + (1|ID)
# ===================================================================
print("\n[2] Running tVNS vs Sham interaction LMM v2 (ROI-level) ...")

rows_inter   = []
errors_inter = []

for metric, roi_name in product(METRICS, ROIS.keys()):
    sub_all = df_stg[df_stg['roi'] == roi_name][
        ['ID', 'Order', 'Condition', 'stage', f'diff_{metric}']
    ].copy().rename(columns={f'diff_{metric}': 'diff'})

    for stage in TG_STAGES:
        sub_stage = sub_all[sub_all['stage'] == stage]
        if UNIT == 'subject':
            sub_stg = (
                sub_stage.groupby(['ID', 'Condition'])['diff'].mean()
                         .reset_index()
                         .rename(columns={'diff': 'diff_y'})
            )
        else:  # 'session'
            sub_stg = (
                sub_stage[['ID', 'Order', 'Condition', 'diff']]
                .rename(columns={'diff': 'diff_y'})
            )
        sub_stg = sub_stg.dropna(subset=['diff_y']).reset_index(drop=True)

        if sub_stg['ID'].nunique() < N_SUBJ:
            continue
        if set(sub_stg['Condition'].unique()) != {'tVNS', 'sham'}:
            continue

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                warnings.filterwarnings("ignore",
                                        message="Random effects covariance is singular")

                formula = "diff_y ~ C(Condition, Treatment(reference='sham'))"
                mdf = fit_lmm(formula, sub_stg, sub_stg['ID'])

                if mdf is None:
                    errors_inter.append(dict(
                        metric=metric, roi=roi_name, stage=stage,
                        error='All optimization methods failed'
                    ))
                    continue

            rows_inter.append(dict(
                metric=metric, roi=roi_name, stage=stage,
                term=TERM_INTER,
                coef=float(mdf.params[TERM_INTER]),
                z=float(mdf.tvalues[TERM_INTER]),
                pval=float(mdf.pvalues[TERM_INTER]),
                sig=mdf.pvalues[TERM_INTER] < ALPHA,
                n_obs=sub_stg.shape[0],
                n_subj=int(sub_stg['ID'].nunique()),
                converged=bool(mdf.converged),
            ))

        except Exception as e:
            errors_inter.append(dict(
                metric=metric, roi=roi_name, stage=stage, error=repr(e)
            ))
            continue

print(f"  Done: {len(rows_inter):,} tests")

df_inter_out = pd.DataFrame(rows_inter)
df_inter_out = apply_FDR(df_inter_out, filter=['metric', 'stage'])
df_inter_out.to_csv(inter_path, index=False)
pd.DataFrame(errors_sham + errors_inter).to_csv(
    sham_path.replace('.csv', '_error_logs.csv'), index=False
)
print(f"  Saved: {inter_path}")


# ===================================================================
# Summary
# ===================================================================
print(f"\n{'='*60}")
print(f"===== Sham Internal v2: SO-Spindle (ROI-level) =====")
print(f"FDR-significant: {int(df_sham_out['sig_fdr'].sum())} / {len(df_sham_out)}")

for metric, stage in product(METRICS, TG_STAGES):
    sig = df_sham_out[
        (df_sham_out['metric'] == metric) &
        (df_sham_out['stage']  == stage) &
        (df_sham_out['sig_fdr'])
    ]
    if sig.empty:
        continue
    print(f"\n{metric} | {stage} vs {BS_STAGE}: {len(sig)} FDR-sig ROI(s)")
    for _, row in sig.iterrows():
        print(f"  {row['roi']}  coef={row['coef']:+.4f}, p_fdr={row['pval_fdr']:.4f}")

print(f"\n{'='*60}")
print(f"===== tVNS vs Sham Interaction v2: SO-Spindle (ROI-level) =====")
print(f"FDR-significant: {int(df_inter_out['sig_fdr'].sum())} / {len(df_inter_out)}")

for metric, stage in product(METRICS, TG_STAGES):
    sig = df_inter_out[
        (df_inter_out['metric'] == metric) &
        (df_inter_out['stage']  == stage) &
        (df_inter_out['sig_fdr'])
    ]
    if sig.empty:
        continue
    n_pos = (sig['coef'] > 0).sum()
    n_neg = (sig['coef'] < 0).sum()
    print(f"\n{metric} | {stage} × tVNS effect: {len(sig)} FDR-sig ROI(s)  "
          f"(tVNS>sham: {n_pos}, tVNS<sham: {n_neg})")
    for _, row in sig.iterrows():
        direction = 'tVNS>sham' if row['coef'] > 0 else 'tVNS<sham'
        print(f"  {row['roi']}  coef={row['coef']:+.4f}, "
              f"p_fdr={row['pval_fdr']:.4f} ({direction})")
