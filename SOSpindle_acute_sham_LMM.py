# -*- coding: utf-8 -*-
"""
Sham Session Internal Analysis: SO-Spindle Coupling
=====================================================
Sham session (Order 4) 내부에서
baseline vs stimulation 1 vs recovery 1 변화 확인

Statistical method:
  - Linear Mixed Model (LMM):
    metric ~ C(stage, Treatment('baseline'))
  - Random intercept per subject (ID)
  - FDR correction per (metric, term) group

Output:
    - Data/{exp_type}/{exp_type}_SOSpindle_sham_LMM_results.csv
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
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
import statsmodels.formula.api as smf

from utils.eeg_utils.config import EEG_CFG
from utils.eeg_utils.eeg_analysis import apply_FDR

# ===== CONFIG =====
exp_type  = 'TB' # 'TB', 'TB+VIP'
STAGES    = ['baseline', 'stimulation 1', 'recovery 1']
BS_STAGE  = 'baseline'
TG_STAGES = ['stimulation 1', 'recovery 1']
EEG_CHS   = EEG_CFG.eeg_channel_names
ALPHA     = 0.05
N_SUBJ    = 5
METRICS   = ['coupled_ratio', 'spindle_density', 'SO_density', 'MRL']

TERMS = [
    f"C(stage, Treatment(reference='{BS_STAGE}'))[T.{stg}]"
    for stg in TG_STAGES
]

out_path = f"Data/{exp_type}/{exp_type}_SOSpindle_sham_LMM_results.csv"

# ===== Load data =====
print("Loading data ...")
df = pd.read_parquet(
    f'Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet'
)

# sham session만 (Order == 4)
df = df[df['Order'] == 4]
df = df[df['stage'].isin(STAGES)]

# spindle_density, SO_density 계산
df['spindle_density'] = df['n_spindle'] / (df['duration_sec'] / 60)
df['SO_density']      = df['n_SO']      / (df['duration_sec'] / 60)

df = df.dropna(subset=METRICS)

print(f"  Sham subjects: {df['ID'].nunique()}")
print(f"  Stages: {sorted(df['stage'].unique())}")
print(f"  Total rows: {len(df)}")
print(f"\n  Stage별 피험자 수:")
print(df.groupby('stage')['ID'].nunique())

# ===== LMM =====
print("\nRunning LMM (sham internal) ...")
rows       = []
error_logs = []

for metric, ch in product(METRICS, EEG_CHS):
    sub = df[df['ch'] == ch][['ID', 'stage', metric]].copy()

    # subject-level 평균 (sham은 Order 4 하나뿐이므로 평균 = 그대로)
    sub = (
        sub.groupby(['ID', 'stage'])[metric]
           .mean()
           .reset_index()
    )

    if sub['ID'].nunique() < N_SUBJ:
        continue

    sub_model = (
        sub.rename(columns={metric: 'y'})
           .dropna(subset=['y'])
           .reset_index(drop=True)
    )

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            warnings.filterwarnings("ignore",
                                    message="Random effects covariance is singular")

            md = smf.mixedlm(
                f"y ~ C(stage, Treatment(reference='{BS_STAGE}'))",
                sub_model, groups=sub_model['ID']
            )

            # fallback optimization
            mdf = None
            for method in [['lbfgs'], ['bfgs'], ['nm'], ['cg']]:
                try:
                    mdf = md.fit(method=method, disp=False)
                    break
                except Exception:
                    continue

            if mdf is None:
                error_logs.append(dict(
                    metric=metric, ch=ch,
                    error='All optimization methods failed'
                ))
                continue

        for term in mdf.params.index:
            if not term.startswith('C(stage'):
                continue
            rows.append(dict(
                metric    = metric,
                ch        = ch,
                term      = term,
                coef      = mdf.params[term],
                z         = mdf.tvalues[term],
                pval      = mdf.pvalues[term],
                sig       = mdf.pvalues[term] < ALPHA,
                n_obs     = sub_model.shape[0],
                n_subj    = sub_model['ID'].nunique(),
                converged = mdf.converged,
            ))

    except Exception as e:
        error_logs.append(dict(
            metric=metric, ch=ch, error=repr(e)
        ))
        continue

# ===== FDR correction =====
df_out   = pd.DataFrame(rows)
df_out   = apply_FDR(df_out, filter=['metric', 'term'])
df_error = pd.DataFrame(error_logs)

# ===== Save =====
df_out.to_csv(out_path, index=False)
df_error.to_csv(out_path.replace('.csv', '_error_logs.csv'), index=False)
print(f"  Saved: {out_path}")

# ===== Summary =====
print(f"\nSham Internal Analysis: SO-Spindle Coupling")
print(f"(compared to {BS_STAGE})\n")

for metric, term in product(METRICS, TERMS):
    sub = df_out[
        (df_out['metric'] == metric) &
        (df_out['term']   == term)
    ]
    sig_chs = sub[sub['sig_fdr']][['ch', 'coef']].values.tolist()
    if len(sig_chs) == 0:
        continue
    for stg in TG_STAGES:
        if stg in term:
            print(f"{metric} | {stg} vs {BS_STAGE}")
            print(f"    {len(sig_chs)} FDR-significant")
            ch_str = ', '.join(
                f"{ch}({'+'if coef>0 else '-'})"
                for ch, coef in sig_chs
            )
            print(f"    {ch_str}")

# ===== 기술 통계도 출력 =====
print("\n=== Sham: stage별 평균 ===")
print(df.groupby('stage')[METRICS].mean().round(3))
