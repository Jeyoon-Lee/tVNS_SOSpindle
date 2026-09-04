# -*- coding: utf-8 -*-
"""
Acute tVNS Effect on SO-Spindle Coupling
==========================================
Compares: Baseline vs Stimulation 1 vs Recovery 1
Excludes: Order == 4 (sham stimulation session)

Statistical method:
  - Linear Mixed Model (LMM): metric ~ C(stage, Treatment('baseline'))
  - Random intercept per subject (ID)
  - FDR correction per (metric, term) group

  - Contrast test: recovery 1 - stimulation 1

Output data (saved to Data/):
    - Data/{exp_type}/{exp_type}_SOSpindle_acute_LMM_results.csv
    - Data/{exp_type}/{exp_type}_SOSpindle_acute_contrast_results.csv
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
exp_type   = 'TB' # 'TB', 'TB+VIP'
STAGES     = ['baseline', 'stimulation 1', 'recovery 1']
BS_STAGE   = 'baseline'
TG_STAGES  = ['stimulation 1', 'recovery 1']
EEG_CHS    = EEG_CFG.eeg_channel_names
ALPHA      = 0.05
N_SUBJ     = 5
MIN_N_SO   = 10   # 저품질(noisy) 세션 필터 — baseline noise propagation 방지

# 분석할 지표
METRICS    = ['MRL', 'coupled_ratio', 'spindle_density', 'SO_density']

# Power 코드와 동일하게 subject-level 평균 사용
UNIT       = 'session'

TERMS = [
    f"C(stage, Treatment(reference='{BS_STAGE}'))[T.{stg}]"
    for stg in TG_STAGES
]

lmm_path = f"Data/{exp_type}/{exp_type}_SOSpindle_acute_LMM_results.csv"
ct_path  = f"Data/{exp_type}/{exp_type}_SOSpindle_acute_contrast_results.csv"

# ===== Load & filter data =====
print("Loading data ...")
if exp_type == 'TB+VIP':
    from utils.combine_TB_VIP import get_TB_VIP_combined
    tb_path = f"Data/TB/TB_SOSpindle_DB.parquet"
    vip_path = f"Data/VIP/VIP_SOSpindle_DB.parquet"
    df, _ = get_TB_VIP_combined(tb_path, vip_path)
    df = df[~((df['Exp_type'] == 'TB') & (df['Order'] == 4))] # exclude sham session
else:
    df = pd.read_parquet(f"Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet").dropna()
    df = df[df['Order'] != 4] # exclude sham session
df = df[df['stage'].isin(STAGES)]

# spindle_density, SO_density 계산
df['spindle_density'] = df['n_spindle'] / (df['duration_sec'] / 60)
df['SO_density']      = df['n_SO']      / (df['duration_sec'] / 60)

# Filter low-n_SO sessions (noise reduction)
n_before = len(df)
df = df[df['n_SO'] >= MIN_N_SO]
print(f"  n_SO ≥ {MIN_N_SO} filter: {n_before:,} → {len(df):,} rows ({100*len(df)/n_before:.1f}% kept)")

print(f"  Subjects: {df['ID'].nunique()}, "
      f"Orders: {sorted(df['Order'].unique())}")
print(f"  Channels: {df['ch'].nunique()}")
print(f"  Total rows: {len(df)}")

# ===== LMM =====
print("Running LMM ...")
rows       = []
rows_ct    = []
error_logs = []

for metric, ch in product(METRICS, EEG_CHS):
    sub = df[df['ch'] == ch][['ID', 'Order', 'stage', metric]].copy()

    if UNIT == 'subject':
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

            # ── fallback optimization ──
            mdf = None
            for method in [['lbfgs'], ['bfgs'], ['nm'], ['cg']]: # lbfgs 사용 시 -> LinAlgError:Singular matrix <- bfgs 모델 사용
                try:
                    mdf = md.fit(method=method, disp=False)
                    break
                except Exception:
                    continue

            if mdf is None:
                error_logs.append(dict(
                    model='LMM', metric=metric, ch=ch,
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

        # Contrast: recovery 1 − stimulation 1
        try:
            params   = mdf.params.index.tolist()
            idx_rec  = params.index(TERMS[1])
            idx_stim = params.index(TERMS[0])

            k_fe = mdf.k_fe
            r    = np.zeros((1, k_fe))
            r[0, idx_rec]  =  1
            r[0, idx_stim] = -1
            ct = mdf.t_test(r)

            rows_ct.append(dict(
                metric    = metric,
                ch        = ch,
                contrast  = "recovery 1 - stimulation 1",
                effect    = float(ct.effect[0]),
                t         = ct.tvalue[0].item(),
                pval      = float(ct.pvalue),
                sig       = float(ct.pvalue) < ALPHA,
                ci_low    = float(ct.conf_int()[0, 0]),
                ci_high   = float(ct.conf_int()[0, 1]),
                n_obs     = sub_model.shape[0],
                n_subj    = sub_model['ID'].nunique(),
                converged = mdf.converged
            ))

        except Exception as e_ct:
            error_logs.append(dict(
                model='Contrast', metric=metric, ch=ch, error=repr(e_ct)
            ))

    except Exception as e:
        error_logs.append(dict(
            model='LMM', metric=metric, ch=ch, error=repr(e)
        ))
        continue

# ===== FDR correction =====
df_lmm = pd.DataFrame(rows)
df_lmm = apply_FDR(df_lmm, filter=['metric', 'term'])

df_ct        = pd.DataFrame(rows_ct)
df_error     = pd.DataFrame(error_logs)

# ===== Save =====
df_lmm.to_csv(lmm_path,  index=False)
df_ct.to_csv(ct_path,    index=False)
df_error.to_csv(lmm_path.replace('.csv', '_error_logs.csv'), index=False)

print(f"  Saved: {lmm_path}")
print(f"  Saved: {ct_path}")

# ===== Summary =====
print(f"\nAcute tVNS Effect on SO-Spindle Coupling")
print(f"(compared to {BS_STAGE})\n")

# 
for metric, term in product(METRICS, TERMS):
    sub = df_lmm[
        (df_lmm['metric'] == metric) &
        (df_lmm['term']   == term)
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

# recovery vs stimulation 비교
print("=== Contrast: recovery 1 - stimulation 1 ===")
for metric in METRICS:
    sub = df_ct[df_ct['metric'] == metric]
    sig_chs = sub[sub['sig']][['ch','effect']].values.tolist()
    if len(sig_chs) == 0:
        print(f"{metric}: n.s.")
    else:
        ch_str = ', '.join(
            f"{ch}({'+'if e>0 else '-'})"
            for ch, e in sig_chs
        )
        print(f"{metric}: {len(sig_chs)}개 유의 → {ch_str}")