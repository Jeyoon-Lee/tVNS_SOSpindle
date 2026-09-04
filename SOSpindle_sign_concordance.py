# -*- coding: utf-8 -*-
"""
SO-Spindle Chapter: Brain-Behavior Sign Concordance
====================================================
Pre-defined brain metrics (interaction LMM v2 FDR-유의 결과):
   1) Parietal × coupled_ratio   × Stimulation 1 (coef=+0.0647, p_fdr=0.0073)
   2) Parietal × spindle_density × Recovery 1    (coef=+1.5937, p_fdr=0.0356)
   (둘 다 tVNS > sham)

Quest: 3개 (PSQI, ISI, ESS) 모두 보고
FDR: 2 metrics × 3 quests = 6 검정에 대해 BH 보정

매칭:
   brain at Order k 의 (target_stage − baseline) → ΔQ_k = Q_k − Q_(k+1)
   양수 ΔQ = 점수 감소 = improvement

BRAIN_ORDERS_BY_EXPTYPE:
   TB  : [1, 2]      (Order 4 = sham → brain_Order 3 dQ는 sham 혼합)
   VIP : [1, 2, 3]   (모든 Order tVNS)

통계:
   Primary  : GEE binomial (subject cluster)
   Secondary: per-subject mean concordance + one-sample t-test

Output:
   Data/{exp_type}/{exp_type}_SOSpindle_sign_concordance_results.csv
"""
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

import numpy as np
import pandas as pd
import warnings
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial

from utils.quest_preprocess import load_and_add_Order_column
from utils.eeg_utils.config import EEG_CFG

warnings.filterwarnings("ignore")

# ===== CONFIG =====
exp_type     = 'TB'   # 'TB' | 'VIP' | 'TB+VIP'

# Pre-defined brain metric (R1 headline: Parietal coupled_ratio × stim 1)
# 각 entry: (label, ROI, metric, target_stage)
BRAIN_METRICS = [
    ('Parietal_coupled_ratio_stim',    'Parietal', 'coupled_ratio',   'stimulation 1'),
]
BS_STAGE     = 'baseline'

QUEST_COLS   = ['PSQI', 'ISI']

MIN_N_SO     = 2     # match R5 plot script (DO NOT raise: keeps near-threshold sessions)
MIN_N_PAIR   = 8
ALPHA        = 0.05

BRAIN_ORDERS_BY_EXPTYPE = {
    'TB':  [1, 2],
    'VIP': [1, 2, 3],
}

ROIS         = EEG_CFG.ROI

out_path = f"Data/{exp_type}/{exp_type}_SOSpindle_sign_concordance_results.csv"

print(f"=== SO-Spindle Chapter Sign Concordance ({exp_type}) ===")
print(f"  Brain metrics ({len(BRAIN_METRICS)}):")
for lab, roi, m, stg in BRAIN_METRICS:
    print(f"    - {lab}: {roi} | {m} | {stg} − {BS_STAGE}")
print(f"  Quests: {QUEST_COLS}")
print(f"  Total tests for FDR: {len(BRAIN_METRICS)} × {len(QUEST_COLS)} = "
      f"{len(BRAIN_METRICS) * len(QUEST_COLS)}")
print(f"  BRAIN_ORDERS by Exp_type: {BRAIN_ORDERS_BY_EXPTYPE}")


# ===================================================================
# 1. LOAD DATA — SOSpindle + quest
# ===================================================================
print("\n[1] Loading data ...")

if exp_type == 'TB+VIP':
    from utils.combine_TB_VIP import get_TB_VIP_combined
    so_all, q_combined = get_TB_VIP_combined(
        'Data/TB/TB_SOSpindle_DB.parquet',
        'Data/VIP/VIP_SOSpindle_DB.parquet',
    )
    q = q_combined[['ID', 'Exp_type', 'Order'] + QUEST_COLS].copy()
else:
    so_all = pd.read_parquet(f'Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet')
    so_all['Exp_type'] = exp_type
    _, df_a = load_and_add_Order_column(exp_type=exp_type)
    q = df_a.loc[df_a['Exp_type'] == exp_type,
                 ['ID', 'Exp_type', 'Order'] + QUEST_COLS].copy()

q = q.dropna(subset=['Order'])
q['Order'] = q['Order'].astype(int)
print(f"  Quest rows: {len(q)}, subjects: {q['ID'].nunique()}")
print(f"  SOSpindle rows: {len(so_all):,}")

# spindle_density 계산 (parquet에 없으면 derive)
if 'spindle_density' not in so_all.columns:
    so_all['spindle_density'] = so_all['n_spindle'] / (so_all['duration_sec'] / 60)


# ===================================================================
# 2. Build lagged ΔQ (Exp_type별 brain_Order 필터)
# ===================================================================
print("\n[2] Building lagged ΔQ ...")
q_wide = q.pivot_table(index=['ID', 'Exp_type'], columns='Order', values=QUEST_COLS)

dq_rows = []
for (sid, exp_t), row in q_wide.iterrows():
    valid_orders = BRAIN_ORDERS_BY_EXPTYPE.get(exp_t, [])
    for k in valid_orders:
        out = {'ID': sid, 'Exp_type': exp_t, 'brain_Order': k}
        for qn in QUEST_COLS:
            try:
                v_now  = row[(qn, k)]
                v_next = row[(qn, k + 1)]
                out[f'd{qn}'] = (
                    float(v_now - v_next)
                    if pd.notna(v_now) and pd.notna(v_next) else np.nan
                )
            except Exception:
                out[f'd{qn}'] = np.nan
        dq_rows.append(out)
dq = pd.DataFrame(dq_rows)
print(f"  Lagged ΔQ rows: {len(dq)}")
for qn in QUEST_COLS:
    print(f"    valid d{qn}: {dq[f'd{qn}'].notna().sum()}")


# ===================================================================
# 3. Helper — brain diff per (ROI, metric, target_stage)
# ===================================================================
def compute_brain_diff(roi_name, metric, target_stage):
    """Returns DataFrame [ID, Exp_type, brain_Order, bv]
       where bv = ROI_mean(metric, target_stage) − ROI_mean(metric, baseline)."""
    roi_chs = ROIS[roi_name]
    sub = so_all[(so_all['ch'].isin(roi_chs))
                 & (so_all['stage'].isin([BS_STAGE, target_stage]))
                 & (so_all['n_SO'] >= MIN_N_SO)].copy()

    so_roi = (
        sub.groupby(['ID', 'Exp_type', 'Order', 'stage'])[metric]
           .mean().reset_index()
    )
    pivot = so_roi.pivot_table(
        index=['ID', 'Exp_type', 'Order'],
        columns='stage', values=metric,
    ).reset_index()
    if target_stage not in pivot.columns or BS_STAGE not in pivot.columns:
        return pd.DataFrame(columns=['ID', 'Exp_type', 'brain_Order', 'bv'])
    pivot['bv'] = pivot[target_stage] - pivot[BS_STAGE]
    out = pivot[['ID', 'Exp_type', 'Order', 'bv']].dropna(subset=['bv'])
    out = out.rename(columns={'Order': 'brain_Order'})

    # Filter brain_Order per Exp_type
    masks = [(out['Exp_type'] == et) & (out['brain_Order'].isin(orders))
             for et, orders in BRAIN_ORDERS_BY_EXPTYPE.items()]
    combined = masks[0]
    for m in masks[1:]:
        combined = combined | m
    return out[combined]


# ===================================================================
# 4. SIGN CONCORDANCE TESTS — 2 metrics × 3 quests
# ===================================================================
print("\n[4] Running sign concordance tests (2 metrics × 3 quests) ...")

results = []
for label, roi_name, metric, target_stage in BRAIN_METRICS:
    print(f"\n  >> Brain metric: {label}")
    brain = compute_brain_diff(roi_name, metric, target_stage)
    print(f"     brain df rows: {len(brain)}, subjects: {brain['ID'].nunique()}")

    merged = brain.merge(dq, on=['ID', 'Exp_type', 'brain_Order'], how='inner')

    for qn in QUEST_COLS:
        dq_col = f'd{qn}'
        df_pair = merged[['ID', 'brain_Order', 'bv', dq_col]].dropna()
        df_pair = df_pair[(df_pair['bv'] != 0) & (df_pair[dq_col] != 0)]
        if len(df_pair) < MIN_N_PAIR:
            print(f"     {qn}: n={len(df_pair)} < {MIN_N_PAIR}, skipped")
            continue

        df_pair['concordant'] = (
            np.sign(df_pair['bv']) == np.sign(df_pair[dq_col])
        ).astype(int)

        n_total = len(df_pair)
        n_subj  = df_pair['ID'].nunique()
        n_conc  = int(df_pair['concordant'].sum())
        rate    = n_conc / n_total
        ci_lo, ci_hi = proportion_confint(n_conc, n_total, method='wilson')

        bp_qp = int(((df_pair['bv']>0) & (df_pair[dq_col]>0)).sum())
        bp_qn = int(((df_pair['bv']>0) & (df_pair[dq_col]<0)).sum())
        bn_qp = int(((df_pair['bv']<0) & (df_pair[dq_col]>0)).sum())
        bn_qn = int(((df_pair['bv']<0) & (df_pair[dq_col]<0)).sum())

        # Primary: GEE binomial (subject cluster)
        p_gee, beta_gee = np.nan, np.nan
        try:
            X = np.ones(n_total)
            gee = GEE(df_pair['concordant'].values, X,
                      groups=df_pair['ID'].values,
                      family=Binomial(),
                      cov_struct=Exchangeable())
            res_g = gee.fit()
            beta_gee = float(res_g.params[0])
            t_stat = float(res_g.tvalues[0])
            p_two = float(res_g.pvalues[0])
            p_gee = p_two/2 if t_stat > 0 else 1 - p_two/2
        except Exception:
            pass

        # Secondary: per-subject mean concordance + one-sample t-test
        subj_rates = df_pair.groupby('ID')['concordant'].mean()
        mean_rate  = float(subj_rates.mean())
        if subj_rates.shape[0] >= 5 and subj_rates.std(ddof=1) > 0:
            t_stat_s, p_two_s = stats.ttest_1samp(subj_rates.values, 0.5)
            p_subj = p_two_s/2 if t_stat_s > 0 else 1 - p_two_s/2
        else:
            t_stat_s, p_subj = np.nan, np.nan

        results.append({
            'brain_metric':       label,
            'roi':                roi_name,
            'metric':             metric,
            'target_stage':       target_stage,
            'quest':              qn,
            'n_obs':              n_total,
            'n_subj':             n_subj,
            'n_conc':             n_conc,
            'rate':               rate,
            'rate_ci_lo':         float(ci_lo),
            'rate_ci_hi':         float(ci_hi),
            'p_gee_one_sided':    p_gee,
            'beta_gee':           beta_gee,
            'mean_subj_rate':     mean_rate,
            't_subj':             float(t_stat_s) if not np.isnan(t_stat_s) else np.nan,
            'p_subj_one_sided':   p_subj,
            'bp_qp': bp_qp, 'bp_qn': bp_qn, 'bn_qp': bn_qp, 'bn_qn': bn_qn,
        })

res = pd.DataFrame(results)


# ===================================================================
# 5. FDR correction across all (metric × quest) tests
# ===================================================================
res['p_gee_fdr']  = np.nan
res['p_subj_fdr'] = np.nan
res['sig_gee']    = False
res['sig_subj']   = False

valid = res['p_gee_one_sided'].notna()
if valid.sum() >= 2:
    rej, p_fdr, _, _ = multipletests(res.loc[valid, 'p_gee_one_sided'].values,
                                     method='fdr_bh')
    res.loc[valid, 'p_gee_fdr'] = p_fdr
    res.loc[valid, 'sig_gee']   = rej

valid = res['p_subj_one_sided'].notna()
if valid.sum() >= 2:
    rej, p_fdr, _, _ = multipletests(res.loc[valid, 'p_subj_one_sided'].values,
                                     method='fdr_bh')
    res.loc[valid, 'p_subj_fdr'] = p_fdr
    res.loc[valid, 'sig_subj']   = rej

res.to_csv(out_path, index=False)
print(f"\n  Saved: {out_path}")


# ===================================================================
# 6. SUMMARY
# ===================================================================
print(f"\n{'='*82}")
print(f"  SOSpindle Chapter — Sign Concordance Summary ({exp_type})")
print(f"{'='*82}")

for label, roi_name, metric, target_stage in BRAIN_METRICS:
    print(f"\n>> {label}  [{roi_name} {metric} | {target_stage} − {BS_STAGE}]")
    sub = res[res['brain_metric'] == label]
    if sub.empty:
        print("    (no valid quest tests)")
        continue
    print(f"    {'Quest':<6} {'n':>4} {'rate':>6} {'p_gee':>8} {'p_gee_fdr':>10} "
          f"{'p_subj':>8} {'sig':>5}")
    print('    ' + '-' * 56)
    for _, r in sub.iterrows():
        sig_g = '*' if r['sig_gee'] else ''
        print(f"    {r['quest']:<6} {r['n_obs']:>4} {r['rate']:>6.0%} "
              f"{r['p_gee_one_sided']:>8.4f} {r['p_gee_fdr']:>10.4f} "
              f"{r['p_subj_one_sided']:>8.4f} {sig_g:>5}")
    print(f"    Contingency (brain↑ = Δmetric↑, quest↑ = improvement):")
    for _, r in sub.iterrows():
        print(f"      {r['quest']}: brain↑Q↑={r['bp_qp']}  brain↑Q↓={r['bp_qn']}  "
              f"brain↓Q↑={r['bn_qp']}  brain↓Q↓={r['bn_qn']}")

print(f"\n{'='*82}")
print(f"  FDR-significant overall (p_gee_fdr < {ALPHA}):")
sig = res[res['sig_gee']]
if sig.empty:
    print("    (none)")
else:
    for _, r in sig.iterrows():
        print(f"    {r['brain_metric']:35s} × {r['quest']:5s} | "
              f"{r['n_conc']}/{r['n_obs']} ({r['rate']:.0%}) "
              f"p_gee={r['p_gee_one_sided']:.4f}, p_fdr={r['p_gee_fdr']:.4f} *")
print("\nDONE")
