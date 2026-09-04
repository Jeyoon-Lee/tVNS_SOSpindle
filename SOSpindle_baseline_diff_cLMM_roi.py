#%%
"""
SOSpindle Baseline Consistency: Categorical Order LMM (ROI-level, Primary)
============================================================================
Goal:
  자극 전 baseline SOSpindle metric이 session(Order) 간 일관성이 있음을
  ROI 수준에서 검정.

Model:
  metric ~ C(Order, Treatment(reference=1)) + (1|ID)
    - Primary  : Omnibus Wald χ² test (어떤 Order 효과든 존재하는가)
                 → MixedLM에서는 잔차 df가 모호해 F-test 대신 χ² 사용
    - Follow-up: Pairwise contrasts

Metrics: coupled_ratio, spindle_density, SO_density, MRL

Outputs:
  - {prefix}_results.csv     : C(Order)[T.k] 계수
  - {prefix}_pairwise.csv    : 모든 쌍별 대비
  - {prefix}_omnibus.csv     : Omnibus Wald χ² test (Primary)

Consumed by:
  - SOSpindle_baseline_consistency_plot.py (README 3.8 R1) reads
    {prefix}_omnibus.csv and prints χ² / p / n_subj into the figure title.
    That script FAILS without this one, so run this first.

NOTE (thesis provenance):
  The thesis reported this analysis from an earlier base DB
  (Data/TB/TB_SOSpindle_DB.parquet, generated 2025-04-25) which was
  superseded by TB_SOSpindle_180_DB.parquet and is no longer on disk.
  The input path was updated to the current DB. The conclusion is
  unchanged (0 / 20 omnibus tests FDR-significant → baseline consistency
  supported), but the numbers shift slightly, e.g. coupled_ratio × Parietal:
      thesis   χ²(3) = 0.438, p = 0.932, n = 46
      current  χ²(3) = 0.115, p = 0.990, n = 47
"""
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from itertools import product, combinations
from collections import defaultdict
import warnings
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from scipy.stats import chi2 as _chi2dist
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from utils.eeg_utils.config import EEG_CFG
from utils.eeg_utils.eeg_analysis import apply_FDR

# ===== CONFIG =====
exp_type    = 'TB'   # 'TB', 'VIP', 'TB+VIP'
ROIS        = EEG_CFG.ROI
METRICS     = ['coupled_ratio', 'spindle_density', 'SO_density', 'MRL']
ORDERS      = [1, 2, 3, 4]   # sham(Order 4) 포함
REF_ORDER   = 1
ALPHA       = 0.05
N_SUBJ      = 5

if exp_type == 'TB+VIP':
    Path("Data/TB+VIP").mkdir(exist_ok=True)
prefix    = f"Data/{exp_type}/{exp_type}_SOSpindle_baseline_diff_cLMM_roi"
out_path  = f"{prefix}_results.csv"
ct_path   = f"{prefix}_pairwise.csv"
om_path   = f"{prefix}_omnibus.csv"

PLOT_INDIV = False
fig_dir = "figures/Baseline_LMM/SOSpindle_cLMM_roi"
Path(fig_dir).mkdir(parents=True, exist_ok=True)

# ===== Load data: Baseline Only =====
print(f"Loading SOSpindle data (baseline only) ...")
if exp_type == 'TB+VIP':
    tb_df  = pd.read_parquet(f"Data/TB/TB_SOSpindle_DB.parquet")
    vip_df = pd.read_parquet(f"Data/VIP/VIP_SOSpindle_DB.parquet")
    tb_df['Exp_type']  = 'TB'
    vip_df['Exp_type'] = 'VIP'
    df = pd.concat([tb_df, vip_df], ignore_index=True)
    df = df[~((df['Exp_type'] == 'VIP') & (df['Order'] == 4))]
else:
    df = pd.read_parquet(f"Data/{exp_type}/{exp_type}_SOSpindle_180_DB.parquet")

df = df[df['stage'] == 'baseline']
df = df[df['Order'].isin(ORDERS)]

# Compute density metrics (events per minute)
df['spindle_density'] = df['n_spindle'] / (df['duration_sec'] / 60)
df['SO_density']      = df['n_SO']      / (df['duration_sec'] / 60)

print(f"  Total subjects: {df['ID'].nunique()}")
print(f"  Orders: {sorted(df['Order'].unique())}")


# ===== ROI 평균 계산 (Order 보존) =====
print("\nComputing ROI means ...")
roi_dfs = []
for roi_name, roi_chs in ROIS.items():
    sub_roi = df[df['ch'].isin(roi_chs)].copy()
    grp_cols = ['ID', 'Order']
    roi_mean = (
        sub_roi.groupby(grp_cols)[METRICS]
               .mean().reset_index()
    )
    roi_mean['roi'] = roi_name
    roi_dfs.append(roi_mean)
df_roi = pd.concat(roi_dfs, ignore_index=True)
print(f"  ROI df: {len(df_roi)} rows, ROIs: {list(ROIS.keys())}")


# ===== Categorical LMM =====
print("\nRunning categorical Order LMM (ROI-level)...")
PAIRS = list(combinations(ORDERS, 2))

rows       = []
rows_pair  = []
rows_omni  = []
error_logs = []
indiv_data = defaultdict(dict)


def _term(o):
    return f'C(Order, Treatment(reference={REF_ORDER}))[T.{o}]'

def _build_contrast(params_idx, k_fe, o1, o2):
    r = np.zeros((1, k_fe))
    t1, t2 = _term(o1), _term(o2)
    if t2 in params_idx:
        r[0, params_idx.index(t2)] = 1
    if o1 != REF_ORDER and t1 in params_idx:
        r[0, params_idx.index(t1)] = -1
    return r


for metric, roi_name in product(METRICS, ROIS.keys()):
    sub = df_roi[df_roi['roi'] == roi_name][['ID', 'Order', metric]].copy()
    sub = sub.dropna(subset=[metric])
    sub = sub.groupby(['ID', 'Order'])[metric].mean().reset_index()
    if sub['ID'].nunique() < N_SUBJ:
        continue

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            warnings.filterwarnings("ignore",
                message="Random effects covariance is singular")

            md = smf.mixedlm(
                f"{metric} ~ C(Order, Treatment(reference={REF_ORDER}))",
                sub, groups=sub['ID']
            )
            mdf = None
            for method_opt in [['lbfgs'], ['bfgs'], ['nm'], ['cg']]:
                try:
                    mdf = md.fit(method=method_opt, disp=False)
                    break
                except Exception:
                    continue
            if mdf is None:
                error_logs.append({"metric":metric, "roi":roi_name,
                                   "error":"all optimizers failed"})
                continue

        params_idx = list(mdf.params.index)
        k_fe       = mdf.k_fe
        indiv_data[(metric, roi_name)] = sub.copy()

        # 1) Each categorical coefficient (Order k vs REF)
        for term in params_idx:
            if not term.startswith('C(Order'):
                continue
            rows.append({
                "metric": metric, "roi": roi_name,
                "term": term,
                "coef": float(mdf.params[term]),
                "z":    float(mdf.tvalues[term]),
                "pval": float(mdf.pvalues[term]),
                "sig":  bool(mdf.pvalues[term] < ALPHA),
                "n_subj":    int(sub['ID'].nunique()),
                "converged": bool(mdf.converged),
            })

        # 2) Pairwise contrasts via t_test
        for o1, o2 in PAIRS:
            r = _build_contrast(params_idx, k_fe, o1, o2)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                ct = mdf.t_test(r)
            rows_pair.append({
                "metric": metric, "roi": roi_name,
                "pair":   f"O{o1}_vs_O{o2}",
                "effect": float(np.asarray(ct.effect).ravel()[0]),
                "t":      float(np.asarray(ct.tvalue).ravel()[0]),
                "pval":   float(ct.pvalue),
                "sig":    bool(float(ct.pvalue) < ALPHA),
                "n_subj":    int(sub['ID'].nunique()),
                "converged": bool(mdf.converged),
            })

        # 3) Omnibus Wald χ² test (Primary)
        order_terms = [t for t in params_idx if t.startswith('C(Order')]
        if len(order_terms) > 0:
            R_om = np.zeros((len(order_terms), k_fe))
            for i, t in enumerate(order_terms):
                R_om[i, params_idx.index(t)] = 1
            try:
                beta_fe = mdf.params.values[:k_fe]
                cov_fe  = mdf.cov_params().values[:k_fe, :k_fe]
                est = R_om @ beta_fe
                var = R_om @ cov_fe @ R_om.T
                chi2_stat = float(est @ np.linalg.solve(var, est))
                df_chi2   = int(R_om.shape[0])
                pval_om   = float(_chi2dist.sf(chi2_stat, df_chi2))

                rows_omni.append({
                    "metric": metric, "roi": roi_name,
                    "chi2":   chi2_stat,
                    "df":     df_chi2,
                    "pval":   pval_om,
                    "sig":    bool(pval_om < ALPHA),
                    "n_subj":    int(sub['ID'].nunique()),
                    "converged": bool(mdf.converged),
                })
            except Exception as e_om:
                error_logs.append({"model":"omnibus", "metric":metric,
                                   "roi":roi_name, "error":repr(e_om)})

    except Exception as e:
        error_logs.append({"metric": metric, "roi": roi_name, "error": repr(e)})
        continue

# ===== FDR correction =====
df_out  = pd.DataFrame(rows)
df_pair = pd.DataFrame(rows_pair)
df_omni = pd.DataFrame(rows_omni)

if not df_out.empty:
    df_out  = apply_FDR(df_out,  filter=['metric', 'term'])
if not df_pair.empty:
    df_pair = apply_FDR(df_pair, filter=['metric', 'pair'])
if not df_omni.empty:
    df_omni = apply_FDR(df_omni, filter=['metric'])

def _n_sig(d):
    return int(d['sig_fdr'].sum()) if (not d.empty and 'sig_fdr' in d) else 0

print(f"\n  Categorical LMM done.")
print(f"    contrasts (vs Order {REF_ORDER}): {len(df_out):4d} rows, {_n_sig(df_out):3d} FDR-sig")
print(f"    pairwise comparisons          : {len(df_pair):4d} rows, {_n_sig(df_pair):3d} FDR-sig")
print(f"    omnibus tests (Primary)       : {len(df_omni):4d} rows, {_n_sig(df_omni):3d} FDR-sig")

if not df_omni.empty and df_omni['sig_fdr'].any():
    print("\n  ** FDR-significant omnibus (baseline NOT consistent): **")
    for _, r in df_omni[df_omni['sig_fdr']].iterrows():
        print(f"    {r['metric']:<18} | {r['roi']:9s} | "
              f"χ²({r['df']})={r['chi2']:.2f}, p_fdr={r['pval_fdr']:.4f}")
else:
    print("\n  No FDR-significant omnibus → baseline consistency supported.")

# ===== Save =====
df_out.to_csv(out_path, index=False)
df_pair.to_csv(ct_path, index=False)
df_omni.to_csv(om_path, index=False)
pd.DataFrame(error_logs).to_csv(out_path.replace(".csv", "_error_logs.csv"), index=False)
print(f"     Saved: {out_path}")
print(f"     Saved: {ct_path}")
print(f"     Saved: {om_path}")


# ===== Plot: individual lines + group mean per Order =====
def plot_individual_categorical(indiv_data, df_omni, metric, roi_name,
                                save_path=None):
    """피험자별 line + Order별 mean ± SEM marker."""
    key = (metric, roi_name)
    if key not in indiv_data:
        return
    sub = indiv_data[key]

    fig, ax = plt.subplots(figsize=(4, 3))

    for sid in sorted(sub['ID'].unique()):
        sd = sub[sub['ID'] == sid].sort_values('Order')
        ax.plot(sd['Order'], sd[metric],
                color='gray', alpha=0.3,
                marker='o', markersize=3, linewidth=0.6)

    grp = sub.groupby('Order')[metric].agg(['mean', 'sem']).reset_index()
    ax.errorbar(grp['Order'], grp['mean'], yerr=grp['sem'],
                fmt='o-', color='palevioletred', linewidth=1.5,
                markersize=6, capsize=3, zorder=5,
                label='Mean ± SEM')

    om_row = df_omni[(df_omni['metric']==metric) & (df_omni['roi']==roi_name)]
    if len(om_row):
        chi2 = om_row['chi2'].values[0]
        dfv  = int(om_row['df'].values[0])
        p    = om_row['pval_fdr'].values[0]
        sig  = bool(om_row['sig_fdr'].values[0])
        title = (f"{metric} | {roi_name}  "
                 f"χ²({dfv})={chi2:.2f}, p_fdr={p:.3f}  {'*' if sig else ''}")
    else:
        title = f"{metric} | {roi_name}"
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xticks(ORDERS)
    ax.set_xlabel('Order')
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


if PLOT_INDIV: 
    print("\nPlotting individual + EMM per (metric, roi)...")
    for metric, roi_name in product(METRICS, ROIS.keys()):
        if (metric, roi_name) not in indiv_data:
            continue
        fig_path = f"{fig_dir}/{metric}_{roi_name}_categorical.png"
        plot_individual_categorical(indiv_data, df_omni, metric, roi_name,
                                    save_path=fig_path)
