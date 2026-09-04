'''
*Note
    TB 데이터의 경우, SurveyWave == 3 은 sham session
    VIP 데이터의 경우, 모든 session이 tVNS sessioin 
[1] Radar chart
[2] PSQI, ISI, ESS violin charts (annote * from paired t-test results)
[3] PSQI, ISI, ESS EMM viloin charts (annote * from LLM post-hoc results)
'''
#%%
import sys, io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except AttributeError: pass

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.multitest import multipletests
from itertools import combinations as _comb
import statsmodels.formula.api as smf
import warnings
from utils.quest_preprocess import load_and_add_Order_column
from utils.combine_TB_VIP import get_TB_VIP_combined

# ===== CONFING =====
exp_type = 'TB' # 'TB', 'TB+VIP'
SCORES = ['PSQI', 'ISI']
SCORE_RANGE = {'PSQI': (0, 21), 'ISI': (0, 28), 'ESS': (0, 24)}
COLORS = {0: '#F67280', 1: '#C06C84', 2: '#6C5B7B', 3: '#355C7D'} # Q0, Q1, Q2, Q3
WAVE_LABELS = {0: 'Q0', 1: 'Q1', 2: 'Q2', 3: 'Q3\n(Sham)'}
WAVES_TVNS = [0, 1, 2]

# Sham (Q3) inclusion toggle
#   False: violin/LMM 모두 Q0~Q2 (tVNS dose-response only) — recommended
#   True : violin은 Q0~Q3 다 보여줌 (sham 포함, paired t-test에 sham pair 포함)
INCLUDE_SHAM = True
WAVE_KEYS    = [0, 1, 2, 3] if INCLUDE_SHAM else [0, 1, 2]
# Pairs to exclude from figure sig brackets (해석 모호 → 표시 안함)
EXCLUDE_PAIRS = {(0, 3), (1, 3)}
# Paired t-test pairs (span 기준 오름차순 정렬 → 좁은 브라켓이 아래)
_all_ttest_pairs = [p for p in _comb(WAVE_KEYS, 2) if p not in EXCLUDE_PAIRS]
PAIRS_TTEST = sorted(_all_ttest_pairs, key=lambda p: p[1]-p[0])

plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],

    # Font
    'font.size': 5,
    'axes.labelsize': 5,
    'axes.titlesize': 5.5,

    # Axes
    'axes.linewidth': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight' : 'bold',

    # Ticks
    'xtick.labelsize': 4.5,
    'ytick.labelsize': 4.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 2,
    'ytick.major.size': 2,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.minor.size': 1,
    'ytick.minor.size': 1,

    # Lines
    'lines.linewidth': 0.8,

    # Legend
    'legend.fontsize': 4.5,
    'legend.frameon': False,
    'legend.handlelength': 1.0,
    'legend.handleheight': 0.5,
    'legend.handletextpad': 0.3,
    'legend.borderpad': 0.3,
    'legend.labelspacing': 0.2,

    # Colorbar
    'figure.subplot.wspace': 0.3,

    # Suptitle
    'figure.titlesize': 6,
    'figure.titleweight': 'bold',
})

# ===== Load data =====
if exp_type == 'TB+VIP':
    tb_path = "Data/TB/TB_Power_Sleep_DB.parquet"
    vip_path = "Data/VIP/VIP_Power_Sleep_DB.parquet"
    _, df_a = get_TB_VIP_combined(tb_path, vip_path, target_assess=['PSQI', 'ISI'])
    df_a['SurveyWave'] = df_a['Order']-1 # add SurveyWave column
    data_all = df_a[['Exp_type', 'ID', 'SurveyWave', 'PSQI', 'ISI', 'ESS']].copy()
else:
    _, df_a = load_and_add_Order_column(exp_type=exp_type)
    data_all = df_a.loc[df_a['Exp_type']==exp_type, ['ID', 'SurveyWave', 'PSQI', 'ISI', 'ESS']].copy()

data_all = data_all.dropna(subset=['SurveyWave'])
data_all['SurveyWave'] = data_all['SurveyWave'].astype(int)

# tVNS: Q0~Q2만
data_tvns = data_all[data_all['SurveyWave'].isin([0, 1, 2])].copy()

def normalize(val, s):
    lo, hi = SCORE_RANGE[s]
    return (val - lo) / (hi - lo)

def sig_label(p):
    if p < 0.001: return '***'
    elif p < 0.01: return '**'
    elif p < 0.05: return '*'
    else: return 'n.s.'

# ===== Plot Radar Char for visual inspection (Q0~Q2 only) =====
N      = len(SCORES)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

fig_radar, ax_radar = plt.subplots(figsize=(5/2.54, 5/2.54), subplot_kw=dict(polar=True))

for wave in WAVES_TVNS:
    color = COLORS[wave]
    sub   = data_tvns[data_tvns['SurveyWave'] == wave][['ID'] + SCORES].dropna()

    # individual scores
    for _, row in sub.iterrows():
        vals = [normalize(row[s], s) for s in SCORES]
        vals += vals[:1]
        ax_radar.plot(angles, vals, color=color, alpha=0.12, linewidth=0.8)

    means = [normalize(sub[s].mean(), s) for s in SCORES]
    means += means[:1]
    ax_radar.plot(angles, means,
                  color=color, linewidth=1,
                  marker='^', markersize=4,
                  markerfacecolor=color,
                  markeredgecolor='white', markeredgewidth=0.3,
                  label=f'{WAVE_LABELS[wave]} (n={len(sub)})',
                  zorder=5)
    ax_radar.fill(angles, means, color=color, alpha=0.08)

ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(
    [f'{s}\n(0~{SCORE_RANGE[s][1]})' for s in SCORES]
)
ax_radar.set_ylim(0, 1)
ax_radar.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax_radar.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=4, color='grey')
ax_radar.set_rlabel_position(30)
ax_radar.legend(loc='upper right', bbox_to_anchor=(1.22, 1.1))
ax_radar.set_title('Sleep Questionnaire Profile (tVNS sessions)', x = 0.6)
plt.savefig(f'figures/{exp_type}_quest_radar_tvns.png')
plt.show()

# ========================================
# MANOVA + LMM + LMM post-hoc anaylsis 
#   Q0, Q1, Q2(tVNS)와 Q3(sham) 모두 포함
# ========================================

# MANOVA — restrict waves per INCLUDE_SHAM
if exp_type == 'TB+VIP':
    data_manova = data_all[~((data_all['Exp_type'] == 'VIP') & (data_all['SurveyWave'] == 3))] # VIP 데이터의 Q3는 성질이 다르기에 제거
    data_manova = data_manova[data_manova['SurveyWave'].isin(WAVE_KEYS)]
else:
    data_manova = data_all[data_all['SurveyWave'].isin(WAVE_KEYS)].dropna(subset=SCORES)
print(f"\nMANOVA (tVNS Q0~Q2) N: {data_manova['ID'].nunique()}명, {len(data_manova)}행\n")

_manova_formula = ' + '.join(SCORES) + ' ~ SurveyWave'
maov   = MANOVA.from_formula(_manova_formula, data=data_manova)
result = maov.mv_test()
print(result)

# Follow-up LMM
print("\n===== Follow-up Univariate LMM (FDR corrected, Q0~Q3) =====\n")
lmm_results = {}
pvals = []

for s in SCORES:
    sub = data_manova[['ID', 'SurveyWave', s]].dropna()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        md  = smf.mixedlm(f"Q('{s}') ~ SurveyWave",
                          sub, groups=sub['ID'])
        mdf = md.fit(method=['lbfgs'], disp=False)

    slope    = mdf.params['SurveyWave']
    pval     = mdf.pvalues['SurveyWave']
    ci       = mdf.conf_int().loc['SurveyWave']
    t_val    = mdf.tvalues['SurveyWave']
    df_resid = mdf.df_resid
    F_val    = t_val ** 2
    eta_sq   = F_val / (F_val + df_resid)

    lmm_results[s] = {'slope': slope, 'ci_low': ci[0], 'ci_high': ci[1],
                      'pval': pval, 'eta_sq': eta_sq}
    pvals.append(pval)

reject, pvals_fdr, _, _ = multipletests(pvals, method='fdr_bh')
print(f"{'Score':<8} {'Slope':>8} {'95% CI':>20} {'p':>8} {'p_fdr':>8} {'η²':>8} {'Sig':>5}")
print("-" * 70)
for s, p_fdr, rej in zip(SCORES, pvals_fdr, reject):
    r   = lmm_results[s]
    sig = sig_label(p_fdr)
    print(f"{s:<8} {r['slope']:>8.3f} [{r['ci_low']:>6.3f}, {r['ci_high']:>6.3f}] "
          f"{r['pval']:>8.4f} {p_fdr:>8.4f} {r['eta_sq']:>8.4f} {sig:>5}")
    lmm_results[s]['pval_fdr'] = p_fdr

# [Post-hoc] Estimated Marginal Means (EMM) from LMM
print("\n===== Estimated Marginal Means (LMM) =====\n")
_waves    = sorted(data_manova['SurveyWave'].dropna().unique().astype(int))
_all_pairs = list(_comb(_waves, 2))

def _build_contrast(params_idx, k_fe, w1, w2):
    r = np.zeros((1, k_fe))
    t1 = f'C(SurveyWave, Treatment(reference=0))[T.{w1}]'
    t2 = f'C(SurveyWave, Treatment(reference=0))[T.{w2}]'
    if t2 in params_idx:
        r[0, params_idx.index(t2)] = 1
    if w1 != 0 and t1 in params_idx:
        r[0, params_idx.index(t1)] = -1
    return r
m3_results = {}

for s in SCORES:
    sub = data_manova[['ID', 'SurveyWave', s]].dropna().copy()
    sub['SurveyWave'] = sub['SurveyWave'].astype(int)

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        md  = smf.mixedlm(f"Q('{s}') ~ C(SurveyWave, Treatment(reference=0))",
                          sub, groups=sub['ID'])
        mdf = md.fit(method=['lbfgs'], disp=False)

    params_idx = list(mdf.params.index)
    k_fe  = mdf.k_fe
    beta  = mdf.params.values[:k_fe]
    cov_fe = mdf.cov_params().values[:k_fe, :k_fe]

    # Estimated Marginal Means per wave
    emm_rows = []
    for w in _waves:
        x = np.zeros(k_fe)
        x[0] = 1  # intercept
        tw = f'C(SurveyWave, Treatment(reference=0))[T.{w}]'
        if w != 0 and tw in params_idx:
            x[params_idx.index(tw)] = 1
        emm = float(x @ beta)
        se  = float(np.sqrt(x @ cov_fe @ x))
        emm_rows.append({'wave': w, 'emm': emm, 'se': se,
                         'ci_low': emm - 1.96*se, 'ci_high': emm + 1.96*se})

    # Pairwise contrasts (FDR corrected)
    pair_rows = []
    for w1, w2 in _all_pairs:
        r = _build_contrast(params_idx, k_fe, w1, w2)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore')
            ct = mdf.t_test(r)
        pair_rows.append({
            'pair'  : (w1, w2),
            'effect': float(np.atleast_1d(ct.effect)[0]),
            'pval'  : float(ct.pvalue),
        })
    pvals_arr = [r['pval'] for r in pair_rows]
    _, pvals_fdr, _, _ = multipletests(pvals_arr, method='fdr_bh')
    for r, p_fdr in zip(pair_rows, pvals_fdr):
        r['pval_fdr'] = p_fdr
        r['sig'] = sig_label(p_fdr)

    m3_results[s] = {'emm': emm_rows, 'pairs': pair_rows}

# Print EMMs
print("Estimated Marginal Means (95% CI):")
header = f"{'Wave':<8}"
for s in SCORES:
    header += f"  {s:>6}  {'95% CI':>16}"
print(header)
print('-' * len(header))
for wi, w in enumerate(_waves):
    line = f"Q{w}      "
    for s in SCORES:
        r = m3_results[s]['emm'][wi]
        line += f"  {r['emm']:>6.3f}  [{r['ci_low']:>5.3f}, {r['ci_high']:>5.3f}]"
    print(line)

# Print pairwise comparisons
print("\nPairwise Comparisons (FDR corrected):")
header = f"{'Pair':<10}"
for s in SCORES:
    header += f"  {s:>8}  {'p(fdr)':>8}  {'sig':>4}"
print(header)
print('-' * len(header))
for i, (w1, w2) in enumerate(_all_pairs):
    line = f"Q{w1}→Q{w2}    "
    for s in SCORES:
        r = m3_results[s]['pairs'][i]
        line += f"  {r['effect']:>+8.3f}  {r['pval_fdr']:>8.4f}  {r['sig']:>4}"
    print(line)

# ===== Violin Plots w/ paired t-test =====
# 1 row × 3 cols (PSQI / ISI / ESS)

def make_pivot(score, exp_type:str):
    if exp_type == 'TB+VIP':
        pv = data_all.pivot_table(values=score, index=['Exp_type', 'ID'], columns="SurveyWave")
        pv.loc[pv.index.get_level_values('Exp_type') == 'VIP', 3] = np.nan # VIP 데이터의 Q3는 성질이 다르기에 제거
    else:
        pv = data_all.pivot_table(values=score, index='ID', columns='SurveyWave')
    pv.columns = [int(c) for c in pv.columns]
    return pv

N_SCORES = len(SCORES)
fig, axes = plt.subplots(1, N_SCORES,
                         figsize=((9.9 * N_SCORES / 3) / 2.54, 4/2.54),
                         squeeze=False)
axes = axes.flatten()
for ax_idx, score in enumerate(SCORES):
    ax  = axes[ax_idx]
    pv  = make_pivot(score, exp_type=exp_type)

    # violin + box + jitter
    wave_data = []
    wave_keys = WAVE_KEYS
    for w in wave_keys:
        if w in pv.columns:
            wave_data.append(pv[w].dropna().values)
        else:
            wave_data.append(np.array([]))

    positions = list(range(len(wave_keys)))
    colors_list = [COLORS[w] for w in wave_keys]

    # violin
    parts = ax.violinplot(
        [d for d in wave_data if len(d) > 0],
        positions=[p for p, d in zip(positions, wave_data) if len(d) > 0],
        showmedians=False, showextrema=False
    )
    for pc, color in zip(parts['bodies'], colors_list):
        pc.set_facecolor(color)
        pc.set_alpha(0.3)

    # box
    bp = ax.boxplot(
        [d for d in wave_data if len(d) > 0],
        positions=[p for p, d in zip(positions, wave_data) if len(d) > 0],
        widths=0.2, patch_artist=True,
        medianprops=dict(color='white', linewidth=1.2),
        whiskerprops=dict(linewidth=0.8),
        capprops=dict(linewidth=0.8),
        flierprops=dict(marker=''),
        zorder = 3
    )
    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # jitter
    np.random.seed(42)
    for pos, d, color in zip(positions, wave_data, colors_list):
        if len(d) > 0:
            jitter = np.random.uniform(-0.1, 0.1, len(d))
            ax.scatter(pos + jitter, d, color=color,
                       alpha=0.5, s=2, zorder=-3, edgecolor=None)

    # ── Paired t-test: Q0 vs Q1, Q2, Q3 ──
    y_max   = max(np.nanmax(d) for d in wave_data if len(d) > 0)
    y_step  = (y_max * 0.04)      
    y_start = y_max * 1.05

    for pair_idx, (w1, w2) in enumerate(PAIRS_TTEST):
        common = pv[[w1, w2]].dropna()
        if len(common) < 3:
            continue
        t, p = stats.ttest_rel(common[w1], common[w2])
        label = sig_label(p)

        y_sig = y_start + pair_idx * y_step * 1.5   
        x1, x2 = wave_keys.index(w1), wave_keys.index(w2)

        ax.plot([x1, x1, x2, x2],
                [y_sig, y_sig + y_step*0.15,
                 y_sig + y_step*0.15, y_sig],
                color='black', linewidth=0.5)
        if label == 'n.s.':
            ax.text((x1 + x2) / 2, y_sig + y_step*0.2,
                    label, ha='center', va='bottom', fontsize=4,
                    color='black')
        else:
            ax.text((x1 + x2) / 2, y_sig - y_step*0.4,
                    label, ha='center', va='bottom', fontsize=4,
                    color='black')

    ax.set_xticks(positions)
    ax.set_xticklabels([WAVE_LABELS[w] for w in wave_keys], fontsize=3.9)
    ax.set_ylabel(f'{score} Score')

    # Q3 sham 구분선 (sham 포함될 때만)
    if INCLUDE_SHAM:
        ax.axvline(2.5, color='grey', linestyle='--',
                   linewidth=0.6, alpha=0.6)
    
fig.suptitle('Sleep Questionnaire Score Changes (Paired t-test)')
plt.savefig(f'figures/{exp_type}_quest_paired_ttest.png')
plt.show()

# ===== Violin Plots w/ EMM + LMM Post-hoc =====
# - Violin / jitter: raw data distribution (참고용)
# - Marker + error bar: LMM EMM ± 95% CI (단순 평균이 아닌 LMM 추정값)
# - Brackets: m3_results pairwise FDR-corrected p-values

PAIRS_LMM = sorted([p for p in _all_pairs if p not in EXCLUDE_PAIRS],
                   key=lambda p: p[1]-p[0])

fig, axes = plt.subplots(1, N_SCORES,
                         figsize=((9.9 * N_SCORES / 3) / 2.54, 4/2.54),
                         squeeze=False)
axes = axes.flatten()
for ax_idx, score in enumerate(SCORES):
    ax = axes[ax_idx]
    pv = make_pivot(score, exp_type=exp_type)

    wave_keys = WAVE_KEYS
    positions = list(range(len(wave_keys)))
    colors_list = [COLORS[w] for w in wave_keys]

    # raw data per wave (for violin / jitter background)
    wave_data = []
    for w in wave_keys:
        if w in pv.columns:
            wave_data.append(pv[w].dropna().values)
        else:
            wave_data.append(np.array([]))

    # violin (raw distribution, 옅게)
    parts = ax.violinplot(
        [d for d in wave_data if len(d) > 0],
        positions=[p for p, d in zip(positions, wave_data) if len(d) > 0],
        showmedians=False, showextrema=False
    )
    for pc, color in zip(parts['bodies'], colors_list):
        pc.set_facecolor(color)
        pc.set_alpha(0.2)

    # jitter (raw points)
    np.random.seed(42)
    for pos, d, color in zip(positions, wave_data, colors_list):
        if len(d) > 0:
            jitter = np.random.uniform(-0.1, 0.1, len(d))
            ax.scatter(pos + jitter, d, color=color,
                       alpha=0.4, s=2, zorder=-3, edgecolor=None)

    # ── EMM ± 95% CI (LMM) ──
    emm_dict = {r['wave']: r for r in m3_results[score]['emm']}
    for pos, w, color in zip(positions, wave_keys, colors_list):
        if w not in emm_dict:
            continue
        r = emm_dict[w]
        err_low  = r['emm'] - r['ci_low']
        err_high = r['ci_high'] - r['emm']
        ax.errorbar(
            pos, r['emm'],
            yerr=[[err_low], [err_high]],
            fmt='o', color='black',
            markersize=3.5, markerfacecolor=color,
            markeredgecolor='black', markeredgewidth=0.6,
            elinewidth=0.8, capsize=2, capthick=0.6,
            zorder=5
        )

    # ── Significance brackets from LMM post-hoc (FDR) ──
    pair_dict = {tuple(r['pair']): r for r in m3_results[score]['pairs']}

    y_max  = max(np.nanmax(d) for d in wave_data if len(d) > 0)
    y_step = y_max * 0.04
    y_start = y_max * 1.05

    for pair_idx, (w1, w2) in enumerate(PAIRS_LMM):
        if (w1, w2) not in pair_dict:
            continue
        r = pair_dict[(w1, w2)]
        label = sig_label(r['pval_fdr'])

        y_sig = y_start + pair_idx * y_step * 1.5
        x1, x2 = wave_keys.index(w1), wave_keys.index(w2)

        ax.plot([x1, x1, x2, x2],
                [y_sig, y_sig + y_step*0.15,
                 y_sig + y_step*0.15, y_sig],
                color='black', linewidth=0.5)
        if label == 'n.s.':
            ax.text((x1 + x2) / 2, y_sig + y_step*0.2,
                    label, ha='center', va='bottom', fontsize=4,
                    color='black')
        else:
            ax.text((x1 + x2) / 2, y_sig - y_step*0.4,
                    label, ha='center', va='bottom', fontsize=4,
                    color='black')

    ax.set_xticks(positions)
    ax.set_xticklabels([WAVE_LABELS[w] for w in wave_keys], fontsize=3.9)
    ax.set_ylabel(f'{score} Score')
    if INCLUDE_SHAM:
        ax.axvline(2.5, color='grey', linestyle='--', linewidth=0.6, alpha=0.6)

fig.suptitle('Sleep Questionnaire Score Changes (LMM EMM + Post-hoc FDR)')
plt.savefig(f'figures/{exp_type}_quest_LMM_emm_posthoc.png')
plt.show()
