# HRV & N2 duration — 결과 정리 (tVNS_Sleep / TB)

작성일: 2026-07-30 · 데이터 재현: `HRV_2_compute_stage_matched.py` → `HRV_3_analysis_stage_matched.py` · `check_N2_duration.py`

모든 숫자는 아래 파일에서 그대로 옮긴 것 (요약 계산은 명시).

- `Data/TB/TB_HRV_stage_matched_DB.parquet`
- `Data/TB/TB_HRV_N2matched_stats.csv`
- `check_N2_duration.py` stdout (스크립트가 CSV로 저장하지 않고 print만 함)

---

## 1. HRV (N2-matched)

### 1.1 설계 요약
- **왜 N2-matched만 보는가**: baseline은 대부분 W/N1 초입에 걸침, stim 1은 N2 위주. 원래 phase 전체를 비교하면 sleep-depth deepening이 HRV 값을 흔들어 tVNS-specific 효과와 뒤섞임. N2로 window를 잘라서 sleep 단계 자체를 잠근 뒤 phase만 비교.
- **필터**:
  - RR 개수 `n_RR_used ≥ 15`
  - 물리적 상한 `RMSSD ≤ 200 ms`, `SDNN ≤ 200 ms`
  - 필터 통과 rows = **351** (subjects=55)
- **테스트**:
  - Between (tVNS vs sham) 각 phase: Mann-Whitney U (two-sided)
  - Within (BL→Stim / Stim→Rec / BL→Rec) 각 Condition: paired Wilcoxon signed-rank

### 1.2 세션 · 피험자 수

| Condition | phase | 세션 (rows) | 피험자 (unique) |
|-----------|-------|------------:|----------------:|
| tVNS | baseline      |  70 | 41 |
| tVNS | stimulation 1 | 138 | 55 |
| tVNS | recovery 1    | 104 | 51 |
| sham | baseline      |   9 |  9 |
| sham | stimulation 1 |  15 | 15 |
| sham | recovery 1    |  15 | 15 |

주의: sham은 baseline에서 N2 세션이 **9개**만 남음(자연스러운 결측), 이후 phase에서 15개.

### 1.3 Between-condition (tVNS vs sham) — 모두 n.s.

Mann-Whitney U (median 표기, ms 단위 / MeanNN은 ms, pNN50은 %).

| Metric | Phase | sham (n, median) | tVNS (n, median) | p |
|--------|-------|-----------------:|-----------------:|--:|
| RMSSD  | BL    |  9 · 54.99 | 70 · 41.99 | 0.616 |
| RMSSD  | Stim  | 15 · 53.28 |138 · 50.01 | 0.733 |
| RMSSD  | Rec   | 15 · 52.34 |104 · 43.69 | 0.997 |
| SDNN   | BL    |  9 · 54.66 | 70 · 49.63 | 0.660 |
| SDNN   | Stim  | 15 · 68.36 |138 · 57.94 | 0.445 |
| SDNN   | Rec   | 15 · 59.85 |104 · 58.31 | 0.889 |
| MeanNN | BL    |  9 · 853.15| 70 · 882.44| 0.552 |
| MeanNN | Stim  | 15 · 827.85|138 · 897.34| 0.353 |
| MeanNN | Rec   | 15 · 857.26|104 · 864.55| 0.876 |
| pNN50  | BL    |  9 · 20.41 | 70 · 14.42 | 0.877 |
| pNN50  | Stim  | 15 · 27.21 |138 · 22.68 | 0.562 |
| pNN50  | Rec   | 15 · 34.06 |104 · 16.72 | 0.304 |

→ **직접 비교 검정(tVNS vs sham)에서는 어떤 phase, 어떤 지표도 유의하지 않음**.

### 1.4 Within-condition (Wilcoxon signed-rank, 페어 수 = n_pair)

부호는 (뒤 phase − 앞 phase) 평균 Δ.

**tVNS**

| Metric | Pair | n_pair | Δ (mean) | p | sig |
|--------|------|-------:|---------:|--:|:---:|
| RMSSD  | BL→Stim   |  69 |  +3.45  | 0.0316 | * |
| RMSSD  | Stim→Rec  | 102 |  +0.72  | 0.7524 |   |
| RMSSD  | BL→Rec    |  54 |  +7.26  | 0.0243 | * |
| SDNN   | BL→Stim   |  69 | +10.29  | 2.3e-05 | *** |
| SDNN   | Stim→Rec  | 102 |  −2.62  | 0.1614 |   |
| SDNN   | BL→Rec    |  54 |  +9.82  | 0.0018 | ** |
| MeanNN | BL→Stim   |  69 | +19.93  | 1.4e-04 | *** |
| MeanNN | Stim→Rec  | 102 |  −0.87  | 0.6534 |   |
| MeanNN | BL→Rec    |  54 | +12.71  | 0.1921 |   |
| pNN50  | BL→Stim   |  69 |  +0.99  | 0.0491 | * |
| pNN50  | Stim→Rec  | 102 |  −0.13  | 0.7272 |   |
| pNN50  | BL→Rec    |  54 |  +1.03  | 0.3193 |   |

**sham** (모두 n_pair=9 또는 15로 낮음)

| Metric | Pair | n_pair | Δ (mean) | p |
|--------|------|-------:|---------:|--:|
| RMSSD  | BL→Stim   |  9 |  +1.28  | 0.426 |
| RMSSD  | Stim→Rec  | 15 |  −2.54  | 0.599 |
| RMSSD  | BL→Rec    |  9 |  −0.60  | 0.570 |
| SDNN   | BL→Stim   |  9 | +15.54  | 0.098 |
| SDNN   | Stim→Rec  | 15 |  −5.58  | 0.121 |
| SDNN   | BL→Rec    |  9 |  +7.82  | 0.250 |
| MeanNN | BL→Stim   |  9 | +35.24  | 0.098 |
| MeanNN | Stim→Rec  | 15 |  +5.79  | 0.454 |
| MeanNN | BL→Rec    |  9 | +27.62  | 0.359 |
| pNN50  | BL→Stim   |  9 |  +4.27  | 0.164 |
| pNN50  | Stim→Rec  | 15 |  +1.80  | 0.720 |
| pNN50  | BL→Rec    |  9 |  +2.15  | 0.652 |

→ **sham 내부에서는 어떤 pair도 유의하지 않음** (n=9~15로 통계력 매우 제한적).

### 1.5 해석

- **tVNS 내부(BL→Stim) 4개 지표 모두 부교감 활성 방향으로 유의 이동**
  - RMSSD ↑ (+3.5 ms, p=.032) · pNN50 ↑ (+1.0 %p, p=.049) → 심박변이 단기변동 ↑ (vagal)
  - MeanNN ↑ (+19.9 ms, p=.0001) → RR 늘어짐 = HR ↓ (vagal)
  - SDNN ↑ (+10.3 ms, p<.001) → 총 변이 ↑
- **효과 지속성**: Stim→Rec는 4개 모두 n.s. (변화 유지), BL→Rec에서도 RMSSD·SDNN은 여전히 유의.
- **주의 (over-claim 방지)**
  1. **tVNS vs sham 직접 비교는 모두 n.s.** — sham의 within 방향/크기(예: sham RMSSD +1.3 vs tVNS +3.5)도 같은 부호. sham의 n이 9~15로 통계력이 부족해서 "sham에서는 안 나온다"는 결론을 강하게 낼 수 없음.
  2. 따라서 결과는 "**tVNS는 within-subject 부교감 반응이 재현성 있게 잡힌다**"까지가 안전. "sham 대비 tVNS 고유 효과다"는 이 검정으로 뒷받침되지 않음.
  3. Recovery에서 sham 쪽 pNN50 median이 34 vs tVNS 17로 방향이 반대 — 이건 n_sham=15에서 나오는 값이라 신뢰 낮지만 flag는 해둘 만함.

---

## 2. N2 duration (per-Order × stage)

### 2.1 설계
- 원본 질문(reviewer / 지도교수 우려): "sham(O4) stim-1 N2 duration이 tVNS 대비 길어서 SO/spindle count 차이가 duration 차이의 부산물 아닌가?"
- 데이터: `Data/TB/TB_SOSpindle_180_DB.parquet`의 `duration_sec` (N2-cropped Raw 길이) — 채널간 동일하므로 (ID, Order, stage) 단위로 dedup 후 mean.

### 2.2 Per-Order × stage descriptives (mean ± SEM, n)

| Order | Cond | baseline | stim 1 | recov 1 |
|:-----:|:----:|---------:|-------:|--------:|
| 1 | tVNS | 127 ± 21 (n=26) | **531 ± 39** (n=43) | 264 ± 23 (n=36) |
| 2 | tVNS | 174 ± 26 (n=26) | **506 ± 40** (n=38) | 272 ± 34 (n=28) |
| 3 | tVNS | 209 ± 30 (n=18) | **463 ± 44** (n=38) | 284 ± 35 (n=32) |
| 4 | sham | 154 ± 21 (n=29) | **566 ± 43** (n=43) | 301 ± 31 (n=35) |

주요 관찰:
- Baseline tVNS O1(127)→O3(209)로 상승(≈+82 s) — first-night effect와 부분적으로 일치하는 방향, 그러나 O4(sham) baseline은 154로 O3보다 짧음 → 단순 chronic-adaptation 아닌 것으로 시사.
- **Stim-1 N2 duration**: sham O4 = 566 s, tVNS O1-3 평균 ≈ 500 s (531/506/463)로 약 60~100 s 차이 (**단, 아래 paired 검정 모두 n.s.**).

### 2.3 Within-subject paired (stim 1 duration, Wilcoxon signed-rank + paired t)

| Comparison | O_a μ | O_b μ | Δ (b−a) | t_p | w_p | n |
|------------|------:|------:|--------:|----:|----:|--:|
| O1 vs O2 (early tVNS)             | 531 | 516 |  −15 | 0.796 | 0.915 | 29 |
| O2 vs O3 (mid tVNS)               | 505 | 448 |  −57 | 0.465 | 0.427 | 25 |
| O1 vs O3 (chronic tVNS adaptation)| 515 | 466 |  −49 | 0.436 | 0.524 | 30 |
| O3 vs O4 (last tVNS → sham)       | 485 | 583 |  **+98** | 0.171 | 0.168 | 30 |
| O1 vs O4 (first → last)           | 548 | 598 |  +49 | 0.427 | 0.451 | 36 |

→ **어떤 쌍도 유의하지 않음**. O3 vs O4에서 +98 s로 방향은 크지만 p≈.17.

### 2.4 Δduration (stim − baseline) per Order

Session 단위 within-visit diff의 mean±SEM.

| Order | Cond | Δ (sec) | SEM | n |
|:-----:|:----:|--------:|----:|--:|
| 1 | tVNS | +378.8 | 52.4 | 26 |
| 2 | tVNS | +360.8 | 54.0 | 26 |
| 3 | tVNS | +231.0 | 69.1 | 18 |
| 4 | sham | **+450.0** | 50.8 | 29 |

sham(O4)의 stim-boost가 tVNS(O1-3) 어느 세션보다도 큼(≈ +70 ~ +220 s 차). 반대 시나리오(tVNS가 sleep-continuity를 깨서 stim 짧아진다)와 방향이 일치. 다만 검정하지 않은 raw diff.

### 2.5 LMM `duration_sec ~ Order + (1|ID)` (stage별)

Singular matrix로 실패한 fit이 다수:

- **stimulation 1** — All Orders (Singular), tVNS-only (Singular)
- **recovery 1** — All Orders (Singular), tVNS-only converged: Order coef = **+12.4 s/Order, p = 0.52** (n=96, n_subj=51)
- **baseline** — All Orders (Singular), tVNS-only (Singular)

→ 통계적으로 Order slope 유의성 도출 실패. recovery만 fit 성공했고 n.s.

### 2.6 Sanity — duration ↔ SO/spindle count (stim 1)

Spearman ρ:
- ρ(duration, n_SO_180)      = **+0.924**
- ρ(duration, n_spindle_180) = **+0.953**

→ **count는 duration에 거의 선형 종속** — 원 count 지표는 duration의 대리변수에 가까움. **density(단위: /min) 또는 비율(coupled_ratio) 지표를 사용해야 함**.

### 2.7 해석

1. **"sham(O4)의 N2 duration이 길어서 SO/spindle count가 부풀려졌다"는 우려는 부분적으로 사실이지만, 아래 이유로 결론에 직접 위협은 아님**.
   - Descriptives에서 sham stim-1 N2 duration이 tVNS 세 세션보다 약 60~100 s 김 → yes, 차이 있음.
   - 그러나 O3 vs O4 paired 검정 p≈.17 (n.s.), 나머지 pair도 모두 n.s.
   - Count vs density: 논문의 primary metric은 **coupled_ratio / MRL / density(per min)** — 이것들은 duration으로 이미 정규화되어 있어 이 confound에 영향받지 않음.
   - raw `n_SO`, `n_spindle`을 report하는 supplementary 부분이 있다면 **density 표기로 대체하거나 "duration-normalized" 라벨** 필수.

2. **first-night effect 시나리오(monotonic O1<O2<O3<O4 상승)와 부분적으로만 일치**.
   - Baseline은 O1→O3 상승(127→174→209)했지만 O4에서 다시 154로 떨어짐 (단 sham vs tVNS 다른 세션이라 직접 비교 아님).
   - stim-1은 O1(531)→O3(463) 감소 후 O4(566)에서 상승. Monotonic 아님. → habitutation 단독으로 설명 안 됨.

3. **결론 (문장으로 쓰기 좋은 형태)**
   > "Sham 세션의 N2 duration은 tVNS 세션보다 평균 약 60–100 s 길었으나, 어떤 within-subject paired 비교도 유의하지 않았다(O3 vs O4 stim 1: Δ = +98 s, p = 0.17). 또한 primary SO-spindle 지표(coupled ratio, MRL, density)는 duration으로 이미 정규화되어 있어 이 차이로부터 독립적이다. 다만 count 기반 supplementary 지표는 duration과 매우 강하게 상관되므로(ρ ≥ 0.92) density 형태로 보고한다."

---

## 3. 재현 커맨드

```
# HRV
python HRV_1_ECG_QC.py                  # QC 검증 (선택)
python HRV_2_compute_stage_matched.py   # DB 생성 → TB_HRV_stage_matched_DB.parquet
python HRV_3_analysis_stage_matched.py  # 통계+figure → TB_HRV_N2matched_stats.csv, figures/TB_HRV_N2matched_*.png

# N2 duration (별도 DB 만들지 않음; SOSpindle DB에서 duration 뽑음)
python check_N2_duration.py             # stdout 출력 + figures/TB_N2_duration_trajectory.png
```

---

## 4. 참고 · 미확인 사항

- HRV 결과는 **within-tVNS 유의**하지만 **sham 대조군 vs tVNS 직접 검정은 모두 n.s.**임. 논문/발표에서는 "tVNS 세션 내 재현 가능한 부교감 반응"까지로 서술해야 안전.
- N2 duration LMM은 다수 Singular matrix로 실패 → 이 문제는 subject-level 반복(4회 방문)이 많고 baseline 세션 결측이 있어 covariance 추정이 무너지는 게 원인. 원한다면 `re_formula='~1'` 명시 + `method='powell'` 재시도, 또는 Order-fixed OLS (`smf.ols("duration_sec ~ C(Order)", …)` clustered SE)로 대체 가능. 현재는 미실행.
- `TB_HRV_N2matched_stats.csv`의 `sig` 컬럼은 raw p 기준. FDR 미적용. 12개 within-tVNS test × 4개 sham test = 최대 16 family로 BH 보정 시 유의성이 약해질 여지 있음.
