#%%
import pickle
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from .quest_preprocess import load_questionnare_data, add_datetime_col

_TARGET_WEEKS = [1, 3, 5, 7]
_TB_ORDER_TO_WEEK = {1: 1, 2: 3, 3: 5, 4: 7}

def _match_assess_record(df, assess, filter_cols):
    """Assessment sheet에서 특정 설문 지표 값이 NaN인 DB 레코딩 값들 제외"""
    cols = [filter_cols] if isinstance(filter_cols, str) else list(filter_cols)
    mask = pd.Series(True, index=assess.index)
    for col in cols:
        mask &= assess[col].notna() & (assess[col] != "NR")
    valid = assess.loc[mask, ["ID", "Date"]].copy()

    df = df.copy()
    df["Timestamp"] = df["f_path"].str.extract(r"_(\d{4}-\d{2}-\d{2}-\d{4})")
    df = add_datetime_col(df, col_name="Timestamp", out_col_name="Date")
    df["Date"] = df["Date"].dt.normalize()
    return df.merge(valid, on=["ID", "Date"], how="inner")


def _compute_week_from_baseline(df):
    """_match_assess_record 이후, ID 별로 가장 oldest date를 baseline date로 지정 후 7일 간격으로 Week 매칭"""
    baseline = (
        df.sort_values("Order")
        .groupby("ID")["Date"]
        .first()
        .rename("baseline_date")
    )
    df = df.join(baseline, on="ID")
    days_diff = (df["Date"] - df["baseline_date"]).dt.days
    df["Week"] = (days_diff // 7 + 1).clip(lower=1).astype(int)
    return df.drop(columns=["baseline_date"])


def _assign_target_weeks(df):
    """
    Week와 Order 재매칭
        1. Date 1개뿐인 ID 제외
        2. ID별로 실제 Week 값들과 [1, 3, 5, 7] 사이의 거리 cost matrix 구성
        3. linear_sum_assignment(Hungarian)로 최적 매칭
        4. target week 순서대로 새 Order 1, 2, 3, 4 부여
    """
    sessions = df.drop_duplicates(["ID", "Date"])[["ID", "Date", "Week"]].copy()

    valid_ids = sessions.groupby("ID")["Date"].nunique()
    valid_ids = valid_ids[valid_ids > 1].index
    sessions = sessions[sessions["ID"].isin(valid_ids)]

    records = []
    for id_, grp in sessions.groupby("ID"):
        grp = grp.sort_values("Week").reset_index(drop=True)
        weeks = grp["Week"].values
        cost = np.abs(weeks[:, None] - np.array(_TARGET_WEEKS)[None, :]).astype(float)
        row_ind, col_ind = linear_sum_assignment(cost)
        for new_order, (c, r) in enumerate(sorted(zip(col_ind, row_ind)), start=1):
            records.append({
                "ID": id_,
                "Date": grp.loc[r, "Date"],
                "Week": _TARGET_WEEKS[c],
                "new_Order": new_order,
            })

    assignment = pd.DataFrame(records)
    df = df[df["ID"].isin(valid_ids)].copy()
    df = df.merge(assignment, on=["ID", "Date"], how="inner")
    df["Order"] = df["new_Order"]
    df["Week"] = df["Week_y"]
    return df.drop(columns=["Week_x", "Week_y", "new_Order"])


def _process_tb(f_path: str):
    """TB의 DB에 Timestamp, Date, Week, Exp_type 칼럼 생성"""
    tb = pd.read_parquet(f_path)
    tb["Timestamp"] = tb["f_path"].str.extract(r"_(\d{4}-\d{2}-\d{2}-\d{4})")
    tb["Date"] = pd.to_datetime(tb["Timestamp"].str[:10], format="%Y-%m-%d")
    tb["Week"] = tb["Order"].map(_TB_ORDER_TO_WEEK)
    tb["Exp_type"] = "TB"
    return tb


def get_TB_VIP_combined(tb_path:str, vip_path:str, target_assess: list|str = ["PSQI", "ISI"]):
    """
    Returns
    -------
    combined_DB : DataFrame  — EEG power rows for both TB and VIP
    combined_assess : DataFrame  — questionnaire rows matched to combined sessions
    """
    _, a_df = load_questionnare_data()

    assess_vip = a_df[a_df["Exp_type"] == "VIP"]
    df_vip = pd.read_parquet(vip_path)
    df_vip = _match_assess_record(df_vip, assess_vip, target_assess)
    df_vip = _compute_week_from_baseline(df_vip)
    df_vip = _assign_target_weeks(df_vip)
    df_vip["Exp_type"] = "VIP"

    df_tb = _process_tb(tb_path)

    combined_DB = pd.concat([df_vip, df_tb], ignore_index=True)

    matched_dates = combined_DB.drop_duplicates(["ID", "Date"])[["ID", "Date", "Order", "Week"]]
    combined_assess = a_df.merge(matched_dates, on=["ID", "Date"], how="inner")

    return combined_DB, combined_assess


def get_week_mapping(tb_path: str, vip_path: str, target_assess: list | str = ["PSQI", "ISI"]) -> pd.DataFrame:
    """
    pkl 등 Order 키 기반 데이터에 Week/new_Order를 붙이기 위한 경량 매핑 테이블 반환
    get_TB_VIP_combined와 동일한 로직이지만 최소 컬럼만 로드함

    Returns
    -------
    DataFrame with columns: ID, orig_Order, Week, new_Order, Exp_type
    """
    _, a_df = load_questionnare_data()

    # ---- VIP ----
    assess_vip = a_df[a_df["Exp_type"] == "VIP"]
    df_vip = pd.read_parquet(vip_path, columns=["ID", "Order", "f_path"]).drop_duplicates(["ID", "Order"])
    df_vip = _match_assess_record(df_vip, assess_vip, target_assess)
    df_vip = _compute_week_from_baseline(df_vip)

    sessions = df_vip.drop_duplicates(["ID", "Date"])[["ID", "Date", "Week", "Order"]].copy()
    valid_ids = sessions.groupby("ID")["Date"].nunique()
    valid_ids = valid_ids[valid_ids > 1].index
    sessions = sessions[sessions["ID"].isin(valid_ids)]

    records = []
    for id_, grp in sessions.groupby("ID"):
        grp = grp.sort_values("Week").reset_index(drop=True)
        weeks = grp["Week"].values
        cost = np.abs(weeks[:, None] - np.array(_TARGET_WEEKS)[None, :]).astype(float)
        row_ind, col_ind = linear_sum_assignment(cost)
        for new_order, (c, r) in enumerate(sorted(zip(col_ind, row_ind)), start=1):
            records.append({
                "ID": id_,
                "orig_Order": int(grp.loc[r, "Order"]),
                "Week": _TARGET_WEEKS[c],
                "new_Order": new_order,
                "Exp_type": "VIP",
            })
    vip_mapping = pd.DataFrame(records)

    # ---- TB ----
    df_tb = pd.read_parquet(tb_path, columns=["ID", "Order"]).drop_duplicates(["ID", "Order"])
    df_tb["orig_Order"] = df_tb["Order"]
    df_tb["Week"] = df_tb["Order"].map(_TB_ORDER_TO_WEEK)
    df_tb["new_Order"] = df_tb["Order"]
    df_tb["Exp_type"] = "TB"
    tb_mapping = df_tb[["ID", "orig_Order", "Week", "new_Order", "Exp_type"]].dropna(subset=["Week"])

    return pd.concat([vip_mapping, tb_mapping], ignore_index=True)

def combine_SOSpindle_phases(
    tb_pkl_path: str,
    vip_pkl_path: str,
    tb_parquet_path: str,
    vip_parquet_path: str,
) -> dict:
    """
    TB와 VIP SOSpindle phases pkl을 합침.
    VIP는 get_week_mapping()의 screening 로직(PSQI/ISI 필터, 1-date 제외, Hungarian)을 통과한 세션만 포함.

    Parameters
    ----------
    tb_parquet_path / vip_parquet_path : f_path 컬럼이 있는 Power DB parquet 경로

    Returns
    -------
    dict  key: (ID, Exp_type, orig_Order, new_Order, Week, raw_path)
          value: {stage: {ch: np.array of phases (rad)}}
    """
    mapping = get_week_mapping(tb_parquet_path, vip_parquet_path)

    with open(tb_pkl_path, "rb") as f:
        tb_phases = pickle.load(f)
    with open(vip_pkl_path, "rb") as f:
        vip_phases = pickle.load(f)

    combined = {}

    for exp_type, phases in [("TB", tb_phases), ("VIP", vip_phases)]:
        exp_map = (
            mapping[mapping["Exp_type"] == exp_type]
            .set_index(["ID", "orig_Order"])
        )
        for (ID, orig_order, raw_path), stg_phases in phases.items():
            if (ID, orig_order) not in exp_map.index:
                continue
            row = exp_map.loc[(ID, orig_order)]
            new_key = (
                ID,
                exp_type,
                int(orig_order),
                int(row["new_Order"]),
                int(row["Week"]),
                raw_path,
            )
            combined[new_key] = stg_phases

    return combined
