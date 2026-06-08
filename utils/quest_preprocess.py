# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 17:03:56 2025

@author: Jeyoon Lee
"""

import pandas as pd
import numpy as np
from .quest_config import QUEST_CFG

# ===== CONFIG =====
quest_tb_list = QUEST_CFG.quest_tb_list
quest_ec_list =  QUEST_CFG.quest_ec_list
all_quest_list = QUEST_CFG.all_quest_list

quest_rules = QUEST_CFG.quest_rules
abnormal_baseline = QUEST_CFG.abnormal_baseline

def replace_missing_strings(df, missing_strings=None):
    """엑셀 내 unknown/nr/na/빈칸 등을 NaN으로 정리."""
    if missing_strings is None:
        missing_strings = ["unknown", "nr", "na", ""]
        
    missing_lower = {s.lower() for s in missing_strings}
    
    def convert(x):
        if isinstance(x, str) and x.strip().lower() in missing_lower:
            return np.nan
        return x
    
    df = df.apply(lambda col: col.map(convert))
    return df.infer_objects(copy=False)


def classify_questionnaire(df, quest_rules=quest_rules, quest_list=all_quest_list, suffix="_c"):
    """각 설문 점수를 미리 정의한 cut-off 기준으로 범주형으로 나눔."""
    for qname, cfg in quest_rules.items():
        if qname not in df.columns:
            continue
        if qname in quest_list:
            bins = cfg["bins"]
            labels = cfg["labels"]
            new_col = f"{qname}{suffix}"
            df[new_col] = pd.cut(
                df[qname],
                bins=bins,
                labels=labels,
                right=True,
                include_lowest=True,
            )
    return df

def convert_excel_dt_datetime(df,
                              col_names: list|str):
    if isinstance(col_names, str):
        col_names = [col_names]
    for col in col_names:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], unit='D', origin='1899-12-30')
    

def load_questionnare_data(f_path="Data/tVNS_Sleep.xlsb",
                           sheets_name=("Participants", "Assessments"),
                           excel_date_cols: list|str = ['Birth_date', 'Exp_start', 'Exp_end', 'Date'],
                           quest_rules=quest_rules,
                           all_quest_list=all_quest_list):
    
    """load a excel file for tVNS stimulation exp. and preprocess it."""
    sheets = pd.read_excel(f_path, sheet_name=list(sheets_name))

    p_df = replace_missing_strings(sheets[sheets_name[0]])
    convert_excel_dt_datetime(p_df, excel_date_cols)
    
    a_df = replace_missing_strings(sheets[sheets_name[1]])
    a_df = classify_questionnaire(a_df, quest_rules=quest_rules)
    convert_excel_dt_datetime(a_df, excel_date_cols)
    
    # screening 1) 세션 0~1회인 사람 drop
    drop_list = p_df[(p_df["N_sessions"] == 0) | (p_df["N_sessions"] == 1)]["ID"].unique()
    a_df = a_df[~a_df["ID"].isin(drop_list)]
    p_df = p_df[~p_df["ID"].isin(drop_list)]

    # screening 2) -800 같은 계산 에러 값 제거
    for qn in all_quest_list:
        if qn in a_df.columns:
            a_df.loc[a_df[qn] < 0, qn] = np.nan

    return p_df, a_df

def load_and_add_Order_column(meta_path='Data/Recording_metadata.xlsx', 
                              exp_type='TB'):
    # EEG meta 
    df_meta = pd.read_excel(meta_path)
    df_meta = add_datetime_col(df_meta, col_name='Timestamp', out_col_name='Timestamp')

    sub_meta = df_meta.loc[df_meta['Exp_type'] == exp_type].copy()
    sub_meta = sub_meta.sort_values(['ID', 'Timestamp'])
    sub_meta['Order'] = sub_meta.groupby('ID').cumcount() + 1
    sub_meta['Date'] = sub_meta['Timestamp'].dt.date

    # Update EEG meta
    df_meta = df_meta.copy()
    df_meta.loc[sub_meta.index, 'Order'] = sub_meta['Order']
    df_meta.loc[sub_meta.index, 'Date'] = sub_meta['Date']

    # Assessment meta 
    _, df_a = load_questionnare_data()
    sub_a = df_a.loc[df_a['Exp_type'] == exp_type].copy()

    sub_a = add_datetime_col(sub_a, col_name='Timestamp', out_col_name='Timestamp')
    sub_a['Date'] = sub_a['Timestamp'].dt.date

    order_map = (
        sub_meta[['ID', 'Date', 'Exp_type', 'Order']]
        .drop_duplicates(['ID', 'Date', 'Exp_type'])
        .set_index(['ID', 'Date', 'Exp_type'])['Order']
    )

    key_index = sub_a.set_index(['ID', 'Date', 'Exp_type']).index
    sub_a['Order'] = key_index.map(order_map)
    sub_a['SurveyWave'] = sub_a['Order'] - 1

    # Update Assessment meta
    df_a = df_a.copy()
    df_a.loc[sub_a.index, 'Order'] = sub_a['Order']
    df_a.loc[sub_a.index, 'SurveyWave'] = sub_a['SurveyWave']
    df_a.loc[sub_a.index, 'Date'] = sub_a['Date']

    return df_meta, df_a

def add_datetime_col(df: pd.DataFrame, 
                     col_name: str,
                     out_col_name: str|None = None,
                     dt_str: str|None = None) -> pd.DataFrame:
    
    if dt_str is None:
        dt_str = "%Y-%m-%d-%H%M"
    
    df = df.copy()
    new_col  = pd.to_datetime(df['Timestamp'], format = dt_str)
    
    if out_col_name is None:
        df[f'{col_name}_dt'] = new_col
    else:
        df[out_col_name] = new_col
        
    return df