"""Build the 26 pretest features from the public OSF workbook."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = {
    "编号": "record_id",
    "预产期年龄取整数（根据公式计算的年龄后提取": "maternal_age",
    "丈夫年龄（蓝字为未知": "paternal_age",
    "孕产": "gravidity",
    "产次": "parity",
    "穿刺孕周取整数（含公式": "puncture_gestational_week",
    "产前诊断指征": "indication",
    "SNP结果": "snp_result",
}
BASE = ["maternal_age", "paternal_age", "gravidity", "parity",
        "puncture_gestational_week"]
DERIVED = ["nt_value", "t21_risk_denominator", "history_loss_count"]
PATTERNS = {
    "ind_ama": [r"高龄", r"AMA"],
    "ind_t21_screen": [r"21三体高风险", r"T21", r"唐氏筛查高风险", r"唐筛高风险"],
    "ind_t18_screen": [r"18三体高风险", r"T18"],
    "ind_t13_screen": [r"13三体高风险", r"T13"],
    "ind_nipt_general": [r"无创", r"NIPT", r"DNA"],
    "ind_nipt_sca": [r"性染色体异常", r"性染色体", r"47,XXY", r"47,XYY", r"45,X", r"47,XXX"],
    "ind_nipt_gain": [r"偏多", r"dup", r"重复"],
    "ind_nipt_loss": [r"偏少", r"缺失", r"del"],
    "ind_nipt_extended_chr": [r"16号染色体", r"20号染色体", r"22号染色体",
                              r"7号染色体", r"8号染色体", r"9号染色体"],
    "ind_nt": [r"\bNT\b", r"NT[:：]?\s*\d", r"颈项透明层"],
    "ind_us_nasal_bone": [r"鼻骨未显", r"鼻骨未显示", r"鼻骨显示不清", r"鼻骨缺失"],
    "ind_us_cystic_hygroma": [r"颈部水囊瘤"],
    "ind_us_other": [r"超声", r"胎儿", r"结构", r"心室强光斑", r"脐带囊肿"],
    "ind_history_abnormal_preg": [r"异常妊娠史", r"引产史"],
    "ind_history_loss": [r"自然流产", r"胚胎停育", r"死胎"],
    "ind_parental": [r"父", r"母", r"家族史", r"染色体", r"智力低下"],
    "ind_ivf": [r"IVF", r"试管"],
}
FEATURES = BASE + DERIVED + list(PATTERNS) + ["indication_count"]
LOW_RISK_NIPT = re.compile(
    r"(?:无创|NIPT|DNA).{0,24}(?:低风险|低危)|(?:低风险|低危).{0,24}(?:无创|NIPT|DNA)",
    re.IGNORECASE,
)
# A referral describing the outcome of THIS invasive test is not a pretest feature.
# This content-based rule avoids distributing a patient's identifier or report text.
OUTCOME_IN_REFERRAL = re.compile(
    r"本次.{0,16}(?:羊水穿刺|SNP|核型).{0,12}结果异常", re.IGNORECASE
)


def text(value):
    return "" if pd.isna(value) else str(value).strip()


def extract(pattern, value, default=np.nan):
    found = re.search(pattern, value, re.IGNORECASE) if value else None
    return float(found.group(1)) if found else default


def build_features(workbook: Path):
    raw = pd.read_excel(workbook, engine="openpyxl")
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required workbook columns: {sorted(missing)}")
    data = raw.rename(columns=RAW_COLUMNS).copy()
    data["snp_label"] = data.snp_result.map({"正常": 0, "异常": 1})
    data = data[data.record_id.notna() & data.snp_label.notna()].copy()
    excluded = data.indication.map(lambda v: bool(OUTCOME_IN_REFERRAL.search(text(v))))
    if excluded.sum() != 1:
        raise ValueError(f"Expected one outcome-containing referral, found {excluded.sum()}")
    data = data.loc[~excluded].copy()
    for name in BASE:
        data[name] = pd.to_numeric(data[name], errors="coerce")
    data["indication"] = data.indication.map(text)
    data["nt_value"] = data.indication.map(
        lambda v: extract(r"NT[:：]?\s*([0-9]+(?:\.[0-9]+)?)", v))
    data["t21_risk_denominator"] = data.indication.map(
        lambda v: extract(r"21三体高风险\s*1/([0-9]+)", v))
    data["history_loss_count"] = data.indication.map(
        lambda v: extract(r"自然流产([0-9]+)次", v,
                          extract(r"胚胎停育([0-9]+)次", v, 0)))
    for name, patterns in PATTERNS.items():
        expressions = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
        data[name] = data.indication.map(
            lambda v: int(not (name.startswith("ind_nipt_") and LOW_RISK_NIPT.search(v))
                          and any(expression.search(v) for expression in expressions)))
    data["indication_count"] = data[list(PATTERNS)].sum(axis=1)
    data = data.reset_index(drop=True)
    if len(data) != 4025 or int(data.snp_label.sum()) != 892 or not data.record_id.is_unique:
        raise ValueError("Cohort does not match the documented 4025 cases / 892 outcomes")
    if len(FEATURES) != 26:
        raise AssertionError("Expected 26 features")
    return data, FEATURES
