# feature_engineering.py
"""
Feature engineering functions for Credit Risk Prediction System
Contains all feature creation and aggregation logic
"""

from pathlib import Path
import gc
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from utils import cache_load, cache_save, reduce_memory

__all__ = [
    "safe_divide",
    "agg_numeric",
    "agg_categorical",
    "build_feature_matrix",
    "attach_curr_from_prev",
    "build_bureau_features",
    "build_prev_features",
    "build_installments_features",
    "build_pos_features",
    "build_cc_features",
]


def safe_divide(a: pd.Series, b: pd.Series, fill_value: float = np.nan) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        result = a / b
    return result.replace([np.inf, -np.inf], np.nan).fillna(fill_value)


def _named_quantile(p: float):
    def _q(x):
        return x.quantile(p)
    _q.__name__ = f"q{int(p*100):02d}"
    return _q


def _miss_ratio(x):
    return x.isna().mean()
_miss_ratio.__name__ = "miss_ratio"


def agg_numeric(
    df: pd.DataFrame,
    key: str,
    prefix: str,
    exclude: Optional[List[str]] = None,
    use_quantiles: bool = None,
    quantiles: Optional[List[float]] = None,
    use_miss_ratio: bool = None,
    cfg: dict = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    if cfg is not None:
        use_quantiles = cfg["fe_use_quantiles"] if use_quantiles is None else use_quantiles
        quantiles = cfg["fe_quantiles"] if quantiles is None else quantiles
        use_miss_ratio = cfg["fe_use_miss_ratio"] if use_miss_ratio is None else use_miss_ratio
        sort_groupby = cfg.get("fe_sort_groupby", False)
        use_float32 = cfg.get("fe_float32", True)
    else:
        use_quantiles = False if use_quantiles is None else use_quantiles
        quantiles = [0.25, 0.5, 0.75] if quantiles is None else quantiles
        use_miss_ratio = False if use_miss_ratio is None else use_miss_ratio
        sort_groupby = False
        use_float32 = True

    exclude = set(exclude or []) | {key}
    num_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return pd.DataFrame()

    agg_fns = ["count", "mean", "std", "min", "max", "sum"]
    if use_quantiles:
        for q in quantiles:
            agg_fns.append(_named_quantile(float(q)))
    if use_miss_ratio:
        agg_fns.append(_miss_ratio)

    g = df.groupby(key, sort=sort_groupby)[num_cols].agg(agg_fns)
    if use_float32:
        g = g.astype("float32")
    g.columns = [f"{prefix}_{col}_{stat}".upper() for col, stat in g.columns]
    return g


def agg_categorical(
    df: pd.DataFrame,
    key: str,
    cat_col: str,
    prefix: str,
    topk: int = 10,
    min_freq: float = 0.01,
    cfg: dict = None,
) -> pd.DataFrame:
    if df is None or df.empty or cat_col not in df.columns or key not in df.columns:
        return pd.DataFrame()

    use_float32 = cfg.get("fe_float32", True) if cfg else True
    sub = df[[key, cat_col]].copy()
    sub[cat_col] = sub[cat_col].astype("object").fillna("MISSING")

    vc = sub[cat_col].value_counts(normalize=True)
    top_cats = vc[vc >= min_freq].index.tolist()
    if "MISSING" in vc.index and "MISSING" not in top_cats:
        top_cats = ["MISSING"] + [c for c in top_cats if c != "MISSING"]
    top_cats = top_cats[:topk]

    sub[cat_col] = np.where(sub[cat_col].isin(top_cats), sub[cat_col], "OTHER")
    ct = pd.crosstab(sub[key], sub[cat_col], normalize="index")
    ct.columns = [f"{prefix}_{cat_col}_{v}_RATE".upper() for v in ct.columns]
    if use_float32:
        ct = ct.astype("float32")
    return ct


def build_feature_matrix(
    app_df: pd.DataFrame,
    bureau_feat: pd.DataFrame,
    prev_feat: pd.DataFrame,
    ins_feat: pd.DataFrame,
    pos_feat: pd.DataFrame,
    cc_feat: pd.DataFrame,
    id_col: str,
    target_col: Optional[str] = None,
    cfg: dict = None,
) -> pd.DataFrame:
    X = app_df.copy()
    if target_col and target_col in X.columns:
        X = X.drop(columns=[target_col])
    X = X.set_index(id_col)

    feature_blocks = [
        ("bureau", bureau_feat),
        ("prev", prev_feat),
        ("installments", ins_feat),
        ("pos", pos_feat),
        ("credit_card", cc_feat),
    ]

    for name, block in feature_blocks:
        if block is not None and len(block) > 0:
            if id_col in block.columns:
                block = block.set_index(id_col)
            before = X.shape[1]
            X = X.join(block, how="left")
            added = X.shape[1] - before
            print(f"[join] {name:12s} added {added:4d} features -> total: {X.shape[1]:5d}")

    threshold = cfg.get("high_cardinality_threshold", 100) if cfg else 100
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        nunique = X[col].nunique()
        if nunique > threshold:
            print(f"[warning] High cardinality column '{col}': {nunique} unique values")
    return X


def attach_curr_from_prev(
    df: pd.DataFrame, prev: pd.DataFrame, verbose_name: str = ""
) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if "SK_ID_PREV" not in df.columns:
        raise ValueError(f"{verbose_name}: Expected 'SK_ID_PREV' in dataframe")
    if prev is None or prev.empty:
        raise ValueError(f"{verbose_name}: Previous application table is required")

    if "SK_ID_CURR" in df.columns:
        df = df.drop(columns=["SK_ID_CURR"])
    mapping = prev[["SK_ID_PREV", "SK_ID_CURR"]].drop_duplicates()
    before = len(df)
    df = pd.merge(df, mapping, on="SK_ID_PREV", how="inner")
    after = len(df)

    if "SK_ID_CURR_y" in df.columns:
        df["SK_ID_CURR"] = df["SK_ID_CURR_y"]
        cols_to_drop = [c for c in df.columns if c.endswith("_x") or c.endswith("_y")]
        df = df.drop(columns=cols_to_drop)

    coverage = after / max(before, 1)
    print(f"[{verbose_name}] Mapped {after:,}/{before:,} rows ({coverage:.1%}) to SK_ID_CURR")
    return df


def _resolve_cache(cache_name: str, cfg: dict, cache_dir: Path):
    cache_dir = Path(cache_dir or cfg.get("fe_cache_dir", "./artifacts/fe_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return (
        cache_dir,
        cfg.get("fe_cache", True),
        cfg.get("fe_cache_force", False),
        cache_name,
    )


def build_bureau_features(
    bureau: pd.DataFrame, bb: pd.DataFrame, id_col: str, cfg: dict, cache_dir: Path
) -> pd.DataFrame:
    cache_dir, use_cache, force, cache_name = _resolve_cache("bureau_features_v2", cfg, cache_dir)
    if use_cache and (cached := cache_load(cache_name, cache_dir, force)) is not None:
        return cached
    if bureau is None or bureau.empty:
        return pd.DataFrame()

    b = bureau.copy()
    features = []

    if bb is not None and not bb.empty and "SK_ID_BUREAU" in bb.columns:
        bb2 = bb.copy()
        status_map = {"C": 0, "X": 1, "0": 2, "1": 3, "2": 4, "3": 5, "4": 6, "5": 7}
        bb2["STATUS_CODE"] = bb2["STATUS"].map(status_map).fillna(-1)
        bb_agg = bb2.groupby("SK_ID_BUREAU").agg({
            "MONTHS_BALANCE": ["min", "max", "count"],
            "STATUS_CODE": ["mean", "max", "std"],
        })
        bb_agg.columns = ["_".join(col) for col in bb_agg.columns]
        bb_agg["BB_MONTHS_HISTORY"] = bb_agg["MONTHS_BALANCE_max"] - bb_agg["MONTHS_BALANCE_min"]

        dpd_agg = bb2[bb2["STATUS_CODE"] > 2].groupby("SK_ID_BUREAU").agg({
            "STATUS_CODE": ["count", "mean", "max"],
            "MONTHS_BALANCE": ["nunique"]
        })
        dpd_agg.columns = ["BB_DPD_" + "_".join(col).upper() for col in dpd_agg.columns]
        bb_agg = bb_agg.join(dpd_agg, how="left").fillna(0)
        b = b.merge(bb_agg, left_on="SK_ID_BUREAU", right_index=True, how="left")

    for credit_type in b["CREDIT_TYPE"].value_counts().head(10).index:
        mask = b["CREDIT_TYPE"] == credit_type
        type_prefix = credit_type.replace(" ", "_").replace(",", "").upper()[:15]
        b[f"BUREAU_{type_prefix}_CNT"] = mask.astype(int)
        b[f"BUREAU_{type_prefix}_AMT"] = b["AMT_CREDIT_SUM"].where(mask, 0)

    b["BUREAU_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["BUREAU_CLOSED"] = (b["CREDIT_ACTIVE"] == "Closed").astype(int)
    b["BUREAU_SOLD"] = (b["CREDIT_ACTIVE"] == "Sold").astype(int)
    b["BUREAU_HAS_OVERDUE"] = (b["AMT_CREDIT_SUM_OVERDUE"] > 0).astype(int)
    b["BUREAU_OVERDUE_RATIO"] = safe_divide(b["AMT_CREDIT_SUM_OVERDUE"], b["AMT_CREDIT_SUM"])
    b["BUREAU_MAX_OVERDUE_RATIO"] = safe_divide(b["AMT_CREDIT_MAX_OVERDUE"], b["AMT_CREDIT_SUM"])
    b["BUREAU_DAYS_ENDDATE_REMAINING"] = b["DAYS_CREDIT_ENDDATE"] - b["DAYS_CREDIT"]
    b["BUREAU_CREDIT_DURATION"] = b["DAYS_ENDDATE_FACT"] - b["DAYS_CREDIT"]
    b["BUREAU_ENDDATE_FACT_DIFF"] = b["DAYS_ENDDATE_FACT"] - b["DAYS_CREDIT_ENDDATE"]
    b["BUREAU_DEBT_CREDIT_RATIO"] = safe_divide(b["AMT_CREDIT_SUM_DEBT"], b["AMT_CREDIT_SUM"])
    b["BUREAU_DEBT_LIMIT_RATIO"] = safe_divide(b["AMT_CREDIT_SUM_DEBT"], b["AMT_CREDIT_SUM_LIMIT"])
    b["BUREAU_CNT_PROLONGED"] = b["CNT_CREDIT_PROLONG"].fillna(0)
    b["BUREAU_HAS_PROLONGED"] = (b["CNT_CREDIT_PROLONG"] > 0).astype(int)

    num_agg = agg_numeric(b, id_col, "BUREAU", exclude=["SK_ID_BUREAU"], cfg=cfg)
    features.append(num_agg)

    for col in ["CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE"]:
        if col in b.columns:
            features.append(agg_categorical(b, id_col, col, "BUREAU", topk=5, cfg=cfg))

    custom_agg = b.groupby(id_col).agg({
        "BUREAU_ACTIVE": "sum",
        "BUREAU_CLOSED": "sum",
        "BUREAU_HAS_OVERDUE": ["sum", "mean"],
        "BUREAU_HAS_PROLONGED": ["sum", "mean"],
        "DAYS_CREDIT": ["min", "max"],
        "DAYS_CREDIT_UPDATE": "max",
    })
    custom_agg.columns = ["_".join(col).upper() if isinstance(col, tuple) else col.upper() for col in custom_agg.columns]
    features.append(custom_agg)

    result = pd.concat(features, axis=1)
    result = reduce_memory(result)
    cache_save(cache_name, result, cache_dir)

    if cfg.get("fe_cleanup_intermediate", False):
        del b, features
        gc.collect()
    return result


def build_prev_features(
    prev: pd.DataFrame, id_col: str, cfg: dict, cache_dir: Path
) -> pd.DataFrame:
    cache_dir, use_cache, force, cache_name = _resolve_cache("prev_features_v3", cfg, cache_dir)
    if use_cache and (cached := cache_load(cache_name, cache_dir, force)) is not None:
        return cached
    if prev is None or prev.empty:
        return pd.DataFrame()

    p = prev.copy()
    p["PREV_APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype(np.int8)
    p["PREV_REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(np.int8)
    p["PREV_APP_CREDIT_RATIO"] = (p["AMT_APPLICATION"] / p["AMT_CREDIT"].replace(0, np.nan)).fillna(0).astype(np.float32)
    p["PREV_DOWN_PAYMENT_RATIO"] = (p["AMT_DOWN_PAYMENT"] / p["AMT_GOODS_PRICE"].replace(0, np.nan)).fillna(0).astype(np.float32)
    total_payment = p["CNT_PAYMENT"] * p["AMT_ANNUITY"]
    p["PREV_INTEREST_RATE"] = ((total_payment - p["AMT_CREDIT"]) / p["AMT_CREDIT"].replace(0, np.nan)).fillna(0).astype(np.float32)
    p["PREV_DAYS_DECISION_DELAY"] = (p["DAYS_DECISION"] - p["DAYS_FIRST_DRAWING"]).astype(np.float32)

    agg_dict = {
        "PREV_APPROVED": ["sum", "mean"],
        "PREV_REFUSED": ["sum", "mean"],
        "AMT_CREDIT": ["mean", "sum"],
        "AMT_ANNUITY": ["mean", "max"],
        "PREV_APP_CREDIT_RATIO": ["mean", "max"],
        "PREV_DOWN_PAYMENT_RATIO": ["mean"],
        "PREV_INTEREST_RATE": ["mean", "max"],
        "DAYS_DECISION": ["mean", "min"],
        "CNT_PAYMENT": ["mean", "max"],
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in p.columns}
    result = p.groupby(id_col).agg(agg_dict)
    result.columns = ["PREV_" + "_".join(col).upper() for col in result.columns]
    result["PREV_COUNT"] = p.groupby(id_col).size()

    contract_status = pd.crosstab(p[id_col], p["NAME_CONTRACT_STATUS"], normalize="index")
    contract_status.columns = ["PREV_STATUS_" + col.upper() + "_RATE" for col in contract_status.columns]
    result = result.join(contract_status, how="left")

    for col in result.columns:
        if result[col].dtype == "float64":
            result[col] = result[col].astype(np.float32)
        elif result[col].dtype == "int64":
            result[col] = result[col].astype(np.int32)

    cache_save(cache_name, result, cache_dir)
    del p
    gc.collect()
    return result


def build_installments_features(
    ins: pd.DataFrame, prev: pd.DataFrame, id_col: str, cfg: dict, cache_dir: Path
) -> pd.DataFrame:
    cache_dir, use_cache, force, cache_name = _resolve_cache("installments_features_v5", cfg, cache_dir)
    if use_cache and (cached := cache_load(cache_name, cache_dir, force)) is not None:
        return cached
    if ins is None or ins.empty:
        return pd.DataFrame()

    s = ins.copy()
    if "SK_ID_CURR" in s.columns:
        s = s.drop(columns=["SK_ID_CURR"])
    mapping = prev[["SK_ID_PREV", "SK_ID_CURR"]].drop_duplicates()
    s = pd.merge(s, mapping, on="SK_ID_PREV", how="inner")
    if "SK_ID_CURR_y" in s.columns:
        s["SK_ID_CURR"] = s["SK_ID_CURR_y"]
        s = s.drop(columns=["SK_ID_CURR_x", "SK_ID_CURR_y"])
    elif "SK_ID_CURR_x" in s.columns and "SK_ID_CURR" not in s.columns:
        s["SK_ID_CURR"] = s["SK_ID_CURR_x"]
        s = s.drop(columns=[c for c in ["SK_ID_CURR_x", "SK_ID_CURR_y"] if c in s.columns])
    s = s[s["SK_ID_CURR"].notna()]
    if s.empty or "SK_ID_CURR" not in s.columns:
        return pd.DataFrame()

    s["INS_PAYMENT_DELAY"] = s["DAYS_ENTRY_PAYMENT"] - s["DAYS_INSTALMENT"]
    s["INS_PAYMENT_RATIO"] = (s["AMT_PAYMENT"] / s["AMT_INSTALMENT"].replace(0, np.nan)).fillna(1.0)
    s["INS_DPD_30"] = (s["INS_PAYMENT_DELAY"] > 30).astype(int)
    s["INS_DPD_60"] = (s["INS_PAYMENT_DELAY"] > 60).astype(int)

    agg_dict = {
        "AMT_INSTALMENT": ["mean", "sum"],
        "AMT_PAYMENT": ["mean", "sum"],
        "INS_PAYMENT_DELAY": ["mean", "max"],
        "INS_PAYMENT_RATIO": ["mean", "min"],
        "INS_DPD_30": "mean",
        "INS_DPD_60": "mean",
    }
    result = s.groupby("SK_ID_CURR").agg(agg_dict)
    result.columns = ["INS_" + "_".join(col).upper() if isinstance(col, tuple) else "INS_" + col.upper() + "_MEAN" for col in result.columns]
    result["INS_COUNT"] = s.groupby("SK_ID_CURR").size()
    result["INS_NUM_LOANS"] = s.groupby("SK_ID_CURR")["SK_ID_PREV"].nunique()
    for col in result.columns:
        if result[col].dtype == "float64":
            result[col] = result[col].astype("float32")
    cache_save(cache_name, result, cache_dir)
    return result


def build_pos_features(
    pos: pd.DataFrame, prev: pd.DataFrame, id_col: str, cfg: dict, cache_dir: Path
) -> pd.DataFrame:
    cache_dir, use_cache, force, cache_name = _resolve_cache("pos_features_v4", cfg, cache_dir)
    if use_cache and (cached := cache_load(cache_name, cache_dir, force)) is not None:
        return cached
    if pos is None or pos.empty:
        return pd.DataFrame()

    q = attach_curr_from_prev(pos.copy(), prev, verbose_name="POS")
    if q.empty or "SK_ID_CURR" not in q.columns:
        return pd.DataFrame()

    q["POS_DPD_GT0"] = (q["SK_DPD"] > 0).astype(np.int8)
    q["POS_DPD_GT30"] = (q["SK_DPD"] > 30).astype(np.int8)
    q["POS_RECENT_3M"] = (q["MONTHS_BALANCE"] >= -3).astype(np.int8)

    agg_dict = {
        "POS_DPD_GT0": ["sum", "mean"],
        "POS_DPD_GT30": ["sum", "mean"],
        "POS_RECENT_3M": "sum",
        "CNT_INSTALMENT": ["mean", "sum"],
        "CNT_INSTALMENT_FUTURE": ["mean", "sum"],
        "SK_DPD": ["mean", "max"],
        "MONTHS_BALANCE": ["min", "max"],
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in q.columns}
    result = q.groupby("SK_ID_CURR").agg(agg_dict)
    result.columns = ["POS_" + "_".join(col).upper() if isinstance(col, tuple) else col for col in result.columns]
    result["POS_N_LOANS"] = q.groupby("SK_ID_CURR")["SK_ID_PREV"].nunique()
    for col in result.columns:
        if result[col].dtype == "float64":
            result[col] = result[col].astype(np.float32)
        elif result[col].dtype == "int64":
            result[col] = result[col].astype(np.int32)
    cache_save(cache_name, result, cache_dir)
    del q
    gc.collect()
    return result


def build_cc_features(
    cc: pd.DataFrame, prev: pd.DataFrame, id_col: str, cfg: dict, cache_dir: Path
) -> pd.DataFrame:
    cache_dir, use_cache, force, cache_name = _resolve_cache("cc_features_v4", cfg, cache_dir)
    if use_cache and (cached := cache_load(cache_name, cache_dir, force)) is not None:
        return cached
    if cc is None or cc.empty:
        return pd.DataFrame()

    c = attach_curr_from_prev(cc.copy(), prev, verbose_name="credit_card")
    if c.empty or "SK_ID_CURR" not in c.columns:
        return pd.DataFrame()

    c["CC_UTILIZATION"] = (c["AMT_BALANCE"] / c["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)).fillna(0).astype(np.float32)
    c["CC_OVER_LIMIT"] = (c["CC_UTILIZATION"] > 1).astype(np.int8)
    c["CC_PAYMENT_RATIO"] = (c["AMT_PAYMENT_TOTAL_CURRENT"] / c["AMT_INST_MIN_REGULARITY"].replace(0, np.nan)).fillna(0).astype(np.float32)
    c["CC_DPD_GT0"] = (c["SK_DPD"] > 0).astype(np.int8)
    c["CC_DPD_GT30"] = (c["SK_DPD"] > 30).astype(np.int8)

    agg_dict = {
        "AMT_BALANCE": ["mean", "max"],
        "CC_UTILIZATION": ["mean", "max"],
        "CC_OVER_LIMIT": ["sum", "mean"],
        "CC_PAYMENT_RATIO": ["mean", "min"],
        "CC_DPD_GT0": ["sum", "mean"],
        "CC_DPD_GT30": ["sum", "mean"],
        "AMT_DRAWINGS_ATM_CURRENT": "sum",
        "AMT_DRAWINGS_CURRENT": "sum",
        "SK_DPD": ["mean", "max"],
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in c.columns}
    result = c.groupby("SK_ID_CURR").agg(agg_dict)
    result.columns = ["CC_" + "_".join(col).upper() if isinstance(col, tuple) else col for col in result.columns]
    result["CC_N_CARDS"] = c.groupby("SK_ID_CURR")["SK_ID_PREV"].nunique()
    for col in result.columns:
        if result[col].dtype == "float64":
            result[col] = result[col].astype(np.float32)
        elif result[col].dtype == "int64":
            result[col] = result[col].astype(np.int32)
    cache_save(cache_name, result, cache_dir)
    del c
    gc.collect()
    return result