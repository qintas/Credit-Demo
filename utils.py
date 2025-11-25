# utils.py
"""
Utility functions for Credit Risk Prediction System
Core utilities for data processing, statistics, and analysis
"""

import os
import gc
import time
import pickle
import hashlib
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Iterable, Callable
from math import sqrt
from scipy import stats
from scipy.stats import norm
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from category_encoders import TargetEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import re

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 100, "figure.figsize": (10, 6)})

DEFAULT_SENTINELS: Dict[str, Iterable] = {
    "numeric": {-999, -99, -9, 9, 99, 999, np.inf, -np.inf},
    "categorical": {
        "na", "n/a", "none", "null", "nan", "missing", "unknown", "__missing__", ""
    },
}


def DEFAULT_DOMAIN_RULES() -> List[Dict]:
    return [
        {
            "cols": {"regex": r"^FLAG_"},
            "note": "non-binary->NaN",
            "make_mask": lambda s_num, s: (~s_num.isin([0, 1])) & s_num.notna(),
            "replace_with": np.nan,
            "add_indicator_suffix": "was_non_binary",
        },
        {
            "cols": {"regex": r"^AMT_"},
            "note": "negative_amount->NaN",
            "make_mask": lambda s_num, s: s_num < 0,
            "replace_with": np.nan,
            "add_indicator_suffix": "was_negative",
        },
        {
            "cols": {"regex": r"^DAYS_"},
            "note": "unrealistic_days->NaN",
            "make_mask": lambda s_num, s: (s_num > 0) | (s_num.abs() > 200 * 365),
            "replace_with": np.nan,
            "add_indicator_suffix": "was_unrealistic",
        },
        {
            "cols": {"regex": r"^HOUR_"},
            "note": "hour_out_of_[0,23]->NaN",
            "make_mask": lambda s_num, s: (s_num < 0) | (s_num > 23),
            "replace_with": np.nan,
            "add_indicator_suffix": "was_oob",
        },
        {
            "cols": {"regex": r".*(RATE|RATIO).*"},
            "note": "rate_out_of_[0,1]->NaN",
            "make_mask": lambda s_num, s: (s_num < 0) | (s_num > 1),
            "replace_with": np.nan,
            "add_indicator_suffix": "was_oob",
        },
        {
            "cols": {"regex": r".*(PERC|PERCENT).*"},
            "note": "percent_out_of_[0,100]->NaN",
            "make_mask": lambda s_num, s: (s_num < 0) | (s_num > 100),
            "replace_with": np.nan,
            "add_indicator_suffix": "was_oob",
        },
    ]


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)


def _ensure_missing_category(s: pd.Series, value="__MISSING__") -> pd.Series:
    if pd.api.types.is_categorical_dtype(s):
        if value not in s.cat.categories:
            s = s.cat.add_categories([value])
    return s


def _preserve_nullable_int(s: pd.Series) -> pd.Series:
    try:
        if pd.api.types.is_integer_dtype(s.dtype):
            return s.astype("Int64")
    except Exception:
        pass
    return s


def _to_numeric(s: pd.Series) -> pd.Series:
    return s if _is_numeric(s) else pd.to_numeric(s, errors="coerce")


def _target_columns(columns: Iterable[str], spec: Dict) -> List[str]:
    if "list" in spec and spec["list"]:
        return [c for c in spec["list"] if c in columns]
    if "regex" in spec and spec["regex"]:
        rgx = re.compile(spec["regex"], flags=re.IGNORECASE)
        return [c for c in columns if rgx.search(c)]
    return []


def clean_sentinels(
    df: pd.DataFrame,
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    sentinels: Dict[str, Iterable] = DEFAULT_SENTINELS,
    add_indicators: bool = True,
    per_column: Optional[Dict[str, Iterable]] = None,
    domain_rules: Optional[List[Dict]] = None,
    id_like_cols: Iterable[str] = (),
    normalize_strings: bool = True,
    treat_infinite_as_na: bool = True,
    skip_if_all_zero_indicator: bool = True,
    dataset_name: Optional[str] = None,
    return_report: bool = False,
):
    df = df.copy()
    per_column = per_column or {}
    domain_rules = domain_rules or []
    report_rows: List[Dict] = []

    cat_tokens_norm = {str(x).strip().casefold() for x in set(sentinels.get("categorical", []))}
    num_sentinels = set(sentinels.get("numeric", []))

    for col in numeric_cols:
        if col not in df.columns or col in id_like_cols:
            continue
        s = df[col]
        s_num = _to_numeric(s)
        mask = s_num.isin(num_sentinels)
        if treat_infinite_as_na and _is_numeric(s_num):
            mask |= np.isinf(s_num)
        if col in per_column:
            mask |= s_num.isin(set(per_column[col]))

        if add_indicators and (not skip_if_all_zero_indicator or mask.any()):
            df[f"{col}__was_sentinel"] = mask.astype("Int8")

        before_na = df[col].isna().sum()
        df[col] = _preserve_nullable_int(df[col])
        df.loc[mask, col] = np.nan
        after_na = df[col].isna().sum()
        delta = int(after_na - before_na)
        if delta > 0:
            report_rows.append({
                "dataset": dataset_name,
                "column": col,
                "action": "sentinel_numeric->NaN",
                "note": "list/inf/per-column",
                "replaced": delta,
                "indicator": f"{col}__was_sentinel" if add_indicators and mask.any() else "",
            })

    for col in categorical_cols:
        if col not in df.columns or col in id_like_cols:
            continue
        s = df[col].astype("string")
        s_norm = s.str.strip().str.casefold() if normalize_strings else s
        mask = s_norm.isin(cat_tokens_norm) | s.isna()

        if add_indicators and (not skip_if_all_zero_indicator or mask.any()):
            df[f"{col}__was_sentinel"] = mask.astype("Int8")

        if pd.api.types.is_categorical_dtype(df[col]):
            df[col] = _ensure_missing_category(df[col], "__MISSING__")

        df.loc[mask, col] = "__MISSING__"
        if mask.any():
            report_rows.append({
                "dataset": dataset_name,
                "column": col,
                "action": "sentinel_categorical->__MISSING__",
                "note": "string tokens/NaN",
                "replaced": int(mask.sum()),
                "indicator": f"{col}__was_sentinel" if add_indicators and mask.any() else "",
            })

    for rule in domain_rules:
        cols = _target_columns(df.columns, rule.get("cols", {}))
        if not cols:
            continue
        note = rule.get("note", "rule")
        replace_with = rule.get("replace_with", np.nan)
        ind_suffix = rule.get("add_indicator_suffix", None)
        make_mask: Callable[[pd.Series, pd.Series], pd.Series] = rule["make_mask"]

        for col in cols:
            if col in id_like_cols or col not in df.columns:
                continue
            s = df[col]
            s_num = _to_numeric(s)
            mask = make_mask(s_num, s)
            if not isinstance(mask, pd.Series):
                mask = pd.Series(False, index=s.index)
            mask = mask.fillna(False)
            if not mask.any():
                continue

            ind_name = ""
            if add_indicators and ind_suffix:
                ind_name = f"{col}__{ind_suffix}"
                df[ind_name] = mask.astype("Int8")

            if replace_with == "__MISSING__" and pd.api.types.is_categorical_dtype(df[col]):
                df[col] = _ensure_missing_category(df[col], "__MISSING__")
            df[col] = _preserve_nullable_int(df[col])

            cnt = int(mask.sum())
            df.loc[mask, col] = replace_with
            report_rows.append({
                "dataset": dataset_name,
                "column": col,
                "action": "domain_rule",
                "note": note,
                "replaced": cnt,
                "indicator": ind_name,
            })

    report = pd.DataFrame(report_rows).sort_values(["replaced"], ascending=False).reset_index(drop=True)

    if return_report:
        return df, report
    return df


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - alpha / 2.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * sqrt((p * (1 - p) / n) + (z * z / (4 * n * n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def default_rate_ci(
    df: pd.DataFrame, target: str, group_cols: List[str], alpha: float = 0.05
) -> pd.DataFrame:
    present_cols = [c for c in group_cols if c in df.columns]
    if not present_cols:
        print("[CI] None of the requested group columns are present.")
        return pd.DataFrame(columns=["group", "n", "defaults", "rate", "ci_low", "ci_high"])
    g = df.groupby(present_cols, dropna=False)[target]
    rows = []
    for group_vals, s in g:
        n = s.shape[0]
        k = int(s.sum())
        low, high = wilson_ci(k, n, alpha)
        rate = k / n if n > 0 else np.nan
        if not isinstance(group_vals, tuple):
            group_vals = (group_vals,)
        rows.append({
            "group": dict(zip(present_cols, group_vals)),
            "n": n,
            "defaults": k,
            "rate": rate,
            "ci_low": low,
            "ci_high": high,
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    preds: np.ndarray,
    metric_fn,
    B: int = 1000,
    alpha: float = 0.05,
    rng: Optional[int] = 42,
):
    rng = np.random.default_rng(rng)
    n = len(y_true)
    stats = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        stats.append(metric_fn(y_true[idx], preds[idx]))
    lo = np.quantile(stats, alpha / 2)
    hi = np.quantile(stats, 1 - alpha / 2)
    return np.mean(stats), lo, hi


def compare_models_with_bootstrap(
    y_true: np.ndarray,
    pred_dict: Dict[str, np.ndarray],
    B: int = 1000,
    alpha: float = 0.05,
):
    records = []
    for name, p in pred_dict.items():
        auc_mean, auc_lo, auc_hi = bootstrap_metric_ci(y_true, p, roc_auc_score, B=B, alpha=alpha)
        ap_mean, ap_lo, ap_hi = bootstrap_metric_ci(y_true, p, average_precision_score, B=B, alpha=alpha)
        bri = brier_score_loss(y_true, p)
        records.append({
            "model": name,
            "roc_auc_mean": auc_mean,
            "roc_auc_lo": auc_lo,
            "roc_auc_hi": auc_hi,
            "pr_auc_mean": ap_mean,
            "pr_auc_lo": ap_lo,
            "pr_auc_hi": ap_hi,
            "brier": bri,
        })
    return pd.DataFrame.from_records(records).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)


def reduce_memory(
    df: pd.DataFrame, verbose: bool = True, exclude: set = None
) -> pd.DataFrame:
    if exclude is None:
        exclude = set()

    out = df.copy()
    start_mem = out.memory_usage(deep=True).sum() / 1024**2

    def _choose_int_dtype(minv, maxv, has_na, unsigned):
        if unsigned:
            if has_na:
                for dt in (pd.UInt8Dtype(), pd.UInt16Dtype(), pd.UInt32Dtype(), pd.UInt64Dtype()):
                    if maxv <= np.iinfo(dt.numpy_dtype).max:
                        return dt
                return pd.UInt64Dtype()
            else:
                for dt in (np.uint8, np.uint16, np.uint32, np.uint64):
                    if maxv <= np.iinfo(dt).max:
                        return dt
                return np.uint64
        else:
            if has_na:
                for dt in (pd.Int8Dtype(), pd.Int16Dtype(), pd.Int32Dtype(), pd.Int64Dtype()):
                    if (minv >= np.iinfo(dt.numpy_dtype).min) and (maxv <= np.iinfo(dt.numpy_dtype).max):
                        return dt
                return pd.Int64Dtype()
            else:
                for dt in (np.int8, np.int16, np.int32, np.int64):
                    if (minv >= np.iinfo(dt).min) and (maxv <= np.iinfo(dt).max):
                        return dt
                return np.int64

    for col in out.columns:
        if col in exclude:
            continue
        s = out[col]
        dt = s.dtype

        if pd.api.types.is_bool_dtype(dt) or pd.api.types.is_datetime64_any_dtype(dt):
            continue

        if pd.api.types.is_integer_dtype(dt):
            minv = s.min(skipna=True)
            maxv = s.max(skipna=True)
            has_na = s.isna().any()
            unsigned = minv >= 0
            target = _choose_int_dtype(minv, maxv, has_na, unsigned)
            try:
                out[col] = s.astype(target)
            except Exception:
                out[col] = s.astype(pd.Int64Dtype())
            continue

        if pd.api.types.is_float_dtype(dt):
            s_non_na = s.dropna()
            has_na = s.hasnans
            is_integer_like = False
            if not s_non_na.empty:
                is_integer_like = np.all(np.mod(s_non_na, 1) == 0)

            if is_integer_like:
                minv = s_non_na.min()
                maxv = s_non_na.max()
                unsigned = minv >= 0
                target = _choose_int_dtype(minv, maxv, has_na, unsigned)
                try:
                    out[col] = s.astype(target)
                except Exception:
                    out[col] = s.astype(pd.Int64Dtype())
            else:
                try:
                    out[col] = s.astype(np.float32)
                except Exception:
                    pass

    end_mem = out.memory_usage(deep=True).sum() / 1024**2
    if verbose:
        pct = 0 if start_mem == 0 else 100 * (1 - end_mem / start_mem)
        print(f"Memory: {start_mem:.2f} MB -> {end_mem:.2f} MB ({pct:.1f}% reduction)")
    return out


def cache_save(name: str, df: pd.DataFrame, cache_dir: Path):
    if df is not None and len(df):
        path = cache_dir / f"{name}.parquet"
        df.to_parquet(path, index=True)
        print(f"[cache] Saved {name} -> {path.name}")


def cache_load(
    name: str, cache_dir: Path, force_reload: bool = False
) -> Optional[pd.DataFrame]:
    if force_reload:
        return None
    path = cache_dir / f"{name}.parquet"
    if path.exists():
        try:
            df = pd.read_parquet(path)
            print(f"[cache] Loaded {name} <- {path.name} | shape: {df.shape}")
            return df
        except Exception as e:
            print(f"[cache] Failed to load {name}: {e}")
    return None


def get_cache_key(data: Any, prefix: str) -> str:
    if isinstance(data, pd.DataFrame):
        key = f"{prefix}_{data.shape}_{data.columns.tolist()}"
    else:
        key = f"{prefix}_{str(data)}"
    return hashlib.md5(key.encode()).hexdigest()


def cache_eda_result(key: str, result: Any, cache_dir: Path) -> None:
    cache_path = cache_dir / f"{key}.pkl"
    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    print(f"[EDA Cache] Saved: {key[:8]}...")


def load_eda_cache(key: str, cache_dir: Path) -> Optional[Any]:
    cache_path = cache_dir / f"{key}.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            print(f"[EDA Cache] Loaded: {key[:8]}...")
            return pickle.load(f)
    return None


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as e:
        raise FileNotFoundError(f"Could not read {path.name}: {e}")


def load_home_credit(data_dir: Path, cfg: dict):
    id_col, target = cfg["id_col"], cfg["target"]

    app_train = safe_read_csv(data_dir / "application_train.csv")
    app_test = safe_read_csv(data_dir / "application_test.csv")
    bureau = safe_read_csv(data_dir / "bureau.csv")
    bb = safe_read_csv(data_dir / "bureau_balance.csv")
    prev = safe_read_csv(data_dir / "previous_application.csv")
    pos = safe_read_csv(data_dir / "POS_CASH_balance.csv")
    ins = safe_read_csv(data_dir / "installments_payments.csv")
    cc = safe_read_csv(data_dir / "credit_card_balance.csv")

    if target not in app_train.columns:
        raise ValueError(f"Target '{target}' not in application_train.csv")
    if id_col not in app_train.columns:
        raise ValueError(f"ID '{id_col}' not in application_train.csv")

    if "DAYS_EMPLOYED" in app_train.columns:
        app_train["DAYS_EMPLOYED"] = app_train["DAYS_EMPLOYED"].replace({365243: np.nan})
    if "DAYS_EMPLOYED" in app_test.columns:
        app_test["DAYS_EMPLOYED"] = app_test["DAYS_EMPLOYED"].replace({365243: np.nan})

    return app_train, app_test, bureau, bb, prev, pos, ins, cc


def infer_column_types(df: pd.DataFrame, id_col: str, target: Optional[str] = None):
    cols = [c for c in df.columns if c not in (id_col, target)]
    num_cols = []
    cat_cols = []
    date_cols = []

    for c in cols:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            date_cols.append(c)
        elif pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    if date_cols:
        print(f"Warning: Found {len(date_cols)} datetime columns: {date_cols[:5]}")
        print("Consider extracting temporal features before preprocessing")

    return num_cols, cat_cols


def prepare_catboost_data(X_train, X_valid, num_cols, cat_cols):
    X_tr = X_train.copy()
    X_va = X_valid.copy() if X_valid is not None else None

    if num_cols:
        med = X_tr[num_cols].median()
        X_tr[num_cols] = X_tr[num_cols].fillna(med)
        if X_va is not None:
            X_va[num_cols] = X_va[num_cols].fillna(med)

    for c in cat_cols:
        mode = X_tr[c].mode()
        mode_val = mode.iloc[0] if len(mode) else "missing"
        X_tr[c] = X_tr[c].astype("object").fillna(mode_val)
        if X_va is not None:
            X_va[c] = X_va[c].astype("object").fillna(mode_val)

    cat_indices = [X_tr.columns.get_loc(c) for c in cat_cols]
    return X_tr, X_va, cat_indices


def make_ohe(min_freq=None):
    base = OneHotEncoder()
    params = base.get_params()
    kwargs = {"handle_unknown": "ignore"}
    if "sparse_output" in params:
        kwargs["sparse_output"] = True
    else:
        kwargs["sparse"] = True
    if min_freq is not None and "min_frequency" in params:
        kwargs["min_frequency"] = float(min_freq)
    return OneHotEncoder(**kwargs)


def make_sparse_ohe(min_freq=None, max_cats=None):
    base = OneHotEncoder()
    params = base.get_params()
    kw = {"handle_unknown": "ignore"}
    if "sparse_output" in params:
        kw["sparse_output"] = True
    else:
        kw["sparse"] = True
    if min_freq is not None and "min_frequency" in params:
        kw["min_frequency"] = float(min_freq)
    if max_cats is not None and "max_categories" in params:
        kw["max_categories"] = int(max_cats)
    return OneHotEncoder(**kw)


def make_preprocessor(
    df: pd.DataFrame,
    id_col: str,
    target: Optional[str] = None,
    ohe_min_freq: Optional[float] = None,
    cfg: dict = None,
):
    num_cols, cat_cols = infer_column_types(df, id_col, target)
    threshold = cfg.get("high_cardinality_threshold", 100) if cfg else 100

    low_card = [c for c in cat_cols if df[c].nunique(dropna=False) <= threshold]
    high_card = [c for c in cat_cols if df[c].nunique(dropna=False) > threshold]

    print(f"\nCategorical split:")
    print(f" Low cardinality (<= {threshold}): {len(low_card)}")
    print(f" High cardinality (> {threshold}): {len(high_card)}")
    if high_card:
        print(f" High-card columns: {high_card[:10]}")

    transformers = []

    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))

    if low_card:
        low_cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", make_ohe(ohe_min_freq)),
        ])
        transformers.append(("low_cat", low_cat_pipe, low_card))

    if high_card:
        high_cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", TargetEncoder(cols=None, smoothing=1.0, min_samples_leaf=1)),
        ])
        transformers.append(("high_cat", high_cat_pipe, high_card))

    return ColumnTransformer(transformers), num_cols, cat_cols


def plot_feature_vs_target(
    df: pd.DataFrame,
    feature: str,
    target: str,
    bins: Optional[int] = None,
    max_unique: int = 15,
    bar_width: float = 0.8,
) -> None:
    if feature not in df.columns:
        return

    fig, ax1 = plt.subplots(figsize=(10, 6))

    if pd.api.types.is_numeric_dtype(df[feature]) and bins is not None:
        binned = pd.cut(df[feature].dropna(), bins=bins)
        stats = df.groupby(binned, observed=True).agg(count=(target, "count"), target_rate=(target, "mean")).reset_index()
        x = stats[feature].apply(lambda interval: interval.mid)
        xlabel = f"{feature} (binned)"
    else:
        if df[feature].nunique() > max_unique:
            return
        stats = df.groupby(feature, observed=True).agg(count=(target, "count"), target_rate=(target, "mean")).reset_index()
        x = range(len(stats))
        xlabel = feature
        ax1.set_xticks(x)
        ax1.set_xticklabels(stats[feature].values, rotation=45)

    ax1.bar(x, stats["count"], width=bar_width, color="skyblue", alpha=0.7, label="Count")
    ax1.set_ylabel("Count", color="skyblue")
    ax1.set_xlabel(xlabel)
    ax1.tick_params(axis="y", labelcolor="skyblue")

    ax2 = ax1.twinx()
    ax2.plot(x, stats["target_rate"], color="crimson", marker="o", linewidth=2, label="Target Rate")
    ax2.set_ylabel("Target Rate", color="crimson")
    ax2.set_ylim(0, max(stats["target_rate"]) * 1.1)
    ax2.tick_params(axis="y", labelcolor="crimson")

    plt.title(f"{xlabel} vs {target}")
    fig.tight_layout()
    plt.show()


def _coerce_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")[lambda v: np.isfinite(v)]


def _is_numeric_or_coercible(s: pd.Series, threshold: float = 0.9) -> bool:
    if pd.api.types.is_numeric_dtype(s):
        return True
    if s.dtype == "object":
        coerced = pd.to_numeric(s, errors="coerce")
        return (coerced.notna().sum() / max(1, len(coerced))) >= threshold
    return False


def _compute_eda(
    df: pd.DataFrame, target: str, id_col: str, sample_size: int = 50000
) -> Dict:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    df_sample = df.copy()
    if len(df_sample) > sample_size:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=sample_size, random_state=42)
        _, idx = next(splitter.split(df_sample, df_sample[target]))
        df_sample = df_sample.iloc[idx]
        print(f"Sampled {sample_size:,} rows stratified on target")

    result = {"__meta__": {"sample_size": len(df_sample)}}

    result["shape"] = tuple(df_sample.shape)
    result["dtypes"] = df_sample.dtypes.astype(str).value_counts().to_dict()
    result["memory_mb"] = float(df_sample.memory_usage(deep=True).sum() / 1024**2)

    td = df_sample[target].value_counts(normalize=True, dropna=False)
    result["target_distribution"] = td.astype(float).to_dict()
    result["target_imbalance_ratio"] = float(td.max() / td.min()) if td.min() > 0 else float("inf")

    demo_cols = ["CODE_GENDER", "NAME_EDUCATION_TYPE"]
    if any(col in df_sample.columns for col in demo_cols):
        try:
            available = [col for col in demo_cols if col in df_sample.columns]
            ci = default_rate_ci(df_sample, target, group_cols=available, alpha=0.05)
            result["demographic_ci"] = ci.head(15).to_dict()
        except Exception as e:
            print(f"[Demographic CI] Skipped: {e}")
            result["demographic_ci"] = {}
    else:
        result["demographic_ci"] = {}

    missing = df_sample.isnull().sum()
    pct = missing / len(df_sample) * 100
    missing_df = pd.DataFrame({"count": missing, "percent": pct})
    missing_df = missing_df[missing_df["count"] > 0].sort_values("percent", ascending=False)
    result["missing_data"] = {
        "count": missing_df["count"].astype(int).to_dict(),
        "percent": missing_df["percent"].astype(float).to_dict(),
    }

    result["duplicate_rows"] = int(df_sample.duplicated().sum())
    if id_col in df_sample.columns:
        result["duplicate_ids"] = int(df_sample[id_col].duplicated().sum())
    comp_cols = [c for c in df_sample.columns if c not in [id_col, target]]
    result["near_duplicate_rows"] = int(df_sample[comp_cols].duplicated().sum()) if comp_cols else 0

    num_cols = [col for col in comp_cols if _is_numeric_or_coercible(df_sample[col])][:50]
    outlier_stats = {}
    for col in num_cols:
        v = _coerce_numeric(df_sample[col])
        if v.empty:
            continue
        stats_entry = {}
        Q1, Q3 = np.nanquantile(v, [0.25, 0.75])
        IQR = Q3 - Q1
        bounds = (Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
        iqr_count = ((v < bounds[0]) | (v > bounds[1])).sum()
        stats_entry["iqr_count"] = int(iqr_count)
        stats_entry["iqr_percent"] = iqr_count / len(df_sample) * 100

        std = np.nanstd(v)
        mean = np.nanmean(v)
        z_score = ((v - mean) / std) if std > 0 else pd.Series(np.zeros(len(v)))
        z_count = (np.abs(z_score) > 3).sum()
        stats_entry["z_count"] = int(z_count)
        stats_entry["z_percent"] = z_count / len(v) * 100

        if stats_entry["iqr_count"] > 0 or stats_entry["z_count"] > 0:
            outlier_stats[col] = stats_entry

    result["outlier_stats"] = outlier_stats

    mi_cols = [col for col in comp_cols if _is_numeric_or_coercible(df_sample[col])][:100]
    if mi_cols:
        try:
            X_mi = df_sample[mi_cols].apply(pd.to_numeric, errors="coerce").fillna(-999)
            mi_scores = mutual_info_classif(X_mi, df_sample[target], discrete_features=False, random_state=42)
            result["mutual_info_scores"] = (
                pd.DataFrame({"feature": mi_cols, "mi_score": mi_scores})
                .sort_values("mi_score", ascending=False)
                .head(20)
                .to_dict(orient="records")
            )
        except Exception as e:
            print(f"[MI] Skipped: {e}")
            result["mutual_info_scores"] = []
    else:
        result["mutual_info_scores"] = []

    cat_cols = [c for c in df_sample.select_dtypes(include=["object", "category"]).columns if c != id_col]
    cat_imp = {}
    for col in cat_cols[:20]:
        if df_sample[col].nunique(dropna=False) > 100:
            continue
        try:
            crosstab = pd.crosstab(df_sample[col], df_sample[target])
            if crosstab.shape[0] < 2 or crosstab.shape[1] < 2:
                continue
            chi2 = stats.chi2_contingency(crosstab, correction=False)[0]
            total = crosstab.sum().sum()
            if total > 0:
                cat_imp[col] = float(np.sqrt(chi2 / total))
        except Exception:
            continue

    result["cat_importance"] = dict(sorted(cat_imp.items(), key=lambda x: x[1], reverse=True)[:10])
    return result


def _render_eda(df: pd.DataFrame, target: str, id_col: str, results: Dict):
    """Render EDA results using plots and printed summaries."""
    # --- Basic Stats ---
    print("\n" + "=" * 60)
    print("BASIC STATISTICS")
    print("=" * 60)
    print(f"Shape: {results.get('shape')}")
    print(f"Memory: {results.get('memory_mb', 0):.2f} MB")
    print(f"Dtypes: {results.get('dtypes')}")

    # --- Target Distribution ---
    print(f"\nTarget Distribution ({target}):")
    td = results.get("target_distribution", {})
    if td:
        td_series = pd.Series(td)
        print(td_series)
        print(f"Imbalance Ratio: {results.get('target_imbalance_ratio', np.nan):.2f}")
        td_series.plot(kind="bar", title="Target Distribution", ylabel="Proportion")
        plt.xticks(rotation=0)
        for i, v in enumerate(td_series.values):
            plt.text(i, v + 0.01, f"{v:.2%}", ha="center")
        plt.tight_layout()
        plt.show()

    # --- Demographic CI (improved: filter XNA + low-count groups) ---
    demo = results.get("demographic_ci", {})
    if demo:
        demo_df = pd.DataFrame(demo)

        # Build readable label
        def make_label(g):
            if isinstance(g, dict):
                return " | ".join([str(v).strip() for v in g.values()])
            return str(g).strip()

        demo_df["label"] = demo_df["group"].apply(make_label)

        # FILTER 1: Remove any group containing "XNA"
        demo_df = demo_df[~demo_df["label"].str.contains("XNA", case=False, na=False)]

        # FILTER 2: Remove groups with very few observations (< 30)
        demo_df = demo_df[demo_df["n"] >= 30]

        if demo_df.empty:
            print("No demographic groups after filtering XNA and low-count rows.")
        else:
            # Sort by default rate
            demo_df = demo_df.sort_values("rate", ascending=False).reset_index(drop=True)

            # Plot
            fig, ax = plt.subplots(figsize=(10, max(6, len(demo_df) * 0.35)))
            y_pos = np.arange(len(demo_df))

            err_low = demo_df["rate"] - demo_df["ci_low"]
            err_high = demo_df["ci_high"] - demo_df["rate"]

            ax.barh(
                y_pos,
                demo_df["rate"],
                xerr=[err_low, err_high],
                capsize=4,
                color="#4c72b0",
                edgecolor="black",
                linewidth=0.8,
            )

            # Overall rate line
            overall = df[target].mean()
            ax.axvline(overall, color="crimson", linestyle="--", linewidth=1.2,
                       label=f"Overall rate = {overall:.1%}")

            ax.set_yticks(y_pos)
            ax.set_yticklabels(demo_df["label"])
            ax.set_xlabel("Default Rate")
            ax.set_title("Demographic Default Rates (95% CI) – XNA & low-n filtered")
            ax.legend()

            plt.subplots_adjust(left=0.35)
            plt.setp(ax.get_yticklabels(), fontsize=9)
            plt.tight_layout()
            plt.show()

            # Print table
            print(
                demo_df[["label", "n", "rate", "ci_low", "ci_high"]]
                .rename(columns={
                    "rate": "rate (%)",
                    "ci_low": "CI low",
                    "ci_high": "CI high"
                })
                .assign(**{
                    "rate (%)": lambda x: (x["rate (%)"] * 100).round(2),
                    "CI low": lambda x: (x["CI low"] * 100).round(2),
                    "CI high": lambda x: (x["CI high"] * 100).round(2),
                })
            )
    else:
        print("No demographic CI available.")

    # --- Missing Data ---
    print("\n" + "=" * 60)
    print("MISSING DATA ANALYSIS")
    print("=" * 60)
    md = results.get("missing_data", {})
    if md.get("count"):
        mdf = pd.DataFrame(md).sort_values("percent", ascending=False)
        print(f"Columns with missing data: {len(mdf)}")
        print(mdf.head(10))
        plt.figure(figsize=(12, 6))
        mdf.head(20).plot.barh(y="percent", legend=False)
        plt.title("Top 20 Features by Missing %")
        plt.xlabel("% Missing")
        plt.tight_layout()
        plt.show()

    # --- Duplicates ---
    print("\n" + "=" * 60)
    print("DUPLICATE ANALYSIS")
    print("=" * 60)
    print(f"Duplicate rows: {results.get('duplicate_rows', 0):,}")
    if "duplicate_ids" in results:
        print(f"Duplicate IDs: {results['duplicate_ids']:,}")
    print(f"Near-duplicate rows: {results.get('near_duplicate_rows', 0):,}")

    # --- Outliers ---
    print("\n" + "=" * 60)
    print("OUTLIER ANALYSIS")
    print("=" * 60)
    out = results.get("outlier_stats", {})
    if out:
        odf = pd.DataFrame(out).T.sort_values("iqr_percent", ascending=False)
        print(odf[["iqr_count", "iqr_percent"]].head(10))
        fig, axs = plt.subplots(2, 5, figsize=(18, 8))
        axs = axs.flatten()
        for i, col in enumerate(odf.head(10).index):
            if col in df.columns:
                axs[i].boxplot(df[col].dropna())
                axs[i].set_title(
                    f"{col}\n({odf.loc[col, 'iqr_percent']:.1f}% outliers)"
                )
        plt.suptitle("Top Outlier Features (IQR Method)", fontsize=14)
        plt.tight_layout()
        plt.show()

    # --- Mutual Information ---
    mi = results.get("mutual_info_scores", [])
    if mi:
        midf = pd.DataFrame(mi).sort_values("mi_score", ascending=False)
        print(midf.head(10))
        top = midf.head(6)["feature"].tolist()
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        axs = axs.flatten()
        for i, col in enumerate(top):
            for val in [0, 1]:
                subset = df[df[target] == val][col].dropna()
                axs[i].hist(
                    subset, bins=30, alpha=0.5, label=f"{target}={val}", density=True
                )
            axs[i].set_title(f"{col}")
            axs[i].legend()
        plt.suptitle("Top Features by Mutual Info", fontsize=14)
        plt.tight_layout()
        plt.show()

    # --- Categorical Association ---
    cat = results.get("cat_importance", {})
    if cat:
        cat_df = pd.DataFrame.from_dict(cat, orient="index", columns=["importance"])
        print(cat_df.sort_values("importance", ascending=False).head(10))
        for col in cat_df.head(4).index:
            if col in df.columns:
                pd.crosstab(df[col], df[target], normalize="index").plot(
                    kind="bar", stacked=True
                )
                plt.title(f"{col} vs {target}")
                plt.ylabel("Proportion")
                plt.tight_layout()
                plt.show()

def comprehensive_eda(
    df: pd.DataFrame,
    target: str,
    id_col: str,
    sample_size: int = 50000,
    cache: bool = True,
    cache_dir: Path | None = None,
    render: bool = True,
    force_recompute: bool = False,
) -> Dict:
    if cache_dir is None:
        cache_dir = Path("./artifacts/eda_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_key = get_cache_key(df, f"eda_{target}")

    results = None
    if cache and not force_recompute:
        cached = load_eda_cache(cache_key, cache_dir)
        if cached is not None:
            print("Using cached EDA results")
            results = cached

    if results is None:
        results = _compute_eda(df, target, id_col, sample_size=sample_size)
        if cache:
            cache_eda_result(cache_key, results, cache_dir)

    if render:
        _render_eda(df, target, id_col, results)

    return results


def render_side_table_eda(results: Dict[str, Dict], id_col: str, target: str):
    for name, res in results.items():
        print("\n" + "=" * 80)
        print(f"SIDE TABLE: {name.upper()}")
        print("=" * 80)

        meta = res.get("__meta__", {})
        n_rows = meta.get("n_rows", "?")
        n_ids = meta.get("n_ids", "?")
        rows_per_id = meta.get("rows_per_id", 0)

        print(f"Rows: {f'{n_rows:,}' if isinstance(n_rows, (int, float)) else n_rows}")
        print(f"Unique {id_col}: {f'{n_ids:,}' if isinstance(n_ids, (int, float)) else n_ids}")
        print(f"Avg rows per ID: {rows_per_id:.2f}")

        join_stats = res.get("join_coverage", {})
        if join_stats:
            print(f"\nJoin coverage:")
            for k, v in join_stats.items():
                print(f"  {k}: {v:.2%}")

        agg_plot = res.get("default_by_bin", None)
        if isinstance(agg_plot, dict):
            df_bin = pd.DataFrame(agg_plot)
            if not df_bin.empty and all(col in df_bin for col in ["bin", "rate", "ci_low", "ci_high"]):
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.errorbar(df_bin["bin"], df_bin["rate"], yerr=[df_bin["rate"] - df_bin["ci_low"], df_bin["ci_high"] - df_bin["rate"]], fmt="o-", capsize=4, color="tab:blue")
                ax.set_title(f"{name}: Default Rate by Aggregated Feature Bin")
                ax.set_ylabel("Default Rate")
                ax.set_xlabel("Aggregation Bin")
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.show()

        outliers = res.get("outlier_counts", {})
        if outliers:
            df_out = pd.DataFrame(outliers).T.sort_values("z_outlier_pct", ascending=False)
            print("\nOutlier summary (top by z-score %):")
            print(df_out[["iqr_outlier_pct", "z_outlier_pct"]].head(10))


def side_table_eda(
    tables: Dict[str, pd.DataFrame],
    main_table: pd.DataFrame,
    id_col: str,
    target_col: str,
    cache: bool = True,
    cache_dir: Path | None = None,
) -> Dict:
    if cache_dir is None:
        cache_dir = Path("./artifacts/eda_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)

    cache_key_payload = {
        "version": "eda_side_v2",
        "main_shape": tuple(main_table.shape),
        "id_col": id_col,
        "target_col": target_col,
        "shapes": {k: tuple(v.shape) for k, v in tables.items()},
    }
    cache_key = get_cache_key(cache_key_payload, "eda_side")

    if cache:
        cached = load_eda_cache(cache_key, cache_dir)
        if cached is not None:
            print("Using cached side table EDA results")
            return cached

    results: Dict[str, Dict] = {}

    print("\n" + "=" * 60)
    print("SIDE TABLES ANALYSIS")
    print("=" * 60)

    for table_name, table_df in tables.items():
        print(f"\n--- {table_name.upper()} ---")
        table_results: Dict[str, Any] = {}

        table_results["shape"] = tuple(table_df.shape)
        table_results["memory_mb"] = float(table_df.memory_usage(deep=True).sum() / 1024**2)
        print(f"Shape: {table_results['shape']}")
        print(f"Memory: {table_results['memory_mb']:.2f} MB")

        if table_name == "bureau_balance":
            if "SK_ID_BUREAU" in table_df.columns:
                unique_bureau_ids = int(table_df["SK_ID_BUREAU"].nunique())
                table_results["unique_bureau_ids"] = unique_bureau_ids
                rows_per_bureau_id = len(table_df) / max(unique_bureau_ids, 1)
                table_results["rows_per_bureau_id"] = float(rows_per_bureau_id)
                print(f"Unique SK_ID_BUREAU: {unique_bureau_ids:,}")
                print(f"Avg rows per bureau ID: {rows_per_bureau_id:.2f}")

                if "bureau" in tables:
                    bureau_df = tables["bureau"]
                    main_ids = set(main_table[id_col].unique())
                    bureau_with_main = bureau_df[bureau_df[id_col].isin(main_ids)]
                    bureau_ids_with_main = set(bureau_with_main["SK_ID_BUREAU"].unique())
                    bb_bureau_ids = set(table_df["SK_ID_BUREAU"].unique())

                    bureau_coverage = len(bureau_ids_with_main & bb_bureau_ids) / max(len(bureau_ids_with_main), 1)
                    table_results["bureau_coverage"] = float(bureau_coverage)
                    print(f"Bureau records with balance history: {bureau_coverage:.1%}")

                    customers_with_bb = bureau_with_main[bureau_with_main["SK_ID_BUREAU"].isin(bb_bureau_ids)][id_col].nunique()
                    indirect_coverage = customers_with_bb / max(len(main_ids), 1)
                    table_results["main_table_coverage"] = float(indirect_coverage)
                    print(f"Main table indirect coverage: {indirect_coverage:.1%}")
                else:
                    table_results["main_table_coverage"] = 0.0
                    print("Cannot calculate coverage - bureau table not provided")
            else:
                table_results["main_table_coverage"] = 0.0
                print("Warning: No SK_ID_BUREAU column found in bureau_balance")
        elif id_col in table_df.columns:
            unique_ids = int(table_df[id_col].nunique())
            table_results["unique_ids"] = unique_ids
            rpi = len(table_df) / max(unique_ids, 1)
            table_results["rows_per_id"] = float(rpi)
            print(f"Unique {id_col}: {unique_ids:,}")
            print(f"Avg rows per ID: {rpi:.2f}")

            main_ids = set(main_table[id_col].unique())
            table_ids = set(table_df[id_col].unique())
            coverage = len(main_ids & table_ids) / max(len(main_ids), 1)
            table_results["main_table_coverage"] = float(coverage)
            print(f"Main table coverage: {coverage:.1%}")
        else:
            print(f"Warning: No {id_col} column found")
            table_results["main_table_coverage"] = 0.0

        if len(table_df) > 0:
            missing_pct = (table_df.isnull().sum() / len(table_df)) * 100
            high_missing = missing_pct[missing_pct > 50]
            table_results["high_missing_cols"] = {k: float(v) for k, v in high_missing.to_dict().items()}
            table_results["avg_missing_pct"] = float(missing_pct.mean())
            if len(high_missing) > 0:
                print(f"Columns with >50% missing: {len(high_missing)}")
                print(f"  Examples: {list(high_missing.head(5).index)}")
            print(f"Average missing %: {missing_pct.mean():.1f}%")
        else:
            table_results["high_missing_cols"] = {}
            table_results["avg_missing_pct"] = 0.0
            print("Average missing %: 0.0% (empty table)")

        duplicates = int(table_df.duplicated().sum())
        table_results["duplicate_rows"] = duplicates
        if duplicates > 0:
            pct_dup = duplicates / max(len(table_df), 1) * 100
            print(f"Duplicate rows: {duplicates:,} ({pct_dup:.2f}%)")

        if table_name == "bureau_balance" and "SK_ID_BUREAU" in table_df.columns and "MONTHS_BALANCE" in table_df.columns:
            dup_keys = int(table_df.duplicated(subset=["SK_ID_BUREAU", "MONTHS_BALANCE"]).sum())
            if dup_keys > 0:
                print(f"Duplicate (bureau_id, month) pairs: {dup_keys:,}")
            table_results["duplicate_keys"] = dup_keys
        elif id_col in table_df.columns and "SK_ID_PREV" in table_df.columns:
            dup_keys = int(table_df.duplicated(subset=[id_col, "SK_ID_PREV"]).sum())
            if dup_keys > 0:
                print(f"Duplicate (curr_id, prev_id) pairs: {dup_keys:,}")
            table_results["duplicate_keys"] = dup_keys

        date_cols = table_df.select_dtypes(include=["datetime64"]).columns.tolist()
        days_cols = [c for c in table_df.columns if "DAYS" in c.upper() or "DATE" in c.upper()]
        months_cols = [c for c in table_df.columns if "MONTH" in c.upper()]
        table_results["temporal_columns"] = date_cols + days_cols + months_cols

        if date_cols or days_cols or months_cols:
            print(f"Temporal columns found: {len(date_cols + days_cols + months_cols)}")
            for col in ["MONTHS_BALANCE", "DAYS_DECISION", "DAYS_CREDIT"]:
                if col in table_df.columns:
                    col_min = table_df[col].min()
                    col_max = table_df[col].max()
                    print(f"  {col} range: [{col_min}, {col_max}]")

        num_cols = table_df.select_dtypes(include=[np.number]).columns[:10]
        if len(num_cols) > 0:
            stats_df = table_df[num_cols].describe()
            table_results["numeric_summary"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in stats_df.to_dict().items()}
        else:
            table_results["numeric_summary"] = {}

        if "SK_ID_PREV" in table_df.columns and id_col in table_df.columns and len(table_df) > 0:
            grp = table_df.groupby(id_col)["SK_ID_PREV"].nunique()
            table_results["avg_prev_per_curr"] = float(grp.mean())
            table_results["max_prev_per_curr"] = int(grp.max())
            print(f"Avg previous applications per customer: {grp.mean():.1f}")
            print(f"Max previous applications per customer: {grp.max()}")

        n_rows = int(table_results["shape"][0])
        n_ids = int(table_results.get("unique_ids", table_results.get("unique_bureau_ids", 0)))
        rows_per_id = float(table_results.get("rows_per_id", table_results.get("rows_per_bureau_id", 0.0)))
        table_results["__meta__"] = {"n_rows": n_rows, "n_ids": n_ids, "rows_per_id": rows_per_id}

        results[table_name] = table_results

    print("\n" + "=" * 60)
    print("SIDE TABLES SUMMARY DASHBOARD")
    print("=" * 60)

    summary_data = []
    for name, res in results.items():
        summary_data.append({
            "Table": name,
            "Rows": int(res["shape"][0]),
            "Cols": int(res["shape"][1]),
            "Memory (MB)": round(float(res["memory_mb"]), 1),
            "Coverage %": round(float(res.get("main_table_coverage", 0.0)) * 100, 1),
            "Avg Missing %": round(float(res.get("avg_missing_pct", 0.0)), 1),
            "Duplicates": int(res.get("duplicate_rows", 0)),
        })

    summary_df = pd.DataFrame(summary_data)
    print(summary_df)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    ax = axes[0, 0]
    ax.bar(summary_df["Table"], summary_df["Rows"])
    ax.set_ylabel("Number of Rows (log scale)")
    ax.set_yscale("log")
    ax.set_title("Table Sizes")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    ax = axes[0, 1]
    ax.bar(summary_df["Table"], summary_df["Memory (MB)"], color="orange")
    ax.set_ylabel("Memory (MB)")
    ax.set_title("Memory Usage")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    ax = axes[0, 2]
    bars = ax.bar(summary_df["Table"], summary_df["Coverage %"], color="green")
    for i, bar in enumerate(bars):
        coverage = summary_df.iloc[i]["Coverage %"]
        if coverage < 30:
            bar.set_color("red")
        elif coverage < 70:
            bar.set_color("yellow")
    ax.set_ylabel("Coverage %")
    ax.set_title("Main Table Coverage")
    ax.axhline(y=50, color="r", linestyle="--", alpha=0.5)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    ax = axes[1, 0]
    ax.bar(summary_df["Table"], summary_df["Duplicates"], color="red")
    ax.set_ylabel("Duplicate Rows")
    ax.set_title("Data Quality Issues")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    ax = axes[1, 1]
    ax.bar(summary_df["Table"], summary_df["Avg Missing %"], color="purple")
    ax.set_ylabel("Average Missing %")
    ax.set_title("Missing Data")
    ax.axhline(y=10, color="orange", linestyle="--", alpha=0.5, label="10% threshold")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    ax = axes[1, 2]
    rows_per_id_vals = []
    labels = []
    for name, res in results.items():
        if "rows_per_id" in res:
            rows_per_id_vals.append(float(res["rows_per_id"]))
            labels.append(name)
        elif "rows_per_bureau_id" in res:
            rows_per_id_vals.append(float(res["rows_per_bureau_id"]))
            labels.append(f"{name}\n(per bureau)")
    if rows_per_id_vals:
        ax.bar(labels, rows_per_id_vals, color="teal")
        ax.set_ylabel("Avg Rows per ID")
        ax.set_title("Data Granularity")
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    else:
        ax.text(0.5, 0.5, "No granularity data", ha="center", va="center")

    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 60)
    print("RELATIONSHIP SUMMARY")
    print("=" * 60)
    print("Direct relationships (have SK_ID_CURR):")
    for name, res in results.items():
        if "unique_ids" in res:
            print(f"  - {name}: {res.get('main_table_coverage', 0.0) * 100:.1f}% coverage")

    print("\nIndirect relationships:")
    if "bureau_balance" in results:
        print(f"  - bureau_balance → bureau → main: {results['bureau_balance'].get('main_table_coverage', 0.0) * 100:.1f}% coverage")

    if cache:
        cache_eda_result(cache_key, results, cache_dir)

    return results