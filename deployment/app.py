# app.py
"""
Credit Risk API:
- Loads feature store at startup
- Avoids double-preprocessing for models that already include a preprocessor (even if wrapped)
- Aligns feature store to raw inputs from either saved PREPROCESSOR or the preprocessor inside MAIN_MODEL
- Robust simple-model feature discovery
- Per-model thresholds with sensible defaults (MAIN=0.65, SIMPLE=0.14)
- Dynamic risk bands computed against the threshold actually used
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import os, json, logging, traceback
import cloudpickle
from google.cloud import storage
from pathlib import Path

# =================== Logging ===================
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("credit-risk-api")

# =================== Config ===================
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "1000"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/deployment"))

# Feature store
BUCKET_NAME = os.getenv("BUCKET_NAME", "credit-risk-api-472608-artifacts")
GCS_FEATURES_PATH = os.getenv("GCS_FEATURES_PATH", "features.parquet")
LOCAL_FEATURES_PATH = Path("/tmp/features.parquet")
FEATURE_STORE_TIMEOUT = float(os.getenv("FEATURE_STORE_TIMEOUT", "60"))

# Schema
ID_COL = os.getenv("ID_COL", "SK_ID_CURR")
TARGET_COL = os.getenv("TARGET", "TARGET")

# =================== App ===================
app = FastAPI(title="Credit Risk Prediction API", version="6.4-wrapper-aware-thresholds")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

# =================== Schemas ===================
class BulkRequest(BaseModel):
    applications: List[Dict[str, Any]] = Field(..., max_items=MAX_BATCH_SIZE)

class PredictionResponse(BaseModel):
    default_probability: float = Field(..., ge=0, le=1)
    risk_level: str
    decision: str
    threshold_used: float
    features_used: int
    feature_source: str
    model_used: str

class BulkReply(BaseModel):
    results: List[PredictionResponse]

# =================== Global State ===================
MAIN_MODEL = None           # Full feature model (pipeline or bare estimator)
SIMPLE_MODEL = None         # Application-only model (pipeline)
PREPROCESSOR = None         # For bare MAIN_MODEL
FEATURE_STORE = None        # Pre-loaded raw feature matrix
SIMPLE_FEATURES: List[str] = []  # Expected raw features for the simple model
STARTUP_ERRORS: Dict[str, str] = {}

# Per-model thresholds (init from env fallbacks first)
THRESHOLD_MAIN = float(os.getenv("DECISION_THRESHOLD_MAIN",
                        os.getenv("DECISION_THRESHOLD", "0.65")))
THRESHOLD_SIMPLE = float(os.getenv("DECISION_THRESHOLD_SIMPLE",
                          os.getenv("DECISION_THRESHOLD", "0.14")))

# =================== Utilities ===================
def _download_from_gcs(bucket: str, blob_path: str, local_path: Path, timeout: float = 60) -> bool:
    try:
        if local_path.exists():
            logger.info(f"Using existing {local_path}")
            return True
        local_path.parent.mkdir(parents=True, exist_ok=True)
        client = storage.Client()
        bucket_obj = client.bucket(bucket)
        blob = bucket_obj.blob(blob_path)
        logger.info(f"Downloading gs://{bucket}/{blob_path} -> {local_path}")
        blob.download_to_filename(str(local_path), timeout=timeout)
        logger.info(f"Download complete: {local_path.stat().st_size / 1024 / 1024:.2f} MB")
        return True
    except Exception as e:
        logger.error(f"GCS download failed: {e}")
        return False

def _find_latest_file(pattern: str, exclude_patterns: List[str] = None) -> Optional[Path]:
    files = list(MODEL_DIR.glob(pattern))
    if exclude_patterns:
        files = [f for f in files if not any(ex in f.name for ex in exclude_patterns)]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None

def _load_pickle(path: Path, label: str) -> Optional[Any]:
    try:
        with open(path, "rb") as f:
            obj = cloudpickle.load(f)
        logger.info(f"Loaded {label}: {path.name}")
        return obj
    except Exception as e:
        logger.error(f"Failed to load {label} from {path.name}: {e}")
        return None

def _safe_predict_proba(model, X) -> np.ndarray:
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            if isinstance(proba, np.ndarray) and proba.ndim == 2:
                return proba[:, 1]
            return np.asarray(proba, dtype=float)
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
            scores = np.clip(scores, -500, 500)
            return 1.0 / (1.0 + np.exp(-scores))
        if hasattr(model, "predict"):
            pred = model.predict(X)
            return np.clip(pred, 0, 1).astype(float)
        raise ValueError("Model has no usable prediction method")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise

def _align_features(df: pd.DataFrame, expected: List[str]) -> pd.DataFrame:
    if not expected:
        return df
    aligned = df.copy()
    for col in expected:
        if col not in aligned.columns:
            aligned[col] = np.nan
    return aligned[expected]

# ---- Dynamic risk bands, relative to threshold used ----
def _risk_level(prob: float, thr: float) -> str:
    """
    Bands scale with the decision threshold:
      < 0.50*thr → Very Low
      < 0.80*thr → Low
      < 1.00*thr → Medium
      < 1.20*thr → High
      else       → Very High
    """
    if prob < 0.50 * thr: return "Very Low"
    if prob < 0.80 * thr: return "Low"
    if prob < 1.00 * thr: return "Medium"
    if prob < 1.20 * thr: return "High"
    return "Very High"

# -------- Wrapper-aware helpers --------
def _model_has_preprocessor(model) -> bool:
    """Return True if the model or wrapped estimator contains a Pipeline
    with a preprocessor/ColumnTransformer step (named 'pre'|'preprocessor'|'prep')."""
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer

        queue = [model]
        seen = set()
        while queue:
            cur = queue.pop(0)
            oid = id(cur)
            if oid in seen:
                continue
            seen.add(oid)

            if isinstance(cur, Pipeline):
                for name, step in cur.named_steps.items():
                    if name in ("pre", "preprocessor", "prep"):
                        return True
                    if isinstance(step, ColumnTransformer):
                        return True

            for attr in (
                "estimator", "base_estimator", "best_estimator_", "final_estimator",
                "estimator_", "classifier", "clf", "model"
            ):
                if hasattr(cur, attr):
                    queue.append(getattr(cur, attr))
            for attr in ("estimators", "estimators_"):
                if hasattr(cur, attr):
                    ests = getattr(cur, attr)
                    if isinstance(ests, (list, tuple)):
                        for e in ests:
                            if isinstance(e, (list, tuple)) and len(e) == 2:
                                e = e[1]
                            queue.append(e)
    except Exception:
        pass
    return False

def _discover_raw_feature_names_from_model(model) -> Optional[List[str]]:
    """Find a Pipeline preprocessor inside wrappers and return its feature_names_in_."""
    try:
        from sklearn.pipeline import Pipeline

        queue = [model]
        seen = set()
        while queue:
            cur = queue.pop(0)
            oid = id(cur)
            if oid in seen:
                continue
            seen.add(oid)

            if isinstance(cur, Pipeline):
                for name in ("pre", "preprocessor", "prep"):
                    if name in cur.named_steps:
                        step = cur.named_steps[name]
                        raw = getattr(step, "feature_names_in_", None)
                        if raw is not None:
                            return list(raw)

            for attr in (
                "estimator", "base_estimator", "best_estimator_", "final_estimator",
                "estimator_", "classifier", "clf", "model"
            ):
                if hasattr(cur, attr):
                    queue.append(getattr(cur, attr))
            for attr in ("estimators", "estimators_"):
                if hasattr(cur, attr):
                    ests = getattr(cur, attr)
                    if isinstance(ests, (list, tuple)):
                        for e in ests:
                            if isinstance(e, (list, tuple)) and len(e) == 2:
                                e = e[1]
                            queue.append(e)
    except Exception:
        pass
    return None

# ===== Thresholds from artifacts =====
def _find_latest_json(pattern: str) -> Optional[Path]:
    p = _find_latest_file(pattern)
    return p if (p and p.suffix.lower() == ".json") else None

_api_cfg_path = _find_latest_json("api_config_*.json")
if _api_cfg_path:
    try:
        with open(_api_cfg_path) as f:
            _api_cfg = json.load(f)
        t_main = _api_cfg.get("threshold")
        if isinstance(t_main, (int, float)):
            THRESHOLD_MAIN = float(t_main)
            logger.info(f"Main threshold from {_api_cfg_path.name}: {THRESHOLD_MAIN:.3f}")
        else:
            logger.warning(f"No numeric 'threshold' in {_api_cfg_path.name}; keeping {THRESHOLD_MAIN:.3f}")
    except Exception as e:
        logger.error(f"Failed to read {_api_cfg_path.name}: {e}")

_simple_cfg_path = _find_latest_json("simple_config_*.json")
if _simple_cfg_path:
    try:
        with open(_simple_cfg_path) as f:
            _simple_cfg = json.load(f)
        t_simple = _simple_cfg.get("threshold_default")
        if not isinstance(t_simple, (int, float)):
            t_simple = _simple_cfg.get("performance", {}).get("threshold_best")
        if isinstance(t_simple, (int, float)):
            THRESHOLD_SIMPLE = float(t_simple)
            logger.info(f"Simple threshold from {_simple_cfg_path.name}: {THRESHOLD_SIMPLE:.3f}")
        else:
            logger.warning(f"No numeric simple threshold in {_simple_cfg_path.name}; keeping {THRESHOLD_SIMPLE:.3f}")
    except Exception as e:
        logger.error(f"Failed to read {_simple_cfg_path.name}: {e}")

logger.info(f"Resolved thresholds → MAIN={THRESHOLD_MAIN:.3f}, SIMPLE={THRESHOLD_SIMPLE:.3f}")

# =================== Startup ===================
@app.on_event("startup")
async def startup():
    global MAIN_MODEL, SIMPLE_MODEL, PREPROCESSOR, FEATURE_STORE, SIMPLE_FEATURES, STARTUP_ERRORS

    logger.info("=" * 60)
    logger.info("STARTUP: Loading models and feature store")
    logger.info("=" * 60)

    # 1) Main model
    try:
        main_path = _find_latest_file("credit_risk_model_*.pkl", exclude_patterns=["simple"])
        if not main_path:
            main_path = _find_latest_file("*model*.pkl", exclude_patterns=["simple", "preprocessor"])
        if main_path:
            MAIN_MODEL = _load_pickle(main_path, "main model")
            if MAIN_MODEL is None:
                raise ValueError("Main model loaded as None")
        else:
            raise FileNotFoundError("No main model found")
    except Exception as e:
        STARTUP_ERRORS["main_model"] = str(e)
        logger.error(f"Main model load failed: {e}")

    # 2) Preprocessor (for bare main model)
    try:
        prep_path = _find_latest_file("preprocessor_*.pkl")
        if prep_path:
            PREPROCESSOR = _load_pickle(prep_path, "preprocessor")
    except Exception as e:
        STARTUP_ERRORS["preprocessor"] = str(e)
        logger.warning(f"Preprocessor load failed (non-fatal): {e}")

    # 3) Simple model + discover its feature list
    try:
        simple_path = _find_latest_file("simple_model_*.pkl")
        if simple_path:
            SIMPLE_MODEL = _load_pickle(simple_path, "simple model")
            if SIMPLE_MODEL and hasattr(SIMPLE_MODEL, "named_steps"):
                cols = []
                for _, step in SIMPLE_MODEL.named_steps.items():
                    if hasattr(step, "transformers_"):
                        for _, _, selector in step.transformers_:
                            if isinstance(selector, (list, tuple)):
                                cols.extend(selector)
                if cols:
                    SIMPLE_FEATURES = cols
                    logger.info(f"Simple model expects {len(SIMPLE_FEATURES)} features")
            if not SIMPLE_FEATURES:
                cfg_path = _find_latest_file("simple_config_*.json")
                if cfg_path:
                    with open(cfg_path) as f:
                        js = json.load(f)
                    SIMPLE_FEATURES = list(js.get("features", {}).get("all", []))
                    if SIMPLE_FEATURES:
                        logger.info(f"Loaded {len(SIMPLE_FEATURES)} simple features from {cfg_path.name}")
    except Exception as e:
        STARTUP_ERRORS["simple_model"] = str(e)
        logger.warning(f"Simple model load failed (non-fatal): {e}")

    # 4) Feature store (raw)
    try:
        if BUCKET_NAME and GCS_FEATURES_PATH:
            logger.info("Loading feature store...")
            if not LOCAL_FEATURES_PATH.exists():
                ok = _download_from_gcs(BUCKET_NAME, GCS_FEATURES_PATH, LOCAL_FEATURES_PATH, timeout=FEATURE_STORE_TIMEOUT)
                if not ok:
                    raise RuntimeError("Feature store download failed")
            FEATURE_STORE = pd.read_parquet(LOCAL_FEATURES_PATH)
            logger.info(f"Feature store loaded: {FEATURE_STORE.shape}")

            # Index to ID
            if ID_COL in FEATURE_STORE.columns:
                FEATURE_STORE = FEATURE_STORE.set_index(ID_COL)
            elif FEATURE_STORE.index.name != ID_COL:
                logger.warning(f"Feature store missing {ID_COL}, using existing index")

            # Drop target
            if TARGET_COL in FEATURE_STORE.columns:
                FEATURE_STORE = FEATURE_STORE.drop(columns=[TARGET_COL])

            # Normalize index dtype
            try:
                FEATURE_STORE.index = pd.to_numeric(FEATURE_STORE.index, errors="raise").astype("int64")
                logger.info("Feature store index: int64")
            except Exception:
                FEATURE_STORE.index = FEATURE_STORE.index.astype(str)
                logger.info("Feature store index: str")

            # Align to raw inputs expected by either PREPROCESSOR or the model-embedded preprocessor
            try:
                raw_cols = None
                if PREPROCESSOR is not None and hasattr(PREPROCESSOR, "feature_names_in_"):
                    raw_cols = list(PREPROCESSOR.feature_names_in_)
                else:
                    raw_cols = _discover_raw_feature_names_from_model(MAIN_MODEL)

                if raw_cols:
                    for c in raw_cols:
                        if c not in FEATURE_STORE.columns:
                            FEATURE_STORE[c] = np.nan
                    FEATURE_STORE = FEATURE_STORE[raw_cols]
                    logger.info(f"Aligned feature store to preprocessor inputs: {FEATURE_STORE.shape[1]} columns")
                else:
                    logger.info("No explicit raw feature list found; using feature store as-is.")
            except Exception as e:
                logger.warning(f"Could not align feature store: {e}")

            logger.info(f"Feature store ready: {len(FEATURE_STORE)} rows, {FEATURE_STORE.shape[1]} columns")
        else:
            logger.warning("Feature store disabled (no bucket/path configured)")
    except Exception as e:
        STARTUP_ERRORS["feature_store"] = str(e)
        logger.error(f"Feature store load failed: {e}")
        logger.error(traceback.format_exc())

    # 5) Summary
    logger.info("=" * 60)
    logger.info("STARTUP COMPLETE")
    logger.info(f"Main model: {'✓' if MAIN_MODEL else '✗'}")
    logger.info(f"Simple model: {'✓' if SIMPLE_MODEL else '✗'}")
    logger.info(f"Preprocessor: {'✓' if PREPROCESSOR else '✗'}")
    logger.info(f"Feature store: {'✓' if FEATURE_STORE is not None else '✗'}")
    logger.info(f"Thresholds → MAIN={THRESHOLD_MAIN:.3f}, SIMPLE={THRESHOLD_SIMPLE:.3f}")
    if STARTUP_ERRORS:
        logger.warning(f"Startup errors: {list(STARTUP_ERRORS.keys())}")
    logger.info("=" * 60)

# =================== Prediction Logic ===================
def _predict_one(application: Dict[str, Any]) -> Dict[str, Any]:
    app_id = application.get(ID_COL)

    # Lookup in feature store (raw row)
    store_row = None
    if FEATURE_STORE is not None and app_id is not None:
        try:
            lookup_id = int(float(app_id)) if FEATURE_STORE.index.dtype == "int64" else str(app_id)
            if lookup_id in FEATURE_STORE.index:
                store_row = FEATURE_STORE.loc[lookup_id]
        except Exception as e:
            logger.warning(f"Feature store lookup failed for {app_id}: {e}")

    if store_row is not None:
        # ===== MAIN MODEL PATH =====
        if MAIN_MODEL is None:
            raise HTTPException(status_code=503, detail="Main model not loaded")

        # Merge overrides, but skip empty (None/NaN) values
        features = store_row.to_dict()
        for k, v in application.items():
            if k == ID_COL:
                continue
            if k in features:
                if v is None:
                    continue
                try:
                    if isinstance(v, float) and np.isnan(v):
                        continue
                except Exception:
                    pass
                features[k] = v

        df_raw = pd.DataFrame([features])

        # Decide whether to transform here (avoid double-preprocess)
        try:
            if _model_has_preprocessor(MAIN_MODEL):
                X = df_raw  # pipeline will handle preprocessing
            elif PREPROCESSOR is not None:
                X = PREPROCESSOR.transform(df_raw)
            else:
                X = df_raw
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise HTTPException(status_code=500, detail=f"Feature preprocessing failed: {str(e)}")

        try:
            prob = float(_safe_predict_proba(MAIN_MODEL, X)[0])
        except Exception as e:
            logger.error(f"Main model prediction failed: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

        model_used = "main"
        source = "feature_store"
        features_used = int(pd.Series(features).notna().sum())

    else:
        # ===== SIMPLE MODEL PATH =====
        if SIMPLE_MODEL is None:
            raise HTTPException(
                status_code=400,
                detail=f"ID {app_id} not found in feature store and simple model not available",
            )
        df = pd.DataFrame([application])
        if SIMPLE_FEATURES:
            df = _align_features(df, SIMPLE_FEATURES)

        try:
            prob = float(_safe_predict_proba(SIMPLE_MODEL, df)[0])
        except Exception as e:
            logger.error(f"Simple model prediction failed: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

        model_used = "simple"
        source = "payload_only"
        features_used = int(df.notna().sum(axis=1).iloc[0])

    # Choose threshold & compute risk bands dynamically
    threshold_used = THRESHOLD_MAIN if model_used == "main" else THRESHOLD_SIMPLE
    decision = "Reject" if prob >= threshold_used else "Approve"
    risk = _risk_level(prob, threshold_used)

    return {
        "default_probability": prob,
        "risk_level": risk,
        "decision": decision,
        "threshold_used": float(threshold_used),
        "features_used": features_used,
        "feature_source": source,
        "model_used": model_used,
    }

# =================== Routes ===================
@app.post("/predict", response_model=PredictionResponse)
async def predict(application: Dict[str, Any]):
    try:
        return _predict_one(application)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict/bulk", response_model=BulkReply)
async def predict_bulk(req: BulkRequest):
    if not req.applications:
        raise HTTPException(status_code=400, detail="No applications provided")
    try:
        results = [_predict_one(app) for app in req.applications]
        return {"results": results}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Bulk prediction failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
async def health():
    store_status = "loaded" if FEATURE_STORE is not None else "not_loaded"
    if STARTUP_ERRORS.get("feature_store"):
        store_status = "error"
    # expose both flat + nested threshold keys for client convenience
    return {
        "status": "healthy" if MAIN_MODEL or SIMPLE_MODEL else "unhealthy",
        "models": {
            "main": MAIN_MODEL is not None,
            "simple": SIMPLE_MODEL is not None,
            "preprocessor": PREPROCESSOR is not None,
        },
        "feature_store": {
            "status": store_status,
            "rows": len(FEATURE_STORE) if FEATURE_STORE is not None else 0,
            "columns": FEATURE_STORE.shape[1] if FEATURE_STORE is not None else 0,
            "index_type": str(FEATURE_STORE.index.dtype) if FEATURE_STORE is not None else None,
        },
        "config": {
            "id_col": ID_COL,
            "threshold_main": THRESHOLD_MAIN,
            "threshold_simple": THRESHOLD_SIMPLE,
            "thresholds": {  # nested for compatibility
                "main": THRESHOLD_MAIN,
                "simple": THRESHOLD_SIMPLE,
            },
            "max_batch_size": MAX_BATCH_SIZE,
        },
        "startup_errors": STARTUP_ERRORS if STARTUP_ERRORS else None,
    }

@app.get("/debug/lookup")
async def debug_lookup(id: str):
    if FEATURE_STORE is None:
        return {"error": "Feature store not loaded", "startup_error": STARTUP_ERRORS.get("feature_store")}
    try:
        lookup_id = int(float(id)) if FEATURE_STORE.index.dtype == "int64" else str(id)
        found = lookup_id in FEATURE_STORE.index
        result = {
            "queried_id": id,
            "normalized_id": lookup_id,
            "index_type": str(FEATURE_STORE.index.dtype),
            "found": found,
            "total_rows": len(FEATURE_STORE),
        }
        if found:
            row = FEATURE_STORE.loc[lookup_id]
            result["non_null_features"] = int(row.notna().sum())
            result["sample_features"] = dict(list(row.head(5).items()))
        return result
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}

@app.get("/schema/simple")
async def schema_simple():
    """Expose the simple model's expected raw features (if discovered)."""
    return {
        "count": len(SIMPLE_FEATURES),
        "features": SIMPLE_FEATURES,
        "id_col": ID_COL,
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
