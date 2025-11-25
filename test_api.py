# test_api.py
import os
import json
import time
import socket
from typing import List, Dict, Any, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tabulate import tabulate

# ================== CONFIG ==================
API_URL = os.getenv("API_URL", "https://credit-risk-api-40353070244.europe-north1.run.app").rstrip("/")
ID_COL = os.getenv("ID_COL", "SK_ID_CURR")

# Timeouts (seconds)
HEALTH_TIMEOUT = float(os.getenv("HEALTH_TIMEOUT", "30"))
PRED_TIMEOUT_SINGLE = float(os.getenv("PRED_TIMEOUT_SINGLE", "60"))
PRED_TIMEOUT_BULK = float(os.getenv("PRED_TIMEOUT_BULK", "120"))

# Warm-up / retry
RETRY_TOTAL = int(os.getenv("RETRY_TOTAL", "4"))
RETRY_BACKOFF = float(os.getenv("RETRY_BACKOFF", "1.5"))

# Server limits
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "1000"))

# Known IDs from feature store
EXISTING_IDS = [100002, 100003, 100004, 100006, 100007, 100476, 100477, 100478, 372385, 372386]

# Formatting
TABLE_FMT = "psql"
FLOAT_FMT = ".4f"
MAX_CELL_CHARS = 140

# ================== HTTP session ==================
def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=RETRY_TOTAL,
        connect=RETRY_TOTAL,
        read=RETRY_TOTAL,
        backoff_factor=RETRY_BACKOFF,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=20)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.headers.update({"Content-Type": "application/json"})
    return s

S = make_session()

# ================== Helpers ==================
def pretty_json(d: Dict[str, Any], max_k=14, max_chars=MAX_CELL_CHARS) -> str:
    """Compact JSON for a single-cell display; cap keys/length for terminal hygiene."""
    keys = list(d.keys())[:max_k]
    trimmed = {k: d[k] for k in keys}
    s = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
    return s if len(s) <= max_chars else s[: max_chars - 3] + "..."

def require_ok(r: requests.Response, label: str):
    if r.status_code >= 400:
        text = r.text[:1200] if r.text else str(r.content)[:1200]
        raise RuntimeError(f"{label} failed: {r.status_code} {text}")

def post_predict(payload: Dict[str, Any], label: str, timeout=PRED_TIMEOUT_SINGLE) -> Dict[str, Any]:
    r = S.post(f"{API_URL}/predict", data=json.dumps(payload), timeout=timeout)
    require_ok(r, label)
    return r.json()

def post_predict_bulk(apps: List[Dict[str, Any]], label: str, timeout=PRED_TIMEOUT_BULK) -> Dict[str, Any]:
    r = S.post(f"{API_URL}/predict/bulk", data=json.dumps({"applications": apps}), timeout=timeout)
    require_ok(r, label)
    return r.json()

def print_rows(rows: List[Dict[str, Any]], headers: List[str], title: Optional[str] = None):
    if title:
        print(f"\n{title}")
    matrix = [[row.get(h, None) for h in headers] for row in rows]
    print(tabulate(matrix, headers=headers, tablefmt=TABLE_FMT, floatfmt=FLOAT_FMT))

# ===== Warm-up =====
def warmup_and_prove_remote() -> Dict[str, Any]:
    print("Warming up API...\n")
    print(f"API base URL: {API_URL}")

    # DNS resolution
    host = API_URL.split("://", 1)[1].split("/", 1)[0]
    try:
        ips = sorted({ai[4][0] for ai in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)})
        print("DNS resolved IPs: " + ", ".join(ips))
    except Exception as e:
        print(f"DNS resolution failed: {e}")

    r = S.get(f"{API_URL}/health", timeout=HEALTH_TIMEOUT)
    print(f"Warmup GET /health -> status: {r.status_code} (elapsed {r.elapsed.total_seconds():.2f}s)")
    if r.headers:
        print("Response headers (selected):")
        for k in ("server", "x-cloud-trace-context", "date", "alt-svc"):
            if k in r.headers:
                print(f"  {k}: {r.headers[k]}")
        print()
    require_ok(r, "Health")
    return r.json()

# ================== Main flow ==================
def main():
    health = warmup_and_prove_remote()

    # thresholds from /health (per-model if present)
    cfg = health.get("config", {}) or {}
    thr_block = cfg.get("thresholds") or {}
    thr_main = float(thr_block.get("main", cfg.get("threshold", 0.656)))
    thr_simple = float(thr_block.get("simple", 0.142))

    # Health table
    rows = [{
        "status": health.get("status"),
        "main_model": health.get("models", {}).get("main"),
        "simple_model": health.get("models", {}).get("simple"),
        "thr_main": thr_main,
        "thr_simple": thr_simple,
        "fs_status": health.get("feature_store", {}).get("status"),
        "fs_rows": health.get("feature_store", {}).get("rows"),
    }]
    print_rows(rows, ["status", "main_model", "simple_model", "thr_main", "thr_simple", "fs_status", "fs_rows"],
               "Health snapshot")

    # A) Existing IDs (MAIN)
    a_rows = []
    for sk in EXISTING_IDS:
        payload = {ID_COL: sk}
        res = post_predict(payload, f"A/{sk}")
        a_rows.append({
            "inputs": pretty_json(payload, max_k=2),
            "model": res.get("model_used"),
            "source": res.get("feature_source"),
            "prob": res.get("default_probability"),
            "risk": res.get("risk_level"),
            "decision": res.get("decision"),
            "thr": res.get("threshold_used"),
            "n_feats": res.get("features_used"),
        })
    print_rows(a_rows, ["inputs", "model", "source", "prob", "risk", "decision", "thr", "n_feats"],
               "A) Existing IDs (feature-store → MAIN)")

    # B) Existing ID + realistic overrides (MAIN) — 5 distinct cases
    #    Include a couple of extreme overrides to provoke 'Reject' at MAIN threshold.
    overrides_cases = [
        # 1) Stable low risk pattern
        {
            ID_COL: 100003,
            "AMT_CREDIT": 450_000,
            "AMT_INCOME_TOTAL": 150_000,
            "CNT_CHILDREN": 1,
            "CODE_GENDER": "F",
            "DAYS_BIRTH": -12783,     
            "DAYS_EMPLOYED": -3652,  
            "NAME_EDUCATION_TYPE": "Higher education",
        },
        # 2) Housing + realty
        {
            ID_COL: 100006,
            "AMT_CREDIT": 220_000,
            "AMT_INCOME_TOTAL": 90_000,
            "FLAG_OWN_REALTY": "Y",
            "NAME_HOUSING_TYPE": "Rented apartment",
            "DAYS_BIRTH": -15340,     
            "DAYS_EMPLOYED": -4383,   
        },
        # 3) Broader override set
        {
            ID_COL: 100004,
            "AMT_CREDIT": 135_000,
            "AMT_INCOME_TOTAL": 70_000,
            "CNT_CHILDREN": 0,
            "CODE_GENDER": "M",
            "DAYS_BIRTH": -10592,     
            "DAYS_EMPLOYED": -1826,  
            "NAME_EDUCATION_TYPE": "Secondary / secondary special",
            "NAME_FAMILY_STATUS": "Single / not married",
            "REGION_RATING_CLIENT": 2,
        },
        # 4) Extreme: very low external score + high credit vs income (aim for Reject)
        {
            ID_COL: 100002,
            "EXT_SOURCE_2": 0.05,
            "AMT_CREDIT": 1_500_000,
            "AMT_INCOME_TOTAL": 60_000,
            "REGION_RATING_CLIENT": 3,
            "CNT_CHILDREN": 4,
            "DAYS_EMPLOYED": -60,
        },
        # 5) Extreme: lower external score + big family + almost no employment (aim for Reject)
        {
            ID_COL: 100007,
            "EXT_SOURCE_3": 0.05,
            "AMT_CREDIT": 1_200_000,
            "CNT_CHILDREN": 5,
            "NAME_HOUSING_TYPE": "Rented apartment",
            "DAYS_EMPLOYED": -15,
            "AMT_INCOME_TOTAL": 40_000,
        },
    ]
    b_rows = []
    for case in overrides_cases:
        sk = case[ID_COL]
        res = post_predict(case, f"B/{sk}")
        b_rows.append({
            "inputs": pretty_json(case),
            "model": res.get("model_used"),
            "source": res.get("feature_source"),
            "prob": res.get("default_probability"),
            "risk": res.get("risk_level"),
            "decision": res.get("decision"),
            "thr": res.get("threshold_used"),
            "n_feats": res.get("features_used"),
        })
    print_rows(b_rows, ["inputs", "model", "source", "prob", "risk", "decision", "thr", "n_feats"],
               "B) Existing ID + overrides (MAIN, 5 cases)")

    # C) Application-only (SIMPLE)
    app_only_cases = [
        # 1) Balanced, likely Approve
        {
            "AMT_CREDIT": 300_000,
            "AMT_INCOME_TOTAL": 120_000,
            "CODE_GENDER": "F",
            "DAYS_BIRTH": -13879,
            "DAYS_EMPLOYED": -2922,
            "REGION_RATING_CLIENT": 1,
            "NAME_EDUCATION_TYPE": "Higher education",
            "FLAG_OWN_REALTY": "Y",
        },
        # 2) Modest, likely Approve
        {
            "AMT_CREDIT": 150_000,
            "AMT_INCOME_TOTAL": 80_000,
            "DAYS_BIRTH": -18262,
            "DAYS_EMPLOYED": -7305,
            "NAME_HOUSING_TYPE": "House / apartment",
            "REGION_RATING_CLIENT": 2,
        },
        # 3) Slightly riskier
        {
            "AMT_CREDIT": 110_000,
            "AMT_INCOME_TOTAL": 55_000,
            "CNT_CHILDREN": 1,
            "CODE_GENDER": "M",
            "DAYS_BIRTH": -9861,
            "DAYS_EMPLOYED": -1461,
            "FLAG_OWN_REALTY": "N",
            "NAME_EDUCATION_TYPE": "Secondary / secondary special",
            "NAME_FAMILY_STATUS": "Single / not married",
            "REGION_RATING_CLIENT": 3,
        },
        # 4) Extreme credit, youngest, minimal employment — likely Reject
        {
            "AMT_CREDIT": 1_000_000,
            "AMT_INCOME_TOTAL": 50_000,
            "CNT_CHILDREN": 3,
            "CODE_GENDER": "M",
            "DAYS_BIRTH": -6574,    
            "DAYS_EMPLOYED": -30,   
            "FLAG_OWN_REALTY": "N",
            "NAME_HOUSING_TYPE": "Rented apartment",
            "REGION_RATING_CLIENT": 3,
        },
        # 5) Very high credit with low income — likely Reject
        {
            "AMT_CREDIT": 400_000,
            "AMT_INCOME_TOTAL": 20_000,
            "CNT_CHILDREN": 2,
            "CODE_GENDER": "F",
            "DAYS_BIRTH": -8035, 
            "DAYS_EMPLOYED": -15,
            "FLAG_OWN_REALTY": "N",
            "REGION_RATING_CLIENT": 3,
        },
    ]
    c_rows = []
    for case in app_only_cases:
        res = post_predict(case, "C/app-only")
        c_rows.append({
            "inputs": pretty_json(case),
            "model": res.get("model_used"),
            "source": res.get("feature_source"),
            "prob": res.get("default_probability"),
            "risk": res.get("risk_level"),
            "decision": res.get("decision"),
            "thr": res.get("threshold_used"),
            "n_feats": res.get("features_used"),
        })
    print_rows(c_rows, ["inputs", "model", "source", "prob", "risk", "decision", "thr", "n_feats"],
               "C) Application-only (SIMPLE, 5 cases)")

    # D) Bulk — Mixed
    bulk_payload = [
        {ID_COL: 100002},
        {ID_COL: 100003, "AMT_CREDIT": 350_000, "AMT_INCOME_TOTAL": 200_000},
        app_only_cases[0],
        app_only_cases[3], 
        app_only_cases[4], 
    ]
    bulk_res = post_predict_bulk(bulk_payload, "D/bulk")
    d_rows = []
    for inp, res in zip(bulk_payload, bulk_res.get("results", [])):
        d_rows.append({
            "inputs": pretty_json(inp),
            "model": res.get("model_used"),
            "source": res.get("feature_source"),
            "prob": res.get("default_probability"),
            "risk": res.get("risk_level"),
            "decision": res.get("decision"),
            "thr": res.get("threshold_used"),
            "n_feats": res.get("features_used"),
        })
    print_rows(d_rows, ["inputs", "model", "source", "prob", "risk", "decision", "thr", "n_feats"],
               "D) Bulk — Mixed (consistent format)")

    print("\nTests completed.")

if __name__ == "__main__":
    main()