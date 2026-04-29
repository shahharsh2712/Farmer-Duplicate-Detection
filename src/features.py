import re
from math import atan2, cos, radians, sin, sqrt
from difflib import SequenceMatcher
from typing import Dict, Tuple

import numpy as np


def _safe_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def normalize_alnum(value: str) -> str:
    value = _safe_str(value).upper()
    return re.sub(r"[^A-Z0-9]", "", value)


def normalize_name(value: str) -> str:
    value = _safe_str(value).upper()
    value = re.sub(r"[^A-Z ]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def ratio(a: str, b: str) -> float:
    a = _safe_str(a)
    b = _safe_str(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def token_sort_ratio(a: str, b: str) -> float:
    a_tokens = sorted(normalize_name(a).split())
    b_tokens = sorted(normalize_name(b).split())
    return ratio(" ".join(a_tokens), " ".join(b_tokens))


def haversine_distance_m(lat1, lon1, lat2, lon2) -> float:
    try:
        lat1 = float(lat1)
        lon1 = float(lon1)
        lat2 = float(lat2)
        lon2 = float(lon2)
    except (TypeError, ValueError):
        return 9_999_999.0
    r = 6_371_000
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return r * 2 * atan2(sqrt(a), sqrt(max(1e-12, 1 - a)))


def _safe_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def compute_pair_features(farmer_a: Dict, farmer_b: Dict) -> Dict[str, float]:
    a_name = _safe_str(farmer_a.get("name"))
    b_name = _safe_str(farmer_b.get("name"))
    a_pan = normalize_alnum(farmer_a.get("pan"))
    b_pan = normalize_alnum(farmer_b.get("pan"))
    a_phone = normalize_alnum(farmer_a.get("phone"))
    b_phone = normalize_alnum(farmer_b.get("phone"))
    a_khata = normalize_alnum(farmer_a.get("khata_number"))
    b_khata = normalize_alnum(farmer_b.get("khata_number"))
    a_survey = normalize_alnum(farmer_a.get("survey_number"))
    b_survey = normalize_alnum(farmer_b.get("survey_number"))
    a_area = _safe_float(farmer_a.get("area_acres"), default=np.nan)
    b_area = _safe_float(farmer_b.get("area_acres"), default=np.nan)
    a_lat = farmer_a.get("centroid_lat")
    a_lon = farmer_a.get("centroid_lon")
    b_lat = farmer_b.get("centroid_lat")
    b_lon = farmer_b.get("centroid_lon")

    area_abs_diff = abs(a_area - b_area) if not (np.isnan(a_area) or np.isnan(b_area)) else 999.0
    area_mean = (a_area + b_area) / 2 if not (np.isnan(a_area) or np.isnan(b_area)) else np.nan
    area_pct_diff = (
        area_abs_diff / max(1e-6, area_mean) if not np.isnan(area_mean) else 999.0
    )

    centroid_distance_m = haversine_distance_m(a_lat, a_lon, b_lat, b_lon)

    feats = {
        "pan_exact_match": float(a_pan == b_pan and a_pan != ""),
        "pan_similarity": ratio(a_pan, b_pan),
        "phone_exact_match": float(a_phone == b_phone and a_phone != ""),
        "phone_similarity": ratio(a_phone, b_phone),
        "name_similarity": token_sort_ratio(a_name, b_name),
        "name_raw_similarity": ratio(normalize_name(a_name), normalize_name(b_name)),
        "khata_exact_match": float(a_khata == b_khata and a_khata != ""),
        "khata_similarity": ratio(a_khata, b_khata),
        "survey_exact_match": float(a_survey == b_survey and a_survey != ""),
        "survey_similarity": ratio(a_survey, b_survey),
        "area_abs_diff": area_abs_diff,
        "area_pct_diff": area_pct_diff,
        "centroid_distance_m": centroid_distance_m,
        "same_village_proxy": float(centroid_distance_m <= 150.0),
        "very_close_centroid": float(centroid_distance_m <= 20.0),
    }
    return feats


FEATURE_COLUMNS = [
    "pan_exact_match",
    "pan_similarity",
    "phone_exact_match",
    "phone_similarity",
    "name_similarity",
    "name_raw_similarity",
    "khata_exact_match",
    "khata_similarity",
    "survey_exact_match",
    "survey_similarity",
    "area_abs_diff",
    "area_pct_diff",
    "centroid_distance_m",
    "same_village_proxy",
    "very_close_centroid",
]


def row_to_farmer_dict(row, prefix: str) -> Dict:
    return {
        "name": row[f"{prefix}_name"],
        "pan": row[f"{prefix}_pan"],
        "phone": row[f"{prefix}_phone"],
        "khata_number": row[f"{prefix}_khata_number"],
        "survey_number": row[f"{prefix}_survey_number"],
        "area_acres": row[f"{prefix}_area_acres"],
        "centroid_lat": row[f"{prefix}_centroid_lat"],
        "centroid_lon": row[f"{prefix}_centroid_lon"],
    }


def dataframe_to_features(df) -> Tuple[np.ndarray, list]:
    rows = []
    for _, row in df.iterrows():
        fa = row_to_farmer_dict(row, "farmer_a")
        fb = row_to_farmer_dict(row, "farmer_b")
        rows.append(compute_pair_features(fa, fb))
    import pandas as pd

    feat_df = pd.DataFrame(rows)[FEATURE_COLUMNS]
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feat_df.values, FEATURE_COLUMNS
