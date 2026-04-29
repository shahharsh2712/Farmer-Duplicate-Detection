from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.features import FEATURE_COLUMNS, compute_pair_features


ARTIFACT_PATH = Path("artifacts/duplicate_model_full.joblib")
FEEDBACK_LOG = Path("feedback_log.csv")
UI_FILE = Path("ui/index.html")

app = FastAPI(title="Duplicate Farmer Detection API", version="1.0.0")


class FarmerRecord(BaseModel):
    name: Optional[str] = ""
    pan: Optional[str] = ""
    phone: Optional[str] = ""
    khata_number: Optional[str] = ""
    survey_number: Optional[str] = ""
    area_acres: Optional[float] = None
    centroid_lat: Optional[float] = None
    centroid_lon: Optional[float] = None


class DuplicateCheckRequest(BaseModel):
    farmer_a: FarmerRecord
    farmer_b: FarmerRecord


class FeedbackRequest(BaseModel):
    pair_id: str = Field(..., min_length=1)
    reviewer_decision: str
    reviewer_id: str = Field(..., min_length=1)
    farmer_a: Optional[FarmerRecord] = None
    farmer_b: Optional[FarmerRecord] = None


def _load_model_pack():
    if not ARTIFACT_PATH.exists():
        raise RuntimeError("Model artifact missing. Run training first.")
    return joblib.load(ARTIFACT_PATH)


MODEL_PACK = None


@app.on_event("startup")
def startup_event():
    global MODEL_PACK
    MODEL_PACK = _load_model_pack()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def ui_home():
    if not UI_FILE.exists():
        raise HTTPException(status_code=404, detail="UI file not found.")
    return FileResponse(UI_FILE)


@app.post("/check-duplicate")
def check_duplicate(payload: DuplicateCheckRequest) -> Dict[str, Any]:
    global MODEL_PACK
    if MODEL_PACK is None:
        MODEL_PACK = _load_model_pack()

    farmer_a = payload.farmer_a.model_dump()
    farmer_b = payload.farmer_b.model_dump()
    feats = compute_pair_features(farmer_a, farmer_b)
    x = np.array([[feats[c] for c in FEATURE_COLUMNS]], dtype=float)

    model = MODEL_PACK["model"]
    threshold = float(MODEL_PACK.get("threshold", 0.5))
    prob = float(model.predict_proba(x)[0, 1])
    is_dup = prob >= threshold

    # Keep recommendation explicit for human-in-the-loop review.
    if prob >= max(0.9, threshold + 0.15):
        rec = "auto_block"
    elif is_dup:
        rec = "flag_for_review"
    else:
        rec = "no_action"

    return {
        "is_duplicate": bool(is_dup),
        "confidence": round(prob, 4),
        "features": {k: round(float(v), 6) for k, v in feats.items()},
        "recommendation": rec,
    }


@app.post("/feedback")
def feedback(payload: FeedbackRequest):
    decision_map = {
        "confirmed_duplicate": 1,
        "not_duplicate": 0,
        "dismissed": 0,
    }
    if payload.reviewer_decision not in decision_map:
        raise HTTPException(
            status_code=400,
            detail="reviewer_decision must be one of: confirmed_duplicate, not_duplicate, dismissed",
        )

    row = {
        "pair_id": payload.pair_id,
        "reviewer_decision": payload.reviewer_decision,
        "label": decision_map[payload.reviewer_decision],
        "reviewer_id": payload.reviewer_id,
        "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
    }
    # Optional full-pair capture enables true feedback-driven retraining.
    if payload.farmer_a is not None:
        fa = payload.farmer_a.model_dump()
        for k, v in fa.items():
            row[f"farmer_a_{k}"] = v
    if payload.farmer_b is not None:
        fb = payload.farmer_b.model_dump()
        for k, v in fb.items():
            row[f"farmer_b_{k}"] = v
    df = pd.DataFrame([row])
    if FEEDBACK_LOG.exists():
        df.to_csv(FEEDBACK_LOG, mode="a", header=False, index=False)
    else:
        df.to_csv(FEEDBACK_LOG, index=False)

    return {"status": "logged", "feedback_row": row}
