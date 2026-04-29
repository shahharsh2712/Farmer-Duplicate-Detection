from pathlib import Path
import sys

if __package__ is None:  # allow: python src/retrain.py
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS, dataframe_to_features


ARTIFACT_DIR = Path("artifacts")
CURRENT_MODEL_PATH = ARTIFACT_DIR / "duplicate_model_full.joblib"
CANDIDATE_MODEL_PATH = ARTIFACT_DIR / "duplicate_model_candidate.joblib"
METRICS_LOG_PATH = ARTIFACT_DIR / "retrain_log.csv"
FEEDBACK_LOG_PATH = Path("feedback_log.csv")

TRAIN_COLUMNS = [
    "pair_id",
    "farmer_a_name",
    "farmer_a_pan",
    "farmer_a_phone",
    "farmer_a_khata_number",
    "farmer_a_survey_number",
    "farmer_a_area_acres",
    "farmer_a_centroid_lat",
    "farmer_a_centroid_lon",
    "farmer_b_name",
    "farmer_b_pan",
    "farmer_b_phone",
    "farmer_b_khata_number",
    "farmer_b_survey_number",
    "farmer_b_area_acres",
    "farmer_b_centroid_lat",
    "farmer_b_centroid_lon",
    "is_duplicate",
]


def train_and_eval(df: pd.DataFrame):
    x, _ = dataframe_to_features(df)
    y = df["is_duplicate"].astype(int).values

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=123, stratify=y
    )
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000, class_weight="balanced", solver="liblinear", random_state=123
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_val)[:, 1]
    threshold = 0.5
    preds = (scores >= threshold).astype(int)
    p = precision_score(y_val, preds, zero_division=0)
    r = recall_score(y_val, preds, zero_division=0)
    f1 = f1_score(y_val, preds, zero_division=0)
    return model, threshold, p, r, f1


def apply_feedback(train_df: pd.DataFrame) -> pd.DataFrame:
    if not FEEDBACK_LOG_PATH.exists():
        return train_df

    fb = pd.read_csv(FEEDBACK_LOG_PATH)
    if fb.empty or "pair_id" not in fb.columns or "label" not in fb.columns:
        return train_df

    fb = fb.sort_values("timestamp_utc").drop_duplicates("pair_id", keep="last")
    out = train_df.copy()

    # 1) If feedback exists for known train pairs, override label.
    label_map = fb.set_index("pair_id")["label"].to_dict()
    known_mask = out["pair_id"].isin(label_map.keys())
    if known_mask.any():
        out.loc[known_mask, "is_duplicate"] = (
            out.loc[known_mask, "pair_id"].map(label_map).astype(int)
        )

    # 2) If feedback contains full pair fields for unseen pairs, append them.
    required_pair_cols = [c for c in TRAIN_COLUMNS if c not in ["is_duplicate"]]
    has_full_pair = all(c in fb.columns for c in required_pair_cols)
    if has_full_pair:
        new_rows = fb[required_pair_cols + ["label"]].copy()
        new_rows = new_rows.rename(columns={"label": "is_duplicate"})
        new_rows = new_rows.dropna(subset=required_pair_cols)
        if not new_rows.empty:
            new_rows["is_duplicate"] = new_rows["is_duplicate"].astype(int)
            out = pd.concat([out, new_rows], ignore_index=True)
            out = out.sort_values("pair_id").drop_duplicates("pair_id", keep="last")

    return out


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    train_df = pd.read_csv("farmer_pairs_train.csv")
    train_df = apply_feedback(train_df)

    # Optional extension: if you maintain reviewed-pairs with full pair fields,
    # append them here. For this exercise we still log reviewer decisions and
    # keep the retrain gate logic ready.
    model, threshold, p, r, f1 = train_and_eval(train_df)

    candidate = {
        "model": model,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "metrics_val": {"precision": float(p), "recall": float(r), "f1": float(f1)},
    }
    joblib.dump(candidate, CANDIDATE_MODEL_PATH)

    old_f1 = -1.0
    if CURRENT_MODEL_PATH.exists():
        old = joblib.load(CURRENT_MODEL_PATH)
        old_f1 = float(old.get("metrics_val", {}).get("f1", -1.0))

    promote = f1 > old_f1
    if promote:
        joblib.dump(candidate, CURRENT_MODEL_PATH)
        status = "promoted"
    else:
        status = "kept_old_model"

    row = pd.DataFrame(
        [
            {
                "timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
                "precision": p,
                "recall": r,
                "f1": f1,
                "previous_f1": old_f1,
                "status": status,
            }
        ]
    )
    if METRICS_LOG_PATH.exists():
        row.to_csv(METRICS_LOG_PATH, mode="a", header=False, index=False)
    else:
        row.to_csv(METRICS_LOG_PATH, index=False)

    print(
        f"Retrain complete. precision={p:.4f} recall={r:.4f} f1={f1:.4f} status={status}"
    )


if __name__ == "__main__":
    main()
