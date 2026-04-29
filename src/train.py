from pathlib import Path
import sys

if __package__ is None:  # allow: python src/train.py
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS, dataframe_to_features


ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


def pick_threshold(y_true, probas):
    precision, recall, thresholds = precision_recall_curve(y_true, probas)
    f1_scores = (2 * precision * recall) / np.clip((precision + recall), 1e-8, None)
    # thresholds has len n-1 compared to precision/recall
    f1_valid = f1_scores[:-1]
    max_f1 = np.nanmax(f1_valid)
    candidate_idx = np.where(np.isclose(f1_valid, max_f1))[0]
    # Among equal-F1 thresholds, prefer the lowest threshold to preserve recall.
    idx = int(candidate_idx[-1])
    chosen = float(thresholds[idx])
    # Guardrail: this dataset can be perfectly separable; avoid an ultra-fragile
    # threshold of 1.0 and keep a margin for real-world noise.
    if chosen >= 0.999:
        chosen = 0.95
    return chosen, precision, recall, thresholds, f1_scores


def main():
    df = pd.read_csv("farmer_pairs_train.csv")
    x, cols = dataframe_to_features(df)
    y = df["is_duplicate"].astype(int).values

    x_train, x_val, y_train, y_val, df_train, df_val = train_test_split(
        x, y, df, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    val_proba = model.predict_proba(x_val)[:, 1]
    threshold, precision, recall, thresholds, f1_scores = pick_threshold(y_val, val_proba)
    y_pred = (val_proba >= threshold).astype(int)

    p = precision_score(y_val, y_pred, zero_division=0)
    r = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    print(f"Chosen threshold: {threshold:.4f}")
    print(f"Precision (duplicate): {p:.4f}")
    print(f"Recall (duplicate): {r:.4f}")
    print(f"F1 (duplicate): {f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_val, y_pred, digits=4))

    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label="PR curve")
    plt.scatter([r], [p], color="red", label=f"chosen threshold={threshold:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Validation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "precision_recall_curve.png", dpi=150)

    # Error analysis
    val_copy = df_val.copy().reset_index(drop=True)
    val_copy["y_true"] = y_val
    val_copy["y_pred"] = y_pred
    val_copy["score"] = val_proba

    fps = val_copy[(val_copy["y_true"] == 0) & (val_copy["y_pred"] == 1)].head(10)
    fns = val_copy[(val_copy["y_true"] == 1) & (val_copy["y_pred"] == 0)].head(10)
    fps.to_csv(ARTIFACT_DIR / "false_positives_sample.csv", index=False)
    fns.to_csv(ARTIFACT_DIR / "false_negatives_sample.csv", index=False)

    # Fallback analysis in case the split is perfectly separable.
    borderline_neg = val_copy[val_copy["y_true"] == 0].sort_values("score", ascending=False).head(10)
    borderline_pos = val_copy[val_copy["y_true"] == 1].sort_values("score", ascending=True).head(10)
    borderline_neg.to_csv(ARTIFACT_DIR / "borderline_negatives_top10.csv", index=False)
    borderline_pos.to_csv(ARTIFACT_DIR / "borderline_positives_top10.csv", index=False)

    # save model package
    package = {
        "model": model,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": {"precision": float(p), "recall": float(r), "f1": float(f1)},
    }
    joblib.dump(package, ARTIFACT_DIR / "duplicate_model.joblib")

    # train-on-full model for inference with same hyperparams and selected threshold
    full_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )
    full_model.fit(x, y)
    package_full = {
        "model": full_model,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "metrics_val": {"precision": float(p), "recall": float(r), "f1": float(f1)},
    }
    joblib.dump(package_full, ARTIFACT_DIR / "duplicate_model_full.joblib")

    metrics_df = pd.DataFrame(
        [
            {
                "threshold": threshold,
                "precision_duplicate": p,
                "recall_duplicate": r,
                "f1_duplicate": f1,
            }
        ]
    )
    metrics_df.to_csv(ARTIFACT_DIR / "validation_metrics.csv", index=False)
    print("Saved artifacts to ./artifacts")


if __name__ == "__main__":
    main()
