from pathlib import Path
import sys

if __package__ is None:  # allow: python src/predict_test.py
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src.features import dataframe_to_features


def main():
    model_pack = joblib.load("artifacts/duplicate_model_full.joblib")
    model = model_pack["model"]
    threshold = float(model_pack["threshold"])

    test_df = pd.read_csv("farmer_pairs_test.csv")
    x_test, _ = dataframe_to_features(test_df)
    scores = model.predict_proba(x_test)[:, 1]
    preds = (scores >= threshold).astype(int)

    out = pd.DataFrame({"pair_id": test_df["pair_id"], "is_duplicate": preds})
    out.to_csv("submission_predictions.csv", index=False)
    print("Wrote submission_predictions.csv")


if __name__ == "__main__":
    main()
