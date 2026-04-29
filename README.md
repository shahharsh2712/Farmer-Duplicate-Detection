# Farmer Duplicate Detection

This project detects duplicate farmer registrations before carbon credits are issued.

## Project Structure

- `src/features.py`: feature engineering for pairwise farmer comparison
- `src/train.py`: model training, validation metrics, PR curve, threshold picking, error-analysis samples
- `src/predict_test.py`: generates test predictions (`pair_id,is_duplicate`)
- `src/api.py`: FastAPI service (`/check-duplicate`, `/feedback`)
- `src/retrain.py`: retraining pipeline and model promotion gate
- `artifacts/`: saved models, metrics, plots, and error-analysis outputs

## Setup

```bash
pip install -r requirements.txt
```

## Train and Evaluate

```bash
python src/train.py
```

Outputs:
- `artifacts/duplicate_model.joblib`
- `artifacts/duplicate_model_full.joblib`
- `artifacts/validation_metrics.csv`
- `artifacts/precision_recall_curve.png`
- `artifacts/false_positives_sample.csv`
- `artifacts/false_negatives_sample.csv`
- `artifacts/borderline_negatives_top10.csv`
- `artifacts/borderline_positives_top10.csv`

Note: if the validation split is perfectly separable, false positive/negative samples may be empty. In that case, use borderline files for manual error analysis discussion.

## Create Submission Predictions

```bash
python src/predict_test.py
```

Generates:
- `submission_predictions.csv` with columns:
  - `pair_id`
  - `is_duplicate` (0 or 1)

## Run API

```bash
uvicorn src.api:app --reload
```

### POST `/check-duplicate`

Request:
```json
{
  "farmer_a": {
    "name": "Champa Devi Bind",
    "pan": "FXRRY3297O",
    "phone": "9545552363",
    "khata_number": "KT/234/C",
    "survey_number": "9777",
    "area_acres": 1.54,
    "centroid_lat": 21.872988,
    "centroid_lon": 85.750362
  },
  "farmer_b": {
    "name": "Champa Bind",
    "pan": "FXRRY3297O",
    "phone": "9545552363",
    "khata_number": "KT/234/C",
    "survey_number": "9777",
    "area_acres": 1.54,
    "centroid_lat": 21.872988,
    "centroid_lon": 85.750362
  }
}
```

Response includes:
- `is_duplicate`
- `confidence`
- `features` breakdown
- `recommendation`

### POST `/feedback`

Request:
```json
{
  "pair_id": "abc123",
  "reviewer_decision": "confirmed_duplicate",
  "reviewer_id": "agent_42"
}
```

Appends to `feedback_log.csv`.

Optional (recommended for feedback-driven retraining): include full `farmer_a` and `farmer_b` objects in the same shape as `/check-duplicate`. This lets retraining learn from reviewed pairs not present in the original training file.

## Retraining and Promotion

```bash
python src/retrain.py
```

Pipeline:
- merges latest reviewer feedback from `feedback_log.csv` into training labels
- appends reviewed unseen pairs when full pair fields are provided in feedback
- retrains model
- evaluates on held-out validation split
- if new F1 > previous F1, promote candidate to production model
- else retain existing model and log run in `artifacts/retrain_log.csv`
