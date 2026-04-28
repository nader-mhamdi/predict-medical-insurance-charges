# Cost Prediction API - Detailed Implementation Steps

This guide explains how to implement the full beginner MLOps app end-to-end using the prepared environment.

## 1) Project Scope and Goal
Build a Python app that:
1. Trains a medical cost prediction model (`charges`) from insurance profile data.
2. Saves reusable model artifacts.
3. Exposes a FastAPI endpoint to predict cost from JSON input.
4. Optionally supports batch predictions from CSV.

Dataset input:
- `03-Cost_Prediction_API/input/dataset--insurance.csv`

All generated outputs must go under:
- `03-Cost_Prediction_API/ouput/`

---

## 2) Recommended Folder Structure
Inside `03-Cost_Prediction_API/`, create:

```text
app/
  config.py
  schemas.py
  model_utils.py
  train.py
  predict_batch.py
  main.py
input/
  dataset--insurance.csv
ouput/
  model/
  reports/
  predictions/
```

Purpose:
- `app/train.py`: training + evaluation + artifact saving
- `app/main.py`: FastAPI API service
- `app/predict_batch.py`: optional CSV batch inference

---

## 3) Step-by-Step Implementation

## Step 1 - Define Configuration Constants
Create `app/config.py` and centralize paths and constants:
- Input CSV path
- Output directories (`model`, `reports`, `predictions`)
- Target column: `charges`
- Random seed and test split ratio

Output generated in this step:
- None (code-only setup)

## Step 2 - Add Request/Response Schemas
Create `app/schemas.py` with Pydantic models:
- `PredictionRequest`: `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- `PredictionResponse`: `predicted_charges`, `currency`, `model_version`

Add basic validation:
- `age > 0`
- `bmi > 0`
- `children >= 0`
- restrict categorical values to valid options

Output generated in this step:
- None (code-only setup)

## Step 3 - Build Training Pipeline
Create `app/train.py`:
1. Load `03-Cost_Prediction_API/input/dataset--insurance.csv`
2. Split features (`X`) and target (`y = charges`)
3. Train/test split
4. Build preprocessing:
   - Numeric: `age`, `bmi`, `children`
   - Categorical: `sex`, `smoker`, `region` with one-hot encoding
5. Build `Pipeline(ColumnTransformer + Regressor)`
6. Fit model
7. Evaluate with MAE, RMSE, R2
8. Save artifacts and report

Recommended model for beginner baseline:
- `RandomForestRegressor` or `LinearRegression` (start simple; optionally compare both)

Outputs generated in this step:
- `03-Cost_Prediction_API/ouput/model/01_trained_cost_model.joblib`
- `03-Cost_Prediction_API/ouput/model/01_model_metadata.json`
- `03-Cost_Prediction_API/ouput/reports/01_training_metrics_report.json`
- `03-Cost_Prediction_API/ouput/reports/01_training_summary.md`

## Step 4 - Add Artifact Loading Helper
Create `app/model_utils.py`:
- function to load the saved joblib model
- function to load metadata/version
- basic checks for missing artifact files

Output generated in this step:
- None (code-only setup)

## Step 5 - Build FastAPI App
Create `app/main.py`:
1. Initialize FastAPI
2. Add `GET /health` endpoint:
   - returns status and model readiness
3. Add `POST /predict` endpoint:
   - input: `PredictionRequest`
   - convert request to one-row DataFrame
   - run model prediction
   - return `PredictionResponse`

Output generated in this step:
- None during coding
- Runtime API response payloads during requests

## Step 6 - Add Batch Prediction Script (Optional but Useful)
Create `app/predict_batch.py`:
1. Read batch input CSV from `03-Cost_Prediction_API/input/`
2. Validate required columns
3. Load trained model
4. Predict row-by-row (vectorized)
5. Save output with original columns + `predicted_charges`

Suggested batch input filename:
- `03-Cost_Prediction_API/input/02_batch_prediction_input.csv`

Outputs generated in this step:
- `03-Cost_Prediction_API/ouput/predictions/02_batch_predictions.csv`
- `03-Cost_Prediction_API/ouput/reports/02_batch_prediction_report.md`

## Step 7 - Add Minimal Test/Smoke Checks
Create a lightweight script or test module (example: `app/smoke_test.py`) to verify:
1. Training script runs successfully
2. Artifact files are created
3. Model can predict one sample
4. API health endpoint responds

Outputs generated in this step:
- `03-Cost_Prediction_API/ouput/reports/03_smoke_test_report.md`

## Step 8 - Run Full Workflow in Order
Execution order:
1. Run training
2. Confirm model/report files exist
3. Start API server
4. Call `/health`
5. Call `/predict` with sample JSON
6. (Optional) Run batch prediction

Suggested sample JSON for `/predict`:
```json
{
  "age": 35,
  "sex": "female",
  "bmi": 29.4,
  "children": 2,
  "smoker": "no",
  "region": "southeast"
}
```

Expected API output example:
```json
{
  "predicted_charges": 10234.57,
  "currency": "USD",
  "model_version": "v1"
}
```

---

## 4) Final Output Checklist
After successful implementation, these files should exist:

1. `03-Cost_Prediction_API/ouput/model/01_trained_cost_model.joblib`
2. `03-Cost_Prediction_API/ouput/model/01_model_metadata.json`
3. `03-Cost_Prediction_API/ouput/reports/01_training_metrics_report.json`
4. `03-Cost_Prediction_API/ouput/reports/01_training_summary.md`
5. `03-Cost_Prediction_API/ouput/reports/03_smoke_test_report.md`
6. `03-Cost_Prediction_API/ouput/predictions/02_batch_predictions.csv` (if batch is used)
7. `03-Cost_Prediction_API/ouput/reports/02_batch_prediction_report.md` (if batch is used)

---

## 5) Beginner Learning Outcomes
By finishing this app, students practice:
- Structured ML project organization (notebook -> modules)
- Reproducible model training and artifact management
- API serving with FastAPI + Pydantic validation
- Single prediction and batch prediction workflows
- Basic MLOps habits (naming, versioning, reporting, smoke checks)
