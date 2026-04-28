# Cost Prediction API - Launch and Usage Guide

This file explains how to launch the app and interact with it through common beginner use cases.

## 1) Launch the App

From project root:

```bash
cd 03-Cost_Prediction_API
source .venv/bin/activate
```

Train model and generate artifacts:

```bash
python app/train.py
```

Start API server:

```bash
uvicorn app.main:app --app-dir . --host 127.0.0.1 --port 8000 --reload
```

API base URL:
- `http://127.0.0.1:8000`

---

## 2) Interact with the API

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Single prediction request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "sex": "female",
    "bmi": 29.4,
    "children": 2,
    "smoker": "no",
    "region": "southeast"
  }'
```

Expected response shape:

```json
{
  "predicted_charges": 6363.57,
  "currency": "USD",
  "model_version": "v1"
}
```

---

## 3) Batch Prediction Workflow

Default batch input file:
- `03-Cost_Prediction_API/input/02_batch_prediction_input.csv`

Run batch prediction:

```bash
python app/predict_batch.py
```

Generated outputs:
- `03-Cost_Prediction_API/ouput/predictions/02_batch_predictions.csv`
- `03-Cost_Prediction_API/ouput/reports/02_batch_prediction_report.md`

---

## 4) Validation and Full Workflow Commands

Smoke checks:

```bash
python app/smoke_test.py
```

Output:
- `03-Cost_Prediction_API/ouput/reports/03_smoke_test_report.md`

Run full end-to-end workflow:

```bash
python app/run_full_workflow.py
```

Output:
- `03-Cost_Prediction_API/ouput/reports/04_full_workflow_report.md`

---

## 5) Use Case Scenarios

## Scenario A - Beginner Learning Demo
Goal: understand full ML app lifecycle quickly.
1. Run `python app/train.py`
2. Start API and call `/health`
3. Send one `/predict` request
4. Check `ouput/reports/01_training_summary.md`

## Scenario B - API Integration Test
Goal: simulate how another app would consume predictions.
1. Start API server on `127.0.0.1:8000`
2. Send multiple JSON payloads to `/predict`
3. Track returned `predicted_charges` and `model_version`

## Scenario C - Batch Scoring for a CSV File
Goal: predict charges for many rows at once.
1. Prepare `input/02_batch_prediction_input.csv` with required features
2. Run `python app/predict_batch.py`
3. Open `ouput/predictions/02_batch_predictions.csv`

## Scenario D - Pre-Submission Sanity Check
Goal: verify all required components before sharing project.
1. Run `python app/smoke_test.py`
2. Run `python app/run_full_workflow.py`
3. Confirm all reports exist in `ouput/reports/`

---

## 6) Required Input and Output Locations

Inputs must be under:
- `03-Cost_Prediction_API/input/`

Outputs must be under:
- `03-Cost_Prediction_API/ouput/`

Main expected files:
- `ouput/model/01_trained_cost_model.joblib`
- `ouput/model/01_model_metadata.json`
- `ouput/reports/01_training_metrics_report.json`
- `ouput/reports/01_training_summary.md`
- `ouput/predictions/02_batch_predictions.csv`
- `ouput/reports/02_batch_prediction_report.md`
- `ouput/reports/03_smoke_test_report.md`
- `ouput/reports/04_full_workflow_report.md`
