# Cost Prediction API (Beginner MLOps)

This project predicts medical insurance charges (`charges`) from customer profile data using a trained ML pipeline and a FastAPI service.

## What This Project Includes
- Model training (`app/train.py`)
- Saved model artifacts (`ouput/model/`)
- REST API (`app/main.py`) with:
  - `GET /health`
  - `POST /predict`
- Batch prediction script (`app/predict_batch.py`)
- Smoke tests (`app/smoke_test.py`)
- Full workflow runner (`app/run_full_workflow.py`)

## Dataset
- Input dataset: `input/dataset--insurance.csv`
- Batch input file: `input/02_batch_prediction_input.csv`

## Project Structure
```text
03-Cost_Prediction_API/
  app/
  input/
  ouput/
    model/
    reports/
    predictions/
  requirements.txt
```

## Quick Start
From `03-Cost_Prediction_API/`:

```bash
source .venv/bin/activate
python app/train.py
```

Start the API:
```bash
uvicorn app.main:app --app-dir . --reload
```

Run batch prediction:
```bash
python app/predict_batch.py
```

Run smoke tests:
```bash
python app/smoke_test.py
```

Run the full workflow:
```bash
python app/run_full_workflow.py
```

## Sample Predict Request
`POST /predict`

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

## Main Outputs
- Model: `ouput/model/01_trained_cost_model.joblib`
- Metadata: `ouput/model/01_model_metadata.json`
- Training metrics: `ouput/reports/01_training_metrics_report.json`
- Training summary: `ouput/reports/01_training_summary.md`
- Batch predictions: `ouput/predictions/02_batch_predictions.csv`
- Smoke test report: `ouput/reports/03_smoke_test_report.md`
- Full workflow report: `ouput/reports/04_full_workflow_report.md`
