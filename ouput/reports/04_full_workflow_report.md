# Full Workflow Report

- Timestamp (UTC): 2026-04-28T09:02:56.446957+00:00
- Overall result: **PASS**
- Passed steps: 5/5
- Dataset used: `/media/lenpad/data/backup/SEAGATE/backup_entire/learning/tech-knowledge/ai/01-using_python_libs/10-healthcare_Insurance_eda_n_prediction--comb/project/03-Cost_Prediction_API/input/dataset--insurance.csv`

## Step Results

- [PASS] 1) Run training: Training completed. Selected model: random_forest. Metrics file: 01_training_metrics_report.json
- [PASS] 2) Confirm model/report files exist: Found artifacts: 01_trained_cost_model.joblib, 01_model_metadata.json, 01_training_metrics_report.json, 01_training_summary.md.
- [PASS] 3) Start API server and call /health: Server started on port 37783. /health response: {"status": "ok", "model_ready": true, "model_version": "v1"}
- [PASS] 4) Call /predict with sample JSON: /predict response: {"predicted_charges": 6363.57901816666, "currency": "USD", "model_version": "v1"}
- [PASS] 5) Run optional batch prediction: Batch prediction completed for 20 rows. Output file: 02_batch_predictions.csv.
