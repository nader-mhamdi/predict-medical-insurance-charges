# AI Concepts Learning Guide (Beginner)

This guide explains what to learn from the current app implementation if your goal is to understand practical AI/ML step by step.

## 1) Big Picture: What This App Teaches

This project is a full mini AI product:
1. Train a model from tabular data.
2. Evaluate model quality.
3. Save the trained model.
4. Serve predictions through an API.
5. Validate the whole workflow with tests and reports.

If you understand these 5 parts, you already understand the core lifecycle used in many real ML systems.

---

## 2) Learn by File (Recommended Reading Order)

## A) `app/config.py`
What to learn:
- Why centralizing paths/constants matters.
- Difference between input data, model artifacts, and reports.
- Reproducibility settings (`RANDOM_STATE`, `TEST_SIZE`).

AI concept:
- **Reproducibility**: same seed -> stable experiments.

## B) `app/train.py`
What to learn:
- Supervised learning for regression (`charges` prediction).
- Feature groups: numeric vs categorical.
- Preprocessing with `ColumnTransformer`.
- Pipeline pattern: preprocess + model in one object.
- Model comparison (`LinearRegression` vs `RandomForestRegressor`).
- Evaluation metrics: MAE, RMSE, R².

AI concepts:
- **Target variable** (`charges`)
- **Feature engineering structure**
- **Train/test split**
- **Model selection**
- **Error metrics interpretation**

## C) `app/model_utils.py`
What to learn:
- How trained AI models are reused after training.
- Artifact checks and defensive loading.
- Model metadata and versioning (`v1`).

AI concept:
- **Model lifecycle management** (train once, infer many times).

## D) `app/schemas.py`
What to learn:
- Input validation with Pydantic.
- Categorical constraints and normalization.
- Why API input quality matters for model reliability.

AI concept:
- **Data quality at inference time**.

## E) `app/main.py`
What to learn:
- Wrapping an ML model in a FastAPI service.
- `/health` endpoint for readiness checks.
- `/predict` endpoint for online inference.

AI concepts:
- **Online inference**
- **Prediction serving**
- **Graceful failure (503 when model is unavailable)**

## F) `app/predict_batch.py`
What to learn:
- Batch inference from CSV.
- Same model used in a different serving mode.
- Generating reports to summarize prediction runs.

AI concept:
- **Online vs batch inference** tradeoff.

## G) `app/smoke_test.py`
What to learn:
- Minimal automated checks for ML apps.
- Verifying both training and serving.

AI concept:
- **ML system reliability** (not only model accuracy).

## H) `app/run_full_workflow.py`
What to learn:
- End-to-end orchestration (train -> validate -> serve -> predict -> batch).
- Programmatic API launching and health polling.

AI concept:
- **MLOps workflow automation**.

---

## 3) Key AI Concepts You Should Master Here

1. **Regression problem framing**  
   Predict a continuous value (`charges`), not a class label.

2. **Feature types and preprocessing**  
   Numeric features are scaled; categorical features are one-hot encoded.

3. **Pipeline-based modeling**  
   Keep preprocessing and model together to avoid train/inference mismatch.

4. **Evaluation metrics meaning**  
   - MAE: average absolute error in dollars.  
   - RMSE: penalizes larger errors more strongly.  
   - R²: explained variance quality indicator.

5. **Generalization check**  
   Train/test split measures performance on unseen data.

6. **Model persistence**  
   Save model to `.joblib` and reload later for production use.

7. **Inference interfaces**  
   - Single prediction via API (`/predict`)  
   - Multiple predictions via batch CSV

8. **MLOps basics**  
   Structured outputs, version metadata, smoke tests, full workflow report.

---

## 4) How to Practice as a Beginner

## Exercise 1 - Change Model and Compare
In `app/train.py`, try:
- only `LinearRegression`
- then only `RandomForestRegressor`

Compare metrics in:
- `ouput/reports/01_training_metrics_report.json`

Goal:
- Build intuition about bias/variance and model complexity.

## Exercise 2 - Modify Features
Try removing one feature (example: `region`) from `FEATURE_COLUMNS` logic and retrain.

Goal:
- Understand feature importance through performance change.

## Exercise 3 - Break and Fix Input Validation
Send invalid API payloads (negative age, invalid region).

Goal:
- Understand why schema validation protects model quality.

## Exercise 4 - Batch vs API
Predict the same sample once via `/predict` and once through CSV batch.

Goal:
- See that one model can serve different product workflows.

## Exercise 5 - Reproducibility Check
Run training multiple times with same `RANDOM_STATE`.

Goal:
- Understand which parts are stable and which vary slightly.

---

## 5) Read the Reports as Learning Feedback

Use these outputs as your learning dashboard:
- `ouput/reports/01_training_summary.md`: training decisions and model quality.
- `ouput/reports/02_batch_prediction_report.md`: batch run behavior.
- `ouput/reports/03_smoke_test_report.md`: system health checks.
- `ouput/reports/04_full_workflow_report.md`: end-to-end process status.

If these reports make sense to you, your AI engineering understanding is growing in the right direction.

---

## 6) Next Concepts to Learn After This Project

1. Cross-validation and hyperparameter tuning (`GridSearchCV`, `RandomizedSearchCV`)
2. Feature importance and explainability (permutation importance, SHAP)
3. Model packaging with Docker
4. Experiment tracking (MLflow)
5. Data drift and model monitoring

These are natural next steps built directly on what this codebase already teaches.
