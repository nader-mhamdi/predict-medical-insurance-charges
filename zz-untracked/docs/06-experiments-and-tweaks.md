# Experiments and Tweaks Guide (Beginner AI)

This guide shows how to play with the current codebase to change model behavior and learn core AI concepts through hands-on experiments.

Use this loop for every experiment:
1. Edit code.
2. Run `python app/train.py`.
3. Check `ouput/reports/01_training_metrics_report.json`.
4. (Optional) run `python app/smoke_test.py`.

---

## 1) Baseline First (Reference Point)

Before tweaking anything, run:

```bash
cd 03-Cost_Prediction_API
source .venv/bin/activate
python app/train.py
```

Save baseline metrics (MAE, RMSE, R²) from:
- `ouput/reports/01_training_metrics_report.json`

This baseline is your comparison anchor.

---

## 2) Experiment Map (Concept -> File -> Tweak)

## Experiment A - Model Capacity (Bias vs Variance)
AI concept:
- Simpler vs more complex models.

Where to edit:
- `app/train.py` inside `_build_candidate_pipelines()`

What to tweak:
- For `RandomForestRegressor`, try:
  - `n_estimators=50` then `n_estimators=500`
  - add `max_depth=5` then remove `max_depth`

Expected learning:
- Low capacity may underfit (worse accuracy).
- High capacity can improve fit but may overfit.

---

## Experiment B - Train/Test Split Sensitivity
AI concept:
- Generalization depends on evaluation protocol.

Where to edit:
- `app/config.py` -> `TEST_SIZE`

What to tweak:
- Try `TEST_SIZE = 0.1`, `0.2`, `0.3`

Expected learning:
- Metrics shift when test size changes.
- Small test sets can give unstable estimates.

---

## Experiment C - Reproducibility and Randomness
AI concept:
- Deterministic runs vs random variation.

Where to edit:
- `app/config.py` -> `RANDOM_STATE`

What to tweak:
- Try `RANDOM_STATE = 42`, `7`, `99`

Expected learning:
- Different splits can change metrics and best model.
- Fixed seed is crucial for fair comparisons.

---

## Experiment D - Feature Ablation
AI concept:
- Feature contribution to prediction quality.

Where to edit:
- `app/config.py` -> `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`

What to tweak:
- Remove one feature at a time (example: remove `smoker` first).

Expected learning:
- Big metric drop after removing `smoker` usually indicates high predictive power.
- Not all features contribute equally.

---

## Experiment E - Scaling Effects
AI concept:
- Preprocessing impact differs by model family.

Where to edit:
- `app/train.py` in `_build_preprocessor()`

What to tweak:
- Remove `StandardScaler()` from numeric pipeline.

Expected learning:
- Linear models can become less stable/accurate without scaling.
- Tree models are less sensitive to scaling.

---

## Experiment F - Categorical Encoding Choices
AI concept:
- Handling categorical variables safely.

Where to edit:
- `app/train.py` in `OneHotEncoder(handle_unknown="ignore")`

What to tweak:
- Change to `handle_unknown="error"` temporarily.

Expected learning:
- API/batch predictions can fail on unseen categories.
- `"ignore"` is a practical production choice.

---

## Experiment G - Metric Interpretation
AI concept:
- Different metrics tell different quality stories.

Where to edit:
- `app/train.py` in `_evaluate_model()`

What to tweak:
- Add another metric, e.g. `mape`:
  - `mape = (abs((y_test - pred) / y_test)).mean()`

Expected learning:
- A model can look good in R² but weak in practical error scale.

---

## Experiment H - Input Validation and Data Quality
AI concept:
- Inference reliability depends on clean input.

Where to edit:
- `app/schemas.py`

What to tweak:
- Tighten constraints:
  - `age <= 100`
  - `bmi <= 60`
- Or add custom validator to reject unrealistic values.

Expected learning:
- Better validation prevents garbage-in/garbage-out predictions.

---

## Experiment I - API Robustness Behavior
AI concept:
- Model serving reliability and graceful degradation.

Where to edit:
- `app/main.py` (`/health`, `/predict`)

What to tweak:
- Add more explicit `detail` text for `503` and `500`.
- Include timestamp in `/health` response.

Expected learning:
- Good API design improves debugging and trust in ML services.

---

## Experiment J - Batch vs Online Inference
AI concept:
- Same model, different serving modes.

Where to edit:
- `app/predict_batch.py` (report content or pre-processing)

What to tweak:
- Add percentile stats (p50, p90) in batch report.
- Compare batch output with a few `/predict` API calls for same rows.

Expected learning:
- Online is request-driven; batch is dataset-driven.

---

## 3) High-Impact Learning Sequence (Recommended)

Run experiments in this order:
1. B (test split)
2. C (random state)
3. A (model capacity)
4. D (feature ablation)
5. E (scaling)
6. H (validation)
7. I (API robustness)
8. J (batch vs online)

This sequence builds understanding from model quality basics to deployment behavior.

---

## 4) How to Compare Results Properly

For every experiment, log:
- What you changed
- Previous metrics
- New metrics
- Your interpretation

Useful files to inspect after each run:
- `ouput/reports/01_training_metrics_report.json`
- `ouput/reports/01_training_summary.md`
- `ouput/reports/03_smoke_test_report.md`
- `ouput/reports/04_full_workflow_report.md`

Tip:
- Change one variable at a time. Multi-change experiments make learning noisy.

---

## 5) Stretch Experiments (Next Step)

If you want deeper learning:
- Add `GradientBoostingRegressor` in `_build_candidate_pipelines()`.
- Add cross-validation (`cross_val_score`) to compare models more robustly.
- Add a simple feature: `bmi_age = bmi * age` and evaluate effect.

These extensions connect this beginner app to more advanced ML practice.
