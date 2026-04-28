# Requirements Guide (Short)

## Prerequisites
- Python `3.10+` (recommended: `3.10` to `3.12`)
- `pip` available
- Project dataset present at `03-Cost_Prediction_API/input/dataset--insurance.csv`

## Install in `.venv`
From project root:

```bash
cd 03-Cost_Prediction_API
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Quick Checks
```bash
python --version
pip --version
python -c "import pandas, sklearn, fastapi, pydantic, joblib; print('OK: dependencies installed')"
```

## Optional API Readiness Check
```bash
uvicorn --version
```

If all commands run without errors, prerequisites are ready for implementation and testing.
