from pathlib import Path

# Base paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

# Input paths
INPUT_DIR = PROJECT_DIR / "input"
DATASET_FILENAME = "dataset--insurance.csv"
DATASET_PATH = INPUT_DIR / DATASET_FILENAME

# Output paths
OUTPUT_DIR = PROJECT_DIR / "ouput"
MODEL_OUTPUT_DIR = OUTPUT_DIR / "model"
REPORTS_OUTPUT_DIR = OUTPUT_DIR / "reports"
PREDICTIONS_OUTPUT_DIR = OUTPUT_DIR / "predictions"

# Dataset / training constants
TARGET_COLUMN = "charges"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature groups (used by preprocessing in training scripts)
NUMERIC_FEATURES = ["age", "bmi", "children"]
CATEGORICAL_FEATURES = ["sex", "smoker", "region"]


def ensure_output_dirs() -> None:
    """Create all expected output directories if they do not exist."""
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
