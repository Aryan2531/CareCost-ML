from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
PROOF_DIR = ROOT / "proofs"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"

REGRESSION_TARGET = "annual_claim_k"
CLASSIFICATION_TARGET = "hospitalised"
RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 5

for directory in (OUTPUT_DIR, MODEL_DIR, PROOF_DIR):
    directory.mkdir(parents=True, exist_ok=True)
