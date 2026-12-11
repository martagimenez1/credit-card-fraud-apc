import os
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
# Es poden sobreescriure amb variables d'entorn (útil per provar amb dades sintètiques)
DATA_PATH = Path(os.environ.get("APC_DATA_PATH", ROOT / "data" / "creditcard.csv"))
FIG_DIR = Path(os.environ.get("APC_FIG_DIR", ROOT / "reports" / "figures"))
TARGET = "Class"
TIME_COL = "Time"
TEST_SIZE = 0.2      # últim 20% de les transaccions (en el temps) = test
CV_FOLDS = 5
TUNE_FOLDS = 3       # folds de la cerca d'hiperparàmetres (per cost computacional)
