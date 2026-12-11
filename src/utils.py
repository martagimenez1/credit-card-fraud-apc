import pandas as pd
import matplotlib.pyplot as plt

from config import DATA_PATH, FIG_DIR, TARGET, TIME_COL, TEST_SIZE


def load_data(drop_duplicates=True):
    """Carrega el CSV. Les files duplicades exactes s'eliminen (si n'hi ha) perquè
    no acabin a train i a test alhora (leakage per còpia)."""
    df = pd.read_csv(DATA_PATH)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_data(df):
    """Partició TEMPORAL train/test: les transaccions més antigues (80%) per a train i
    les més noves (20%) per a test. Simula l'ús real (predir el futur) i evita que
    train contingui informació posterior al test. Es fa ABANS d'ajustar res."""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    cut = int(len(df) * (1 - TEST_SIZE))
    train, test = df.iloc[:cut], df.iloc[cut:]
    return (train.drop(columns=[TARGET]), test.drop(columns=[TARGET]),
            train[TARGET], test[TARGET])


def savefig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


def get_scores(estimator, X):
    """Puntuació contínua de la classe positiva (probabilitat o decision_function)."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)
