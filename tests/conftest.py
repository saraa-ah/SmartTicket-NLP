import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Application"))
NUM = ["word_count", "char_count", "subject_length", "body_length", "has_subject"]


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def train(root):
    import pandas as pd
    return pd.read_csv(root / "Data/Processed/train_Hadeel_english_corrected.csv.gz")


@pytest.fixture(scope="session")
def test(root):
    import pandas as pd
    return pd.read_csv(root / "Data/Processed/test_Hadeel_model_ready.csv")


@pytest.fixture(scope="session")
def predictor():
    from inference import TicketPredictor
    return TicketPredictor()
