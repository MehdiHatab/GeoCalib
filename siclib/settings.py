import os
from pathlib import Path

# flake8: noqa
# mypy: ignore-errors
try:
    from settings import DATA_PATH, EVAL_PATH, TRAINING_PATH
except ModuleNotFoundError:
    # Override with env vars so Kaggle / cluster jobs can redirect outputs.
    root = Path(__file__).parent.parent  # top-level directory
    DATA_PATH = Path(os.environ.get("GEOCALIB_DATA_PATH", root / "data"))
    TRAINING_PATH = Path(os.environ.get("GEOCALIB_TRAINING_PATH", root / "outputs/training"))
    EVAL_PATH = Path(os.environ.get("GEOCALIB_EVAL_PATH", root / "outputs/results"))
