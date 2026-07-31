"""Model creation, evaluation, and persistence utilities."""

from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model() -> Pipeline:
    """Create a reproducible classification pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )


def evaluate_model(model: Pipeline, features, labels) -> float:
    """Return classification accuracy."""
    predictions = model.predict(features)
    return float(accuracy_score(labels, predictions))


def save_model(model: Pipeline, output_path: Path) -> None:
    """Save a trained model, creating its output directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

