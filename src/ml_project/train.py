"""Train the Iris classifier and write reproducible artifacts."""

import json
from pathlib import Path

from ml_project.data import load_and_split_data
from ml_project.model import build_model, evaluate_model, save_model


def train(output_dir: Path = Path("artifacts")) -> dict:
    """Train, evaluate, and save the model and metrics."""
    x_train, x_test, y_train, y_test = load_and_split_data()
    model = build_model()
    model.fit(x_train, y_train)

    metrics = {
        "accuracy": round(evaluate_model(model, x_test, y_test), 4),
        "test_samples": len(y_test),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, output_dir / "iris_model.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    results = train()
    print(f"Training completed. Accuracy: {results['accuracy']:.2%}")

