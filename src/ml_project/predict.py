"""Make a prediction with the trained Iris model."""

import argparse
from pathlib import Path

import joblib
from sklearn.datasets import load_iris


def predict(measurements: list[float], model_path: Path) -> str:
    """Predict the Iris species for four flower measurements."""
    if len(measurements) != 4:
        raise ValueError("Exactly four measurements are required.")

    model = joblib.load(model_path)
    class_index = int(model.predict([measurements])[0])
    return str(load_iris().target_names[class_index])


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Predict an Iris flower species.")
    parser.add_argument(
        "measurements",
        nargs=4,
        type=float,
        metavar=("SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/iris_model.joblib"),
        help="Path to the trained model.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    species = predict(arguments.measurements, arguments.model)
    print(f"Predicted species: {species}")

