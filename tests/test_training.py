"""Tests for the end-to-end training pipeline."""

import json

import joblib

from ml_project.train import train


def test_training_creates_valid_artifacts(tmp_path):
    metrics = train(output_dir=tmp_path)

    model_path = tmp_path / "iris_model.joblib"
    metrics_path = tmp_path / "metrics.json"

    assert model_path.exists()
    assert metrics_path.exists()
    assert metrics["accuracy"] >= 0.8
    assert metrics["test_samples"] == 30

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    saved_model = joblib.load(model_path)
    assert saved_metrics == metrics
    assert hasattr(saved_model, "predict")

