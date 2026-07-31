"""Dataset loading and splitting utilities."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_and_split_data(test_size: float = 0.2, random_state: int = 42):
    """Load Iris data and return a stratified train/test split."""
    dataset = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.target,
    )
    return x_train, x_test, y_train, y_test

