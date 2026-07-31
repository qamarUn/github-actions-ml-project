"""Tests for dataset preparation."""

from ml_project.data import load_and_split_data


def test_split_has_expected_sizes():
    x_train, x_test, y_train, y_test = load_and_split_data()

    assert x_train.shape == (120, 4)
    assert x_test.shape == (30, 4)
    assert len(y_train) == 120
    assert len(y_test) == 30


def test_split_contains_all_three_classes():
    _, _, y_train, y_test = load_and_split_data()

    assert set(y_train) == {0, 1, 2}
    assert set(y_test) == {0, 1, 2}

