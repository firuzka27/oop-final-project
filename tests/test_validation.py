import numpy as np
import pytest
from src.data import ValidationError, build_default_validator


def test_validator_passes_valid_data() -> None:
    validator = build_default_validator()
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    y = np.array([0, 1, 0, 1])
    validator.validate(X, y)


def test_validator_fails_on_empty_data() -> None:
    validator = build_default_validator()
    with pytest.raises(ValidationError, match="пусты"):
        validator.validate(np.array([]), np.array([]))


def test_validator_fails_on_shape_mismatch() -> None:
    validator = build_default_validator()
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0])
    with pytest.raises(ValidationError, match="Несовпадение длин"):
        validator.validate(X, y)


def test_validator_fails_on_nan() -> None:
    validator = build_default_validator()
    X = np.array([[1.0, np.nan], [3.0, 4.0]])
    y = np.array([0, 1])
    with pytest.raises(ValidationError, match="NaN"):
        validator.validate(X, y)
