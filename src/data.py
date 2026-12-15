from abc import ABC, abstractmethod
import numpy as np
from sklearn.datasets import load_iris


class ValidationError(ValueError):
    """Ошибка валидации входных данных."""


class DataValidator(ABC):
    """Базовый обработчик в цепочке валидации данных."""

    def __init__(self) -> None:
        self._next_validator: DataValidator | None = None

    def set_next(self, validator: "DataValidator") -> "DataValidator":
        self._next_validator = validator
        return validator

    def validate(self, X: np.ndarray, y: np.ndarray) -> None:
        self._check(X, y)
        if self._next_validator is not None:
            self._next_validator.validate(X, y)

    @abstractmethod
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        pass


class NotEmptyValidator(DataValidator):
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.size == 0 or y.size == 0:
            raise ValidationError("Признаки или целевая переменная пусты.")


class ShapeMatchValidator(DataValidator):
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if X.ndim != 2:
            raise ValidationError(f"Ожидался 2D массив признаков, получено: {X.ndim}D.")
        if len(X) != len(y):
            raise ValidationError(f"Несовпадение длин X ({len(X)}) и y ({len(y)}).")
        if len(np.unique(y)) < 2:
            raise ValidationError("Для классификации требуется минимум 2 класса.")


class FiniteValuesValidator(DataValidator):
    def _check(self, X: np.ndarray, y: np.ndarray) -> None:
        if not np.isfinite(X).all():
            raise ValidationError("Признаки содержат NaN или бесконечные значения.")
        if not np.isfinite(y).all():
            raise ValidationError(
                "Целевая переменная содержит NaN или бесконечные значения."
            )


def build_default_validator() -> DataValidator:
    not_empty = NotEmptyValidator()
    shape_match = ShapeMatchValidator()
    finite_values = FiniteValuesValidator()
    not_empty.set_next(shape_match).set_next(finite_values)
    return not_empty


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    if name == "iris":
        X, y = load_iris(return_X_y=True)
        return np.asarray(X), np.asarray(y)
    raise ValueError(f"Неизвестный датасет: {name}. Доступен: 'iris'.")
