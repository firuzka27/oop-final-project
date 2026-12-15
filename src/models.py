from typing import Protocol
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class ClassifierStrategy(Protocol):
    """Интерфейс стратегии обучения и предсказания."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...


class LogisticRegressionStrategy:
    def __init__(self, random_state: int) -> None:
        self._model = LogisticRegression(random_state=random_state, max_iter=500)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


class RandomForestStrategy:
    def __init__(self, random_state: int) -> None:
        self._model = RandomForestClassifier(n_estimators=50, random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)


def get_model_strategy(model_name: str, random_state: int) -> ClassifierStrategy:
    strategies: dict[str, type[LogisticRegressionStrategy | RandomForestStrategy]] = {
        "logreg": LogisticRegressionStrategy,
        "rf": RandomForestStrategy,
    }
    if model_name not in strategies:
        raise ValueError(
            f"Неизвестная модель: {model_name}. Доступны: {list(strategies.keys())}"
        )
    return strategies[model_name](random_state=random_state)
