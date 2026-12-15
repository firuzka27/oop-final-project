from dataclasses import asdict
import json
from pathlib import Path
from typing import Any
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import ExperimentConfig
from src.data import DataValidator, build_default_validator, load_dataset
from src.models import get_model_strategy


class ExperimentFacade:
    """Фасад, инкапсулирующий полный цикл ML-эксперимента."""

    def __init__(
        self,
        config: ExperimentConfig,
        validator: DataValidator | None = None,
    ) -> None:
        self.config = config
        self.validator = validator or build_default_validator()
        self.scaler = StandardScaler()

    def run(self) -> dict[str, Any]:
        # 1. Загрузка данных
        X, y = load_dataset(self.config.dataset_name)

        # 2. Проверка данных
        self.validator.validate(X, y)

        # 3. Воспроизводимое разделение на train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

        # 4. Предобработка (строго fit только на train!)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # 5. Обучение модели (Strategy)
        model = get_model_strategy(self.config.model_name, self.config.random_state)
        model.fit(X_train_scaled, y_train)

        # 6. Оценка качества
        y_pred = model.predict(X_test_scaled)
        metric_value = self._compute_metric(y_test, y_pred)

        # 7. Формирование и сохранение отчета
        report = {
            "status": "success",
            "config": asdict(self.config),
            "model": self.config.model_name,
            "metric": self.config.metric_name,
            "metric_value": round(float(metric_value), 4),
        }
        self._save_report(report)
        return report

    def _compute_metric(self, y_true: Any, y_pred: Any) -> float:
        if self.config.metric_name == "accuracy":
            return float(accuracy_score(y_true, y_pred))
        if self.config.metric_name == "f1_macro":
            return float(f1_score(y_true, y_pred, average="macro"))
        raise ValueError(f"Неизвестная метрика: {self.config.metric_name}")

    def _save_report(self, report: dict[str, Any]) -> None:
        output = Path(self.config.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
