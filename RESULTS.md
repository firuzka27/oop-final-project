# Результаты запусков экспериментов

Ниже приведены логи выполнения пайплайна для разных моделей и параметров на датасете **Iris**.

## 1. Запуск по умолчанию (`LogisticRegression`, `seed=42`)

**Команда:**
```bash
uv run --with scikit-learn --with numpy python main.py --model logreg --metric accuracy --seed 42 --output artifacts/report.json
```

**Вывод в консоль:**
```json
{
  "status": "success",
  "config": {
    "dataset_name": "iris",
    "model_name": "logreg",
    "metric_name": "accuracy",
    "test_size": 0.2,
    "random_state": 42,
    "output_path": "artifacts/report.json"
  },
  "model": "logreg",
  "metric": "accuracy",
  "metric_value": 0.9333
}
```

## 2. Запуск с моделью `RandomForest` (`f1_macro`, `seed=123`)

**Команда:**
```bash
uv run --with scikit-learn --with numpy python main.py --model rf --metric f1_macro --seed 123 --output artifacts/rf_report.json
```

**Вывод в консоль:**
```json
{
  "status": "success",
  "config": {
    "dataset_name": "iris",
    "model_name": "rf",
    "metric_name": "f1_macro",
    "test_size": 0.2,
    "random_state": 123,
    "output_path": "artifacts/rf_report.json"
  },
  "model": "rf",
  "metric": "f1_macro",
  "metric_value": 0.9666
}
```

## 3. Прогон тестов (`pytest`)

**Команда:**
```bash
uv run --with scikit-learn --with numpy --with pytest pytest -v
```

**Результат:**
```text
tests/test_pipeline.py::test_pipeline_end_to_end_and_reproducibility PASSED
tests/test_pipeline.py::test_no_data_leakage_in_scaler PASSED
tests/test_validation.py::test_validator_passes_valid_data PASSED
tests/test_validation.py::test_validator_fails_on_empty_data PASSED
tests/test_validation.py::test_validator_fails_on_shape_mismatch PASSED
tests/test_validation.py::test_validator_fails_on_nan PASSED

============================== 6 passed in 0.42s ==============================
```
