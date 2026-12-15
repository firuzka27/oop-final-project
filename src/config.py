from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_name: str = "iris"
    model_name: str = "logreg"
    metric_name: str = "accuracy"
    test_size: float = 0.2
    random_state: int = 42
    output_path: str = "artifacts/report.json"
