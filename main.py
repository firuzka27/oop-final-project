import argparse
import json
from src.config import ExperimentConfig
from src.pipeline import ExperimentFacade


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Запуск воспроизводимого ML-эксперимента"
    )
    parser.add_argument(
        "--model",
        default="logreg",
        choices=["logreg", "rf"],
        help="Модель классификации",
    )
    parser.add_argument(
        "--metric",
        default="accuracy",
        choices=["accuracy", "f1_macro"],
        help="Метрика качества",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random state")
    parser.add_argument(
        "--output", default="artifacts/report.json", help="Путь к файлу отчета"
    )
    args = parser.parse_args()

    config = ExperimentConfig(
        model_name=args.model,
        metric_name=args.metric,
        random_state=args.seed,
        output_path=args.output,
    )

    facade = ExperimentFacade(config)
    result = facade.run()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
