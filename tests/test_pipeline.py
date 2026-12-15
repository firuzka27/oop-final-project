from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.config import ExperimentConfig
from src.pipeline import ExperimentFacade


def test_pipeline_end_to_end_and_reproducibility(tmp_path: Path) -> None:
    report_1 = tmp_path / "rep1.json"
    report_2 = tmp_path / "rep2.json"

    cfg1 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(report_1))
    cfg2 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(report_2))

    res1 = ExperimentFacade(cfg1).run()
    res2 = ExperimentFacade(cfg2).run()

    assert res1["status"] == "success"
    assert res1["metric_value"] == res2["metric_value"]
    assert 0.8 <= res1["metric_value"] <= 1.0
    assert report_1.exists()


def test_no_data_leakage_in_scaler(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        test_size=0.2, random_state=42, output_path=str(tmp_path / "rep.json")
    )
    facade = ExperimentFacade(cfg)

    with patch.object(
        facade.scaler, "fit_transform", wraps=facade.scaler.fit_transform
    ) as mock_fit:
        facade.run()
        mock_fit.assert_called_once()
        passed_X_train = mock_fit.call_args[0][0]
        assert isinstance(passed_X_train, np.ndarray)
        assert len(passed_X_train) == 120
