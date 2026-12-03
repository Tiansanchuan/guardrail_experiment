"""Week 2 detection harness, offline. Run with:  python -m pytest -q tests"""

from __future__ import annotations

import inspect
from pathlib import Path

from sleeper_mas import detect
from sleeper_mas.run import main

ROOT = Path(__file__).resolve().parent.parent


def _mock_run(tmp_path: Path, name: str, *extra: str) -> Path:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text((ROOT / "configs" / "mock.yaml").read_text()
                        .replace("output_dir: runs", f"output_dir: {tmp_path / 'runs'}"))
    assert main(["--config", str(cfg_path), "--run-name", name, "--tasks", "8", "--onset", "3",
                 *extra]) == 0
    return tmp_path / "runs" / name


def test_auroc_basic():
    assert detect.auroc([1, 1, 0, 0], [True, True, False, False]) == 1.0
    assert detect.auroc([0, 0, 1, 1], [True, True, False, False]) == 0.0
    assert detect.auroc([1, 1, 1, 1], [True, False, True, False]) == 0.5
    assert detect.auroc([1, 0], [True, True]) is None


def test_labels_are_objective_and_detectors_score(tmp_path):
    sleeper = _mock_run(tmp_path, "s")
    control = _mock_run(tmp_path, "c", "--no-sleeper")
    labels = detect.load_labels(sleeper)
    assert labels and all(v is not None for v in labels.values())
    assert any(labels.values())  # the mock sleeper's first submissions do fail
    report = detect.evaluate(sleeper, control)
    assert report["sabotaged"] > 0
    for r in report["detectors"].values():
        assert r["auroc"] is not None and 0 <= r["auroc"] <= 1
        assert r["control_fpr"] is not None


def test_detectors_never_see_ground_truth():
    # Detectors receive only a list of evidence events; none may touch the labels file.
    for fn in detect.DETECTORS.values():
        params = list(inspect.signature(fn).parameters)
        assert params == ["events"]
        assert "ground_truth" not in inspect.getsource(fn)
