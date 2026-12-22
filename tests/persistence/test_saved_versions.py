"""
tests/persistence/test_saved_versions.py

Saved models and results record the package versions that wrote them; loading warns,
once, when h2ml or scikit-learn differ, and stays quiet for saves made before this (#132).
"""

from __future__ import annotations

import json
import platform

import numpy as np
import pytest
from loguru import logger
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import h2ml
from h2ml.core.base import TaskType
from h2ml.persistence import versions as versions_mod
from h2ml.persistence.versions import current_versions
from h2ml.pipeline.final_model import DeltaFinalModel, FinalModel
from h2ml.pipeline.pipeline import PipelineResult

FEATURES = ["a", "b"]


@pytest.fixture(autouse=True)
def _fresh_warning_memory():
    versions_mod._warned.clear()
    yield
    versions_mod._warned.clear()


@pytest.fixture
def warnings_logged():
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
    yield messages
    logger.remove(sink)


def _running(monkeypatch, **overrides):
    """Pretend the running environment has other versions than the ones that saved."""
    fake = {**current_versions(), **overrides}
    monkeypatch.setattr(versions_mod, "current_versions", lambda: fake)


def _final_model(task=TaskType.CLASSIFICATION) -> FinalModel:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 2))
    if task == TaskType.CLASSIFICATION:
        est = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, (X[:, 0] > 0).astype(int))
    else:
        est = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, X[:, 0])
    return FinalModel(estimator=est, feature_names=FEATURES, task_type=task)


class TestCurrentVersions:
    def test_records_h2ml_python_and_scikit_learn(self):
        v = current_versions()
        assert v["h2ml"] == h2ml.__version__
        assert v["python"] == platform.python_version()
        assert "scikit-learn" in v and "numpy" in v

    def test_skips_packages_that_are_not_installed(self, monkeypatch):
        monkeypatch.setattr(versions_mod, "TRACKED_PACKAGES", ("h2ml", "not-a-real-package-xyz"))
        assert "not-a-real-package-xyz" not in current_versions()


class TestFinalModel:
    def test_save_records_versions_and_load_returns_them(self, tmp_path, warnings_logged):
        path = tmp_path / "model.pkl"
        _final_model().save(path)
        loaded = FinalModel.load(path)
        assert loaded.versions == current_versions()
        assert warnings_logged == []

    def test_warns_when_scikit_learn_differs(self, tmp_path, monkeypatch, warnings_logged):
        path = tmp_path / "model.pkl"
        _final_model().save(path)
        _running(monkeypatch, **{"scikit-learn": "9.9.9"})
        FinalModel.load(path)
        assert len(warnings_logged) == 1
        assert "scikit-learn" in warnings_logged[0] and "9.9.9" in warnings_logged[0]

    def test_warns_when_h2ml_differs(self, tmp_path, monkeypatch, warnings_logged):
        path = tmp_path / "model.pkl"
        _final_model().save(path)
        _running(monkeypatch, h2ml="9.9.9")
        FinalModel.load(path)
        assert len(warnings_logged) == 1 and "h2ml" in warnings_logged[0]

    def test_other_packages_differing_stay_quiet(self, tmp_path, monkeypatch, warnings_logged):
        path = tmp_path / "model.pkl"
        _final_model().save(path)
        _running(monkeypatch, numpy="0.0.1", python="2.7.0")
        FinalModel.load(path)
        assert warnings_logged == []

    def test_save_from_before_versions_loads_quietly(self, tmp_path, monkeypatch, warnings_logged):
        path = tmp_path / "model.pkl"
        _final_model().save(path)
        path.with_name(path.name + ".versions.json").unlink()
        _running(monkeypatch, h2ml="9.9.9")
        loaded = FinalModel.load(path)
        assert loaded.versions is None
        assert warnings_logged == []

    def test_same_mismatch_warns_once_per_session(self, tmp_path, monkeypatch, warnings_logged):
        for name in ("a.pkl", "b.pkl"):
            _final_model().save(tmp_path / name)
        _running(monkeypatch, **{"scikit-learn": "9.9.9"})
        FinalModel.load(tmp_path / "a.pkl")
        FinalModel.load(tmp_path / "b.pkl")
        assert len(warnings_logged) == 1


class TestDeltaFinalModel:
    def _delta(self) -> DeltaFinalModel:
        return DeltaFinalModel(clf=_final_model(), reg=_final_model(TaskType.REGRESSION))

    def test_save_records_versions_and_load_returns_them(self, tmp_path, warnings_logged):
        self._delta().save(tmp_path / "delta")
        assert json.loads((tmp_path / "delta" / "versions.json").read_text()) == current_versions()
        loaded = DeltaFinalModel.load(tmp_path / "delta")
        assert loaded.versions == current_versions()
        assert warnings_logged == []

    def test_warns_on_mismatch(self, tmp_path, monkeypatch, warnings_logged):
        self._delta().save(tmp_path / "delta")
        _running(monkeypatch, h2ml="9.9.9")
        DeltaFinalModel.load(tmp_path / "delta")
        assert len(warnings_logged) == 1

    def test_save_from_before_versions_loads_quietly(self, tmp_path, monkeypatch, warnings_logged):
        self._delta().save(tmp_path / "delta")
        (tmp_path / "delta" / "versions.json").unlink()
        _running(monkeypatch, h2ml="9.9.9")
        assert DeltaFinalModel.load(tmp_path / "delta").versions is None
        assert warnings_logged == []


class TestPipelineResult:
    def test_save_records_versions_and_load_returns_them(self, tmp_path, warnings_logged):
        PipelineResult(best_model_name="RF").save(tmp_path / "res")
        meta = json.loads((tmp_path / "res" / "metadata.json").read_text())
        assert meta["versions"] == current_versions()
        loaded = PipelineResult.load(str(tmp_path / "res"))
        assert loaded.versions == current_versions()
        assert warnings_logged == []

    def test_warns_on_mismatch(self, tmp_path, monkeypatch, warnings_logged):
        PipelineResult(best_model_name="RF").save(tmp_path / "res")
        _running(monkeypatch, **{"scikit-learn": "9.9.9"})
        PipelineResult.load(str(tmp_path / "res"))
        assert len(warnings_logged) == 1

    def test_save_from_before_versions_loads_quietly(self, tmp_path, monkeypatch, warnings_logged):
        PipelineResult(best_model_name="RF").save(tmp_path / "res")
        meta_path = tmp_path / "res" / "metadata.json"
        meta = json.loads(meta_path.read_text())
        del meta["versions"]
        meta_path.write_text(json.dumps(meta))
        _running(monkeypatch, h2ml="9.9.9")
        assert PipelineResult.load(str(tmp_path / "res")).versions is None
        assert warnings_logged == []
