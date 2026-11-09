"""The make-target scripts run their steps in the right order and honour their flags.
Each step's main() is replaced by a recorder, so this is fast and needs no data."""

import importlib.util

import pytest

from outage import paths


def _load(name):
    spec = importlib.util.spec_from_file_location(name, paths.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def recorder(label):
        return lambda *a, **k: seen.append((label, a))

    from outage.evaluation import bootstrap, robustness
    from outage.models import lgbm_point, naive
    from outage.viz import animate, importance, maps, playback

    for mod in (naive, lgbm_point, bootstrap, robustness, importance, maps, playback, animate):
        monkeypatch.setattr(mod, "main", recorder(mod.__name__.split(".")[-1]))
    return seen


def test_train_runs_baselines_then_lightgbm(calls):
    _load("train_all").main()
    assert [c[0] for c in calls] == ["naive", "lgbm_point"]


@pytest.mark.parametrize(
    "argv, expect", [([], ["bootstrap", "robustness"]), (["--quick"], ["bootstrap"])]
)
def test_experiment_steps(calls, argv, expect):
    _load("run_experiment").main(argv)
    assert [c[0] for c in calls] == expect


@pytest.mark.parametrize(
    "argv, expect",
    [
        ([], ["importance", "maps", "playback", "animate"]),
        (["--no-video"], ["importance", "maps", "playback"]),
    ],
)
def test_figure_steps(calls, monkeypatch, argv, expect):
    mod = _load("make_figures")
    monkeypatch.setattr(mod, "playback_storms", lambda: ["20200804_02", "s1"])
    mod.main(argv)
    assert [c[0] for c in calls] == expect
    # the figure modules get explicit argv, never make_figures' own flags
    assert dict(calls)["playback"] == (["20200804_02", "s1"],)
    assert all(args != (argv,) or not argv for _, args in calls)


def test_train_never_touches_the_test_year():
    src = (paths.ROOT / "scripts" / "train_all.py").read_text()
    assert "final=True" not in src
