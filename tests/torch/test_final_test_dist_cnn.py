"""The CNN / MLP refit of the one-time 2024 test (PyTorch; see tests/conftest.py)."""

import numpy as np
import pytest
from test_cnn import _cfg
from test_final_test_dist import check_part, synthetic_grids, synthetic_panel

from outage.evaluation import final_test_dist as ft
from outage.evaluation.splits import time_split


@pytest.fixture(scope="module")
def refit():
    p = synthetic_panel()
    epochs = {(f"{v}_full_log", s): 3 for v in ("cnn", "mlp") for s in (535, 536)}
    scales = {"cnn_full_log_qavg": "log", "mlp_full_log_qavg": "raw"}
    pred, shifts = ft.cnn_part(p, synthetic_grids(p), epochs, scales, _cfg(seeds=[535, 536]))
    return p, pred, shifts


def test_cnn_part_predicts_every_2024_row_with_ordered_quantiles(refit):
    p, pred, shifts = refit
    names = [f"{v}_full_log_qavg{s}" for v in ("cnn", "mlp") for s in ("", "_cp")]
    check_part(pred, p, names)
    assert shifts.groupby("model")["scale"].first().to_dict() == {
        "cnn_full_log_qavg": "log", "mlp_full_log_qavg": "raw"}  # fmt: skip


def test_cnn_part_refuses_incomplete_patches():
    p = synthetic_panel()
    g = synthetic_grids(p)
    g["coverage"] = np.where(np.arange(len(p)) == time_split(p, final=True).test[0], 0.5, 1.0)
    with pytest.raises(ValueError, match="make grids"):
        ft.cnn_part(p, g, {}, {}, _cfg())
