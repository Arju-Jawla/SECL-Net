import numpy as np
import pandas as pd
import pytest

from secl_net import data
from secl_net.baselines import persistence


def test_make_sequences_alignment():
    a = np.arange(20, dtype=np.float32)[:, None, None, None] * np.ones((1, 9, 9, 5), np.float32)
    X, y = data.make_sequences(a, seq_len=3, horizon=2)
    assert X.shape == (16, 3, 9, 9, 5) and y.shape == (16, 2, 9, 9)
    assert X[0, -1, 0, 0, 4] == 2 and y[0, 0, 0, 0] == 3 and y[0, 1, 0, 0] == 4


def test_target_dates():
    d = pd.date_range("2023-01-01", "2024-12-31")
    t = data.target_start_dates(d, 5, 3)
    assert t[0] == pd.Timestamp("2023-01-06") and len(t) == len(d) - 5 - 3 + 1


def test_windows_2025_count():
    d = pd.date_range("2024-01-01", "2025-12-31")
    a = np.zeros((len(d), 9, 9, 5), np.float32)
    for H in (1, 7):
        X, y, t = data.windows_2025(a, d, 10, H)
        assert len(X) == 365 - H + 1 and t[0] == pd.Timestamp("2025-01-01")


def test_persistence():
    X = np.random.rand(4, 5, 9, 9, 5).astype(np.float32)
    p = persistence(X, 3)
    assert p.shape == (4, 3, 9, 9) and np.allclose(p[:, 2], X[:, -1, :, :, 4])


@pytest.mark.parametrize("H,n", [(1, 45789), (3, 66687)])
def test_param_count(H, n):
    tf = pytest.importorskip("tensorflow")
    from secl_net.model import build_secl_net
    m = build_secl_net(7, H, 0.1, 1e-3, 1e-4)
    assert m.count_params() == n
    out = m(tf.zeros((2, 7, 9, 9, 5)))
    assert tuple(out.shape) == (2, H, 9, 9, 1)
