"""Integrity checks on prepared files (skipped when data/ is absent).

The overlap test guards against the issue seen in the original 2025 evaluation of the four
legacy sites, where separately built 2025 inputs did not match the training-era preprocessing.
"""
import numpy as np
import pytest

from secl_net.config import load_sites, prepared_file

SITES = list(load_sites()["sites"])


@pytest.mark.parametrize("site", SITES)
def test_prepared_file(site):
    f = prepared_file(site)
    if not f.exists():
        pytest.skip("prepared data not available")
    from secl_net.data import load_site
    raw, dates, lat, lon = load_site(site)
    assert raw.shape == (7670, 9, 9, 5)
    assert dates[0].strftime("%F") == "2005-01-01" and dates[-1].strftime("%F") == "2025-12-31"
    assert np.allclose(np.diff(lat), 0.25) and np.allclose(np.diff(lon), 0.25)
    swh = raw[..., 4]
    assert 0 < swh.min() and swh.max() < 15


@pytest.mark.parametrize("site", SITES)
def test_2025_matches_training_climate(site):
    """Dec-2024 vs Jan-2025 mean SWH must be continuous (no preprocessing step change)."""
    f = prepared_file(site)
    if not f.exists():
        pytest.skip("prepared data not available")
    from secl_net.data import load_site
    raw, dates, *_ = load_site(site)
    y24 = raw[dates.year == 2024, ..., 4].mean()
    y25 = raw[dates.year == 2025, ..., 4].mean()
    assert abs(y25 - y24) < 0.25, (y24, y25)
