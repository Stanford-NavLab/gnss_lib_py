"""Check SP3 and CLK interpolation at the first and last product epochs."""

import numpy as np
import pytest

from gnss_lib_py.navdata.navdata import NavData
from gnss_lib_py.parsers.clk import Clk
from gnss_lib_py.parsers.sp3 import Sp3
from gnss_lib_py.utils.constants import C


def _product(tmp_path, kind, seconds, values):
    """Write positions and clock biases in the native units of each product."""
    path = tmp_path / kind
    lines = []
    for second, value in zip(seconds, values):
        epoch = f"2024 03 20 00 00 {second:11.8f}"
        if kind == "sp3":
            lines.extend([f"*  {epoch}",
                          f"PG01{value/1e3:14.6f}{-value/1e3:14.6f}"
                          f"{2*value/1e3:14.6f}{0:14.6f}"])
        else:
            lines.append(f"AS G01  {epoch}  1  {value/C:.14E}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return Sp3(path) if kind == "sp3" else Clk(path)


def _query(product, seconds, window=6):
    """Query in seconds relative to the earliest product epoch."""
    data = NavData()
    data["gps_millis"] = np.min(product["gps_millis"]) + 1000. * np.array(seconds)
    data["gnss_sv_id"] = np.array(["G01"] * len(data), dtype=object)
    if isinstance(product, Sp3):
        product.interpolate_sp3(data, window=window)
        for name in ("x_sv_m", "vx_sv_mps"):
            np.testing.assert_allclose(data[name.replace("x", "y")], -data[name])
            np.testing.assert_allclose(data[name.replace("x", "z")], 2.*data[name])
        return data["x_sv_m"], data["vx_sv_mps"]
    product.interpolate_clk(data, window=window)
    return data["b_sv_m"], data["b_dot_sv_mps"]


@pytest.mark.parametrize("kind", ["sp3", "clk"])
@pytest.mark.parametrize("window", [4, 5, 6])
def test_precise_edges(tmp_path, kind, window):
    """Reproduce cubic values and rates, including the last source point."""
    t = np.arange(9.)
    product = _product(tmp_path, kind, t, 100 + 2*t - t**2 + t**3)
    times = np.array([8., 0., 4.25, 0.5, 7.5, 8.])
    values, rates = _query(product, times, window)
    np.testing.assert_allclose(values, 100 + 2*times - times**2 + times**3)
    np.testing.assert_allclose(rates, 2 - 2*times + 3*times**2)


@pytest.mark.parametrize("kind", ["sp3", "clk"])
def test_short_product(tmp_path, kind):
    """Two source points determine a line, even within the same second."""
    product = _product(tmp_path, kind, [0., 0.5], [1., 3.])
    np.testing.assert_allclose(np.diff(product["gps_millis"]), [500.])
    values, rates = _query(product, [0., 0.25, 0.5])
    np.testing.assert_allclose(values, [1., 2., 3.])
    np.testing.assert_allclose(rates, [4., 4., 4.])
    with pytest.raises(RuntimeError):
        _query(product, [0.51])
    with pytest.raises(ValueError):
        _query(product, [0.25], window=1)


@pytest.mark.parametrize("kind", ["sp3", "clk"])
def test_single_epoch(tmp_path, kind):
    """A single epoch has a known value and an unknown derivative."""
    product = _product(tmp_path, kind, [2.], [30.])
    value, rate = _query(product, [0.])
    np.testing.assert_allclose(value, 30.)
    assert np.isnan(rate)


@pytest.mark.parametrize("kind", ["sp3", "clk"])
def test_overlapping_products(tmp_path, kind):
    """Do not count a shared boundary epoch twice when fitting a curve."""
    product = _product(tmp_path, kind, [1., 2., 0., 1.], [2., 5., 1., 2.])
    values, rates = _query(product, [2., 0., 0.5])
    np.testing.assert_allclose(values, [5., 1., 1.25])
    np.testing.assert_allclose(rates, [4., 0., 1.], atol=1.e-10)


@pytest.mark.parametrize("kind", ["sp3", "clk"])
def test_missing_query_time(tmp_path, kind):
    """A missing time must neither break nor mask valid range checks."""
    product = _product(tmp_path, kind, [0., 1.], [1., 3.])
    values, rates = _query(product, [np.nan, 0.5])
    np.testing.assert_allclose(values, [np.nan, 2.])
    np.testing.assert_allclose(rates, [np.nan, 2.])
    with pytest.raises(RuntimeError):
        _query(product, [np.nan, -1.])
