"""Tests for visualizations.

"""

__authors__ = "D. Knowles"
__date__ = "22 Jun 2022"

import pytest

import plotly.graph_objects as go
import gnss_lib_py.utils.file_operations as fo
from gnss_lib_py.visualizations import plot_map

def test_plot_map(gtruth, state_estimate):
    """Test for plotting map.

    Parameters
    ----------
    gtruth : AndroidGroundTruth2021
        Instance of AndroidGroundTruth2021 for testing
    state_estimate : gnss_lib_py.navdata.navdata.NavData
        Estimated receiver position in ECEF frame in meters and the
        estimated receiver clock bias also in meters as an instance of
        the NavData class with shape (4 x # unique timesteps) and
        the following rows: x_rx_m, y_rx_m, z_rx_m, b_rx_m.

    """

    fig = plot_map.plot_map(gtruth, state_estimate, save=False)
    assert isinstance(fig, go.Figure)
    assert fig.layout.map.style == "carto-voyager"

    # Test custom map_style and legacy mapbox_style
    fig_custom = plot_map.plot_map(gtruth, state_estimate, map_style="carto-positron", save=False)
    assert fig_custom.layout.map.style == "carto-positron"

    fig_legacy = plot_map.plot_map(gtruth, state_estimate, mapbox_style="carto-darkmatter", save=False)
    assert fig_legacy.layout.map.style == "carto-darkmatter"

    figs = plot_map.plot_map(gtruth, state_estimate,sections=3, save=False)
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert fig.layout.map.style == "carto-voyager"

    with pytest.raises(TypeError) as excinfo:
        plot_map.plot_map([], state_estimate, save=False)
    assert "NavData" in str(excinfo.value)
    assert "Input" in str(excinfo.value)

    for row in ["lat_rx_wls_deg","lon_rx_wls_deg"]:
        state_removed = state_estimate.remove(rows=row)
        with pytest.raises(KeyError) as excinfo:
            plot_map.plot_map(gtruth, state_removed, save=False)
        assert row.replace("rx_wls","*") in str(excinfo.value)
        assert "Missing" in str(excinfo.value)

    for row in ["lat_rx_wls_deg","lon_rx_wls_deg"]:
        state_double = state_estimate.copy()
        state_double[row.replace("rx","2")] = state_double[row]
        with pytest.raises(KeyError) as excinfo:
            plot_map.plot_map(gtruth, state_double, save=False)
        assert row.replace("rx_wls","*") in str(excinfo.value)
        assert "More than 1" in str(excinfo.value)


def test_plot_map_save_kaleido(gtruth, state_estimate, tmp_path):
    """Test static PNG export of plot_map via Kaleido.

    Parameters
    ----------
    gtruth : AndroidGroundTruth2021
        Instance of AndroidGroundTruth2021 for testing.
    state_estimate : gnss_lib_py.navdata.navdata.NavData
        Estimated receiver state NavData instance.
    tmp_path : pathlib.Path
        Temporary output directory.

    """
    out_path = tmp_path / "map_export.png"
    try:
        fig = plot_map.plot_map(gtruth, state_estimate, save=True,
                                fname=out_path, map_style="white-bg",
                                width=400, height=300)
    except RuntimeError as err:
        if "Chrome" in str(err) or "plotly_get_chrome" in str(err):
            pytest.skip("Google Chrome not available for Kaleido image export")
        raise

    assert isinstance(fig, go.Figure)
    assert out_path.exists()
    content = out_path.read_bytes()
    assert content.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(content) > 100


def test_plot_map_save_paths_and_zoom_fallback(gtruth, state_estimate,
                                               tmp_path, monkeypatch):
    """Test _save_plotly path handling, zoom fallback, and error propagation.

    Parameters
    ----------
    gtruth : AndroidGroundTruth2021
        Instance of AndroidGroundTruth2021 for testing.
    state_estimate : gnss_lib_py.navdata.navdata.NavData
        Estimated receiver state NavData instance.
    tmp_path : pathlib.Path
        Temporary working directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture.

    """
    monkeypatch.chdir(tmp_path)

    class _InlineProcess:
        """In-process stand-in for multiprocessing.Process in unit tests."""

        def __init__(self, target, name=None, args=()):
            self._target = target
            self.name = name
            self._args = args
            self.exitcode = None
            self._alive = False

        def start(self):
            """Execute target inline and record exitcode."""
            try:
                self._target(*self._args)
                self.exitcode = 0
            except Exception: # pylint: disable=broad-exception-caught
                self.exitcode = 1

        def join(self, timeout=None):
            """No-op join."""

        def is_alive(self):
            """Return alive flag."""
            return self._alive

        def terminate(self):
            """Mark process terminated."""
            self._alive = False
            self.exitcode = -15

    monkeypatch.setattr(plot_map, "Process", _InlineProcess)

    def fake_write_image(_self, file, **_kwargs):
        with open(file, "wb") as handle:
            handle.write(b"PNG")

    monkeypatch.setattr(go.Figure, "write_image", fake_write_image)

    # Single figure saved to default results/<timestamp> directory with prefix
    plot_map.plot_map(gtruth, state_estimate, save=True, prefix="run1")
    expected_single = tmp_path / "results" / fo.TIMESTAMP / "run1_map.png"
    assert expected_single.exists()

    # Multiple section figures saved with trailing-underscore prefix
    plot_map.plot_map(gtruth, state_estimate, sections=2, save=True, prefix="sec_")
    for name in ["sec_map_full.png", "sec_map_section_1.png", "sec_map_section_2.png"]:
        assert (tmp_path / "results" / fo.TIMESTAMP / name).exists()

    # Explicit list of filenames for multi-section output
    explicit_paths = [tmp_path / f"custom_{idx}.png" for idx in range(3)]
    plot_map.plot_map(gtruth, state_estimate, sections=2, save=True,
                      fname=explicit_paths)
    for path in explicit_paths:
        assert path.exists()

    # Title sanitization (spaces and dots) when fnames=None and titles=str
    fig = go.Figure()
    plot_map._save_plotly(fig, titles="my.map title", fnames=None)
    assert (tmp_path / "results" / fo.TIMESTAMP / "mymap_title.png").exists()

    # 180s timeout retry when a child process hangs on the first attempt
    hang_state = {"calls": 0}

    class _HangingOnceProcess(_InlineProcess):
        """Simulate a hung child process on the first attempt."""

        def start(self):
            hang_state["calls"] += 1
            if hang_state["calls"] == 1:
                self._args[-1].close()
                self._alive = True
            else:
                super().start()

    monkeypatch.setattr(plot_map, "Process", _HangingOnceProcess)
    timeout_out = tmp_path / "after_timeout.png"
    plot_map._save_plotly(fig, fnames=timeout_out)
    assert hang_state["calls"] == 2
    assert timeout_out.exists()

    # Non-zero exit code without a piped Python exception (e.g., SIGKILL) raises RuntimeError
    class _CrashedProcess(_InlineProcess):
        """Simulate a child process dying with non-zero exitcode and empty pipe."""

        def start(self):
            self._args[-1].close()
            self.exitcode = -9

    monkeypatch.setattr(plot_map, "Process", _CrashedProcess)
    with pytest.raises(RuntimeError, match="exited with code -9"):
        plot_map._save_plotly(fig, fnames=tmp_path / "crashed.png")

    monkeypatch.setattr(plot_map, "Process", _InlineProcess)

    # Zoom-out retry for layout.map.zoom
    attempts = {"count": 0}

    def flaky_map_write(_self, file, **_kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ValueError("zoom too high")
        with open(file, "wb") as handle:
            handle.write(b"OK")

    monkeypatch.setattr(go.Figure, "write_image", flaky_map_write)
    map_fig = go.Figure(go.Scattermap(lat=[37.4], lon=[-122.1]))
    map_fig.update_layout(map={"zoom": 5})
    out_map = tmp_path / "zoom_map.png"
    plot_map._write_plotly(map_fig, out_map, 400, 300)
    assert map_fig.layout.map.zoom == 4
    assert out_map.exists()

    # ValueError re-raised when zoom drops below 1 and when no zoom exists
    def always_value_error(_self, _file, **_kwargs):
        raise ValueError("unrecoverable")

    monkeypatch.setattr(go.Figure, "write_image", always_value_error)
    low_map = go.Figure(go.Scattermap(lat=[37.4], lon=[-122.1]))
    low_map.update_layout(map={"zoom": 1})
    with pytest.raises(ValueError, match="unrecoverable"):
        plot_map._write_plotly(low_map, tmp_path / "fail1.png", 400, 300)

    plain_fig = go.Figure()
    with pytest.raises(ValueError, match="unrecoverable"):
        plot_map._write_plotly(plain_fig, tmp_path / "fail2.png", 400, 300)

    # RuntimeError (e.g., ChromeNotFoundError / Kaleido missing) propagates cleanly
    def chrome_missing(_self, _file, **_kwargs):
        raise RuntimeError("Kaleido requires Google Chrome to be installed")

    monkeypatch.setattr(go.Figure, "write_image", chrome_missing)
    with pytest.raises(RuntimeError, match="Google Chrome"):
        plot_map.plot_map(gtruth, state_estimate, save=True,
                          fname=tmp_path / "missing_chrome.png")
