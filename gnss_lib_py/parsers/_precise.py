"""Shared window selection for precise orbit and clock products."""

import numpy as np


def _fit_windows(epochs, query, window):
    """Group measurements that share the same local set of product epochs."""
    insertions = np.searchsorted(epochs, query)
    minimum = min(4, window, len(epochs))
    for index in np.unique(insertions[~np.isnan(query)]):
        # The stop is exclusive. Keep four points for a cubic when possible.
        start = min(max(0, index - window // 2), len(epochs) - minimum)
        stop = max(min(len(epochs), index + (window + 1) // 2), minimum)
        yield slice(start, stop), insertions == index


def interpolate_precise(times, samples, query, window, product):
    """Fit local cubics without extrapolating past a product boundary.

    Parameters
    ----------
    times : np.ndarray
        GPS milliseconds for one satellite, possibly from overlapping files.
    samples : np.ndarray
        One row per quantity, in meters, and one column per source epoch.
    query : np.ndarray
        GPS milliseconds in measurement order.
    window : int
        Maximum number of distinct epochs per fit, at least two.
    product : str
        Product identifier for error messages.

    Returns
    -------
    values, rates : np.ndarray
        Values in meters and derivatives in meters per second. A single
        available epoch fixes the value but cannot determine the rate.
    """
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer of at least two epochs")

    # Sort and keep the first record at a shared file boundary.
    epochs, indexes = np.unique(np.atleast_1d(times), return_index=True)
    samples = samples[:, indexes]
    if np.any(query < epochs[0]) or np.any(query > epochs[-1]):
        raise RuntimeError(f"{product} data does not include all measurement times")

    values = np.full((len(samples), len(query)), np.nan)
    rates = np.full_like(values, np.nan)
    if len(epochs) == 1:
        values[:, ~np.isnan(query)] = samples
        return values, rates

    for subset, mask in _fit_windows(epochs, query, window):
        # Work in local seconds so derivatives have units of meters per second.
        x = (epochs[subset] - epochs[subset.start]) / 1000.
        seconds = (query[mask] - epochs[subset.start]) / 1000.
        for row in range(len(samples)):
            poly = np.polynomial.Polynomial.fit(x, samples[row, subset],
                                                deg=min(3, len(x) - 1))
            values[row, mask] = poly(seconds)
            rates[row, mask] = poly.deriv()(seconds)

    return values, rates
