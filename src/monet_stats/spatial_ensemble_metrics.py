"""
Spatial and Ensemble Metrics for Atmospheric Sciences (Aero Protocol Compliant)
"""

from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import xarray as xr

from .utils_stats import (
    _align_ensemble_pair,
    _align_mixed_pair,
    _is_dask_backed,
    _resolve_axis_to_dim,
    _update_history,
    _warn_if_core_chunk_large,
    ensure_single_chunk,
)


def EDS(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    threshold: float,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, Iterable[int]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Extreme Dependency Score (EDS) for rare event detection (Aero Protocol).

    Typical Use Cases
    -----------------
    - Assessing model performance for rare extreme events (e.g., heavy precipitation).
    - Used when traditional scores like CSI or ETS go to zero as the event becomes rarer.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed field.
    mod : xarray.DataArray or numpy.ndarray
        Model field.
    threshold : float
        Event threshold to define the extreme event.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the score (xarray only).
        If None, reduces over all dimensions.
    axis : int or iterable of int, optional
        Axis or axes along which to compute the score (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        Extreme Dependency Score.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.zeros((10, 10)); obs[5, 5] = 1
    >>> mod = np.zeros((10, 10)); mod[5, 5] = 1
    >>> EDS(obs, mod, threshold=0.5)
    1.0
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        obs_bin = obs >= threshold
        mod_bin = mod >= threshold

        mask = obs.notnull() & mod.notnull()
        obs_bin = obs_bin & mask
        mod_bin = mod_bin & mask

        hits = (obs_bin & mod_bin).sum(dim=dim)
        n_obs = obs_bin.sum(dim=dim)
        n_mod = mod_bin.sum(dim=dim)
        n = mask.sum(dim=dim)

        # EDS = log(hits/n) / log(n_obs*n_mod / n^2)
        # Avoid log(0) and division by zero
        # p = n_obs / n, q = n_mod / n
        with np.errstate(divide="ignore", invalid="ignore"):
            eds = xr.where(
                (hits > 0) & (n_obs > 0) & (n_mod > 0), np.log(hits / n) / np.log((n_obs / n) * (n_mod / n)), np.nan
            )

        return _update_history(eds, "Extreme Dependency Score (EDS)")

    # NumPy path
    obs_arr = np.asarray(obs)
    mod_arr = np.asarray(mod)
    mask = ~np.isnan(obs_arr) & ~np.isnan(mod_arr)

    obs_bin = (obs_arr >= threshold) & mask
    mod_bin = (mod_arr >= threshold) & mask

    hits = np.sum(obs_bin & mod_bin, axis=axis)
    n_obs = np.sum(obs_bin, axis=axis)
    n_mod = np.sum(mod_bin, axis=axis)
    n = np.sum(mask, axis=axis)

    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(
            (hits > 0) & (n_obs > 0) & (n_mod > 0), np.log(hits / n) / np.log((n_obs / n) * (n_mod / n)), np.nan
        )
        return res.item() if np.ndim(res) == 0 else res


def CRPS(
    ensemble: Union[xr.DataArray, np.ndarray],
    obs: Union[xr.DataArray, np.ndarray],
    axis: Union[int, str] = 0,
) -> Union[xr.DataArray, np.ndarray]:
    """
    Continuous Ranked Probability Score (CRPS) for ensemble forecasts.

    Supports lazy evaluation via Xarray/Dask.

    Parameters
    ----------
    ensemble : xarray.DataArray or numpy.ndarray
        Ensemble forecasts. If DataArray, should have an ensemble dimension.
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    axis : int or str, optional
        Axis or dimension corresponding to ensemble members. Default is 0.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        CRPS values.

    Examples
    --------
    >>> import numpy as np
    >>> ens = np.array([[1, 2], [2, 3], [3, 4]])
    >>> obs = np.array([2, 3])
    >>> CRPS(ens, obs, axis=0)
    array([0.22222222, 0.22222222])
    """
    ensemble, obs = _align_ensemble_pair(ensemble, obs, axis)

    def _crps_numpy(ens: np.ndarray, observation: np.ndarray, ens_axis: int = 0) -> np.ndarray:
        """
        Core NumPy implementation of CRPS using the energy form.
        CRPS = E|X-y| - 0.5 * E|X-X'|
        """
        n = ens.shape[ens_axis]
        if n == 0:
            return np.nan

        # 1. Mean absolute error part: E|X-y|
        obs_broadcast = np.expand_dims(observation, axis=ens_axis)
        mae = np.mean(np.abs(ens - obs_broadcast), axis=ens_axis)

        # 2. Ensemble spread part: 0.5 * E|X-X'|
        # Optimized O(N log N) spread calculation using sorted weights
        ens_sorted = np.sort(ens, axis=ens_axis)
        i = np.arange(1, n + 1)
        weights = (2 * i - n - 1) / (n * n)

        # Reshape weights for broadcasting
        w_shape = [1] * ens.ndim
        w_shape[ens_axis] = n
        weights = weights.reshape(w_shape)

        spread = np.sum(weights * ens_sorted, axis=ens_axis)

        return mae - spread

    if isinstance(ensemble, xr.DataArray) and isinstance(obs, xr.DataArray):
        # Determine core dimension
        if isinstance(axis, int):
            ens_dim = ensemble.dims[axis]
        else:
            ens_dim = axis

        # Ensemble axis must be single-chunked (allow_rechunk below); warn if huge.
        _warn_if_core_chunk_large(ensemble, [ens_dim])

        res = xr.apply_ufunc(
            _crps_numpy,
            ensemble,
            obs,
            input_core_dims=[[ens_dim], []],
            output_core_dims=[[]],
            kwargs={"ens_axis": -1},
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={"allow_rechunk": True},
        )
        return _update_history(res, "Continuous Ranked Probability Score (CRPS)")

    return _crps_numpy(np.asarray(ensemble), np.asarray(obs), ens_axis=axis)


def spread_error(
    ensemble: Union[xr.DataArray, np.ndarray],
    obs: Union[xr.DataArray, np.ndarray],
    axis: Union[int, str] = 0,
    dim: Optional[Union[str, Iterable[str]]] = None,
    reduce_axis: Optional[Union[int, Iterable[int]]] = None,
) -> Tuple[Any, Any]:
    """
    Spread-Error Relationship for ensemble forecasts (Aero Protocol).

    Typical Use Cases
    -----------------
    - Assessing if the ensemble spread is a good proxy for the forecast error.
    - Ideally, mean spread should equal RMSE of the ensemble mean.

    Parameters
    ----------
    ensemble : xarray.DataArray or numpy.ndarray
        Ensemble forecasts.
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    axis : int or str, optional
        Axis or dimension corresponding to ensemble members. Default is 0.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the mean spread and error (xarray only).
        If None, reduces over all dimensions.
    reduce_axis : int or iterable of int, optional
        Axis or axes along which to compute the mean spread and error (numpy only).

    Returns
    -------
    mean_spread : float, numpy.ndarray, or xarray.DataArray
        Mean ensemble spread.
    mean_error : float, numpy.ndarray, or xarray.DataArray
        Mean absolute error of ensemble mean vs. obs.
    """
    ensemble, obs = _align_ensemble_pair(ensemble, obs, axis)
    if isinstance(ensemble, xr.DataArray) and isinstance(obs, xr.DataArray):
        # Resolve ensemble dimension
        e_dim = axis
        if isinstance(axis, int):
            e_dim = ensemble.dims[axis]

        spread_field = ensemble.std(dim=e_dim)
        ens_mean_field = ensemble.mean(dim=e_dim)
        error_field = abs(ens_mean_field - obs)

        # Average over specified dimensions (or all remaining)
        m_spread = spread_field.mean(dim=dim)
        m_error = error_field.mean(dim=dim)

        return _update_history(m_spread, "Mean Ensemble Spread"), _update_history(m_error, "Mean Ensemble Error")

    # NumPy path
    ens = np.asarray(ensemble, dtype=np.result_type(ensemble, "f4"))
    observation = np.asarray(obs, dtype=np.result_type(obs, "f4"))

    # Mask NaNs in observation across ensemble axis (broadcast mask)
    obs_nan_mask = np.isnan(observation)
    ens_nan_mask = np.any(np.isnan(ens), axis=axis)
    combined_mask = obs_nan_mask | ens_nan_mask

    # Apply mask before std/mean to avoid NaN contamination
    ens_m = np.where(np.expand_dims(combined_mask, axis=axis), np.nan, ens)
    obs_m = np.where(combined_mask, np.nan, observation)

    # Calculate spread and ensemble mean
    spread_f = np.nanstd(ens_m, axis=axis)
    ens_m_f = np.nanmean(ens_m, axis=axis)
    error_f = np.abs(ens_m_f - obs_m)

    # Average over specified axes
    m_spread = np.nanmean(spread_f, axis=reduce_axis)
    m_error = np.nanmean(error_f, axis=reduce_axis)

    if np.ndim(m_spread) == 0:
        return float(m_spread), float(m_error)
    return m_spread, m_error


def BSS(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    threshold: float,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, Iterable[int]]] = None,
) -> Union[xr.DataArray, np.ndarray, float]:
    """
    Brier Skill Score (BSS) for probabilistic forecasts (Aero Protocol).

    Typical Use Cases
    -----------------
    - Evaluating the accuracy of probabilistic binary forecasts relative to climatology.
    - Common in meteorological verification for event occurrence.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed binary outcomes (0 or 1) or continuous values (will be binarized).
    mod : xarray.DataArray or numpy.ndarray
        Forecast probabilities (0 to 1) or continuous values (will be binarized).
    threshold : float
        Threshold for converting values to binary events.
    dim : str or iterable of str, optional
        Dimension(s) along which to compute the score (xarray only).
    axis : int or iterable of int, optional
        Axis or axes along which to compute the score (numpy only).

    Returns
    -------
    xarray.DataArray, numpy.ndarray, or float
        Brier Skill Score.
    """
    obs, mod = _align_mixed_pair(obs, mod)
    if isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray):
        obs, mod = xr.align(obs, mod, join="inner")
        # Binarize if not already
        o_bin = (obs >= threshold).astype(float)
        m_prob = (mod >= threshold).astype(float)

        bs = ((m_prob - o_bin) ** 2).mean(dim=dim)
        obs_clim = o_bin.mean(dim=dim)
        bs_ref = ((obs_clim - o_bin) ** 2).mean(dim=dim)

        res = xr.where(bs_ref != 0, 1.0 - (bs / bs_ref), 0.0)
        return _update_history(res, "Brier Skill Score (BSS)")

    o = np.asarray(obs)
    m = np.asarray(mod)
    o_bin = (o >= threshold).astype(float)
    m_prob = (m >= threshold).astype(float)

    bs = np.nanmean((m_prob - o_bin) ** 2, axis=axis)
    obs_clim = np.nanmean(o_bin, axis=axis)
    if axis is not None:
        # Keep dimensions for subtraction
        obs_clim_kd = np.nanmean(o_bin, axis=axis, keepdims=True)
    else:
        obs_clim_kd = obs_clim

    bs_ref = np.nanmean((obs_clim_kd - o_bin) ** 2, axis=axis)

    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(bs_ref != 0, 1.0 - (bs / bs_ref), 0.0)
        return res.item() if np.ndim(res) == 0 else res


def _sal_numpy(
    obs_2d: np.ndarray,
    mod_2d: np.ndarray,
    threshold: Optional[float] = None,
) -> Tuple[float, float, float]:
    """
    Core NumPy implementation of SAL for a 2D field.

    Parameters
    ----------
    obs_2d : numpy.ndarray
        Observed 2D field.
    mod_2d : numpy.ndarray
        Model 2D field.
    threshold : float, optional
        Threshold for object identification.

    Returns
    -------
    S, A, L : float
        Structure, Amplitude, and Location components.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.random.rand(10, 10)
    >>> mod = np.random.rand(10, 10)
    >>> _sal_numpy(obs, mod)
    """
    import scipy.ndimage as ndi

    # Amplitude (m_obs doubles as the default threshold, computed once)
    m_obs = np.nanmean(obs_2d)
    if threshold is None:
        threshold = m_obs
    m_mod = np.nanmean(mod_2d)
    denom_a = m_mod + m_obs
    A = 2 * (m_mod - m_obs) / denom_a if denom_a != 0 else 0.0

    # Structure + Location from a single labeling per field.
    def field_objects(X):
        mask = threshold <= X
        if not np.any(mask):
            return 0.0, 0.0, np.array([0.0, 0.0]), 0.0
        labeled, n = ndi.label(mask)
        idx = np.arange(1, n + 1)
        masses = ndi.sum(X, labeled, index=idx)
        centers = np.array(ndi.center_of_mass(X, labeled, index=idx))
        # Total mass-weighted center of the field's objects
        c = np.average(centers, axis=0, weights=masses)
        # Spread
        r = np.average(np.linalg.norm(centers - c, axis=1), weights=masses)
        return float(np.max(masses)), float(np.sum(masses)), c, float(r)

    max_mod, sum_mod, c_mod, r_mod = field_objects(mod_2d)
    max_obs, sum_obs, c_obs, r_obs = field_objects(obs_2d)
    denom_s = (max_mod / sum_mod + max_obs / sum_obs) if sum_mod > 0 and sum_obs > 0 else 0
    S = 2 * (max_mod / sum_mod - max_obs / sum_obs) / denom_s if denom_s != 0 else 0.0

    dist = np.linalg.norm(c_mod - c_obs)
    max_dist = np.sqrt(obs_2d.shape[0] ** 2 + obs_2d.shape[1] ** 2)
    L1 = dist / max_dist if max_dist != 0 else 0.0
    L2 = abs(r_mod - r_obs) / max_dist if max_dist != 0 else 0.0
    L = L1 + L2
    return float(S), float(A), float(L)


def SAL(
    obs: Union[xr.DataArray, np.ndarray],
    mod: Union[xr.DataArray, np.ndarray],
    threshold: Optional[float] = None,
    lat_dim: str = "lat",
    lon_dim: str = "lon",
) -> Union[
    Tuple[xr.DataArray, xr.DataArray, xr.DataArray],
    Tuple[np.ndarray, np.ndarray, np.ndarray],
    Tuple[float, float, float],
]:
    """
    Structure-Amplitude-Location (SAL) score for spatial verification (Aero Protocol).

    This implementation is vectorized over non-spatial dimensions using `xarray.apply_ufunc`
    and supports lazy evaluation for dimensions other than the spatial ones.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed field. Should be 2D (lat, lon) or multi-dimensional.
    mod : xarray.DataArray or numpy.ndarray
        Model field.
    threshold : float, optional
        Threshold for object identification. If None, uses mean of observations
        per slice (Lazy-friendly).
    lat_dim : str, optional
        Name of the latitude dimension. Default is 'lat'.
    lon_dim : str, optional
        Name of the longitude dimension. Default is 'lon'.

    Returns
    -------
    S, A, L : xarray.DataArray, numpy.ndarray, or float
        Structure, Amplitude, and Location components.

    Examples
    --------
    >>> import xarray as xr
    >>> import numpy as np
    >>> obs = xr.DataArray(np.random.rand(10, 10, 10), dims=['time', 'lat', 'lon'])
    >>> mod = xr.DataArray(np.random.rand(10, 10, 10), dims=['time', 'lat', 'lon'])
    >>> S, A, L = SAL(obs, mod)
    """
    obs, mod = _align_mixed_pair(obs, mod)
    is_xr = isinstance(obs, xr.DataArray) and isinstance(mod, xr.DataArray)

    if is_xr:
        obs, mod = xr.align(obs, mod, join="inner")
        # Determine spatial dimensions
        if lat_dim not in obs.dims or lon_dim not in obs.dims:
            # Fallback to last two dimensions if lat/lon not found
            spatial_dims = [obs.dims[-2], obs.dims[-1]]
        else:
            spatial_dims = [lat_dim, lon_dim]
    else:
        # For numpy, assume last two dimensions are spatial
        spatial_dims = [-2, -1]

    def _sal_wrapper(o: np.ndarray, m: np.ndarray, t: Optional[float]) -> Tuple[float, float, float]:
        """
        Wrapper for _sal_numpy to be used with xarray.apply_ufunc.

        Parameters
        ----------
        o : numpy.ndarray
            Observed field slice.
        m : numpy.ndarray
            Model field slice.
        t : float, optional
            Threshold.

        Returns
        -------
        Tuple[float, float, float]
            S, A, L components.

        Examples
        --------
        >>> import numpy as np
        >>> o = np.random.rand(10, 10)
        >>> m = np.random.rand(10, 10)
        >>> _sal_wrapper(o, m, 0.5)
        """
        return _sal_numpy(o, m, t)

    if is_xr:
        # SAL needs whole spatial fields per slice: core (spatial) dimensions
        # must be single-chunked (warns if the resulting task is oversized);
        # non-spatial dimensions remain parallel.
        obs = ensure_single_chunk(obs, spatial_dims)  # type: ignore[arg-type]
        mod = ensure_single_chunk(mod, spatial_dims)  # type: ignore[arg-type]

    res_s, res_a, res_l = xr.apply_ufunc(
        _sal_wrapper,
        obs,
        mod,
        threshold,
        input_core_dims=[spatial_dims, spatial_dims, []],
        output_core_dims=[[], [], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float, float],
    )

    if is_xr:
        res_s = _update_history(res_s, "SAL: Structure component")
        res_a = _update_history(res_a, "SAL: Amplitude component")
        res_l = _update_history(res_l, "SAL: Location component")

    return res_s, res_a, res_l


def ensemble_mean(
    ensemble: Union[xr.DataArray, np.ndarray],
    axis: Union[int, str] = 0,
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the ensemble mean.

    Parameters
    ----------
    ensemble : xarray.DataArray or numpy.ndarray
        Ensemble forecasts.
    axis : int or str, optional
        Axis or dimension corresponding to ensemble members. Default is 0.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Ensemble mean.
    """
    if isinstance(ensemble, xr.DataArray):
        dim = axis
        if isinstance(axis, int):
            dim = ensemble.dims[axis]
        res = ensemble.mean(dim=dim)
        return _update_history(res, "Ensemble Mean")
    return np.mean(ensemble, axis=axis)


def ensemble_std(
    ensemble: Union[xr.DataArray, np.ndarray],
    axis: Union[int, str] = 0,
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the ensemble standard deviation.

    Parameters
    ----------
    ensemble : xarray.DataArray or numpy.ndarray
        Ensemble forecasts.
    axis : int or str, optional
        Axis or dimension corresponding to ensemble members. Default is 0.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Ensemble standard deviation.
    """
    if isinstance(ensemble, xr.DataArray):
        dim = axis
        if isinstance(axis, int):
            dim = ensemble.dims[axis]
        res = ensemble.std(dim=dim)
        return _update_history(res, "Ensemble Standard Deviation")
    return np.std(ensemble, axis=axis)


def rank_histogram(
    ensemble: Union[xr.DataArray, np.ndarray],
    obs: Union[xr.DataArray, np.ndarray],
    axis: Union[int, str] = 0,
) -> Union[xr.DataArray, np.ndarray]:
    """
    Calculate the rank histogram counts.

    Parameters
    ----------
    ensemble : xarray.DataArray or numpy.ndarray
        Ensemble forecasts.
    obs : xarray.DataArray or numpy.ndarray
        Observed values.
    axis : int or str, optional
        Axis or dimension corresponding to ensemble members. Default is 0.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Rank histogram counts.

    Examples
    --------
    >>> import numpy as np
    >>> ens = np.array([[1, 2], [2, 3], [3, 4]])
    >>> obs = np.array([2, 3])
    >>> rank_histogram(ens, obs, axis=0)
    array([0., 0., 2., 0.])
    """
    ensemble, obs = _align_ensemble_pair(ensemble, obs, axis)

    def _rank_numpy(ens, observation, ens_axis=0):
        o_exp = np.expand_dims(observation, ens_axis)
        full_ensemble = np.concatenate([ens, o_exp], axis=ens_axis)
        ranks = np.argsort(full_ensemble, axis=ens_axis)
        obs_rank = np.argmax(ranks == ens.shape[ens_axis], axis=ens_axis)
        n_ens = ens.shape[ens_axis]
        hist, _ = np.histogram(obs_rank, bins=np.arange(n_ens + 2))
        return hist.astype(float)

    if isinstance(ensemble, xr.DataArray) and isinstance(obs, xr.DataArray):
        if isinstance(axis, int):
            ens_dim = ensemble.dims[axis]
        else:
            ens_dim = axis

        def _rank_ufunc(ens, observation):
            o_exp = np.expand_dims(observation, -1)
            full_ensemble = np.concatenate([ens, o_exp], axis=-1)
            ranks = np.argsort(full_ensemble, axis=-1)
            return np.argmax(ranks == ens.shape[-1], axis=-1)

        ensemble = ensure_single_chunk(ensemble, [ens_dim])

        obs_rank = xr.apply_ufunc(
            _rank_ufunc,
            ensemble,
            obs,
            input_core_dims=[[ens_dim], []],
            output_core_dims=[[]],
            dask="parallelized",
            output_dtypes=[int],
        )

        n_ens = ensemble.sizes[ens_dim]
        bins = np.arange(n_ens + 2)
        if hasattr(obs_rank.data, "dask"):
            import dask.array as da

            hist, _ = da.histogram(obs_rank.data, bins=bins)
            res = xr.DataArray(hist, dims="rank", coords={"rank": np.arange(n_ens + 1)})
        else:
            hist, _ = np.histogram(obs_rank.data, bins=bins)
            res = xr.DataArray(hist, dims="rank", coords={"rank": np.arange(n_ens + 1)})
        return _update_history(res, "Rank Histogram")

    return _rank_numpy(np.asarray(ensemble), np.asarray(obs), ens_axis=axis)


def reliability_diagram(
    obs: Union[xr.DataArray, np.ndarray],
    mod_prob: Union[xr.DataArray, np.ndarray],
    threshold: float = 0.5,
    n_bins: int = 10,
    dim: Optional[Union[str, Iterable[str]]] = None,
    axis: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
) -> Union[xr.Dataset, Dict[str, np.ndarray]]:
    """
    Compute reliability diagram components (Aero Protocol).

    Typical Use Cases
    -----------------
    - Evaluating the calibration of probabilistic forecasts.
    - Assessing whether the forecast probabilities match the observed frequencies.

    Parameters
    ----------
    obs : xarray.DataArray or numpy.ndarray
        Observed binary outcomes (0 or 1) or continuous values (will be binarized).
    mod_prob : xarray.DataArray or numpy.ndarray
        Forecast probabilities (0 to 1).
    threshold : float, optional
        Threshold for binarizing observations if they are continuous, by default 0.5.
    n_bins : int, optional
        Number of probability bins, by default 10.
    dim : str or iterable of str, optional
        Dimension(s) along which to aggregate (xarray only).
    axis : int, str, or iterable of int or str, optional
        Axis or axes along which to aggregate (numpy only).

    Returns
    -------
    xarray.Dataset or dict
        Reliability diagram components:
        - forecast_prob: Mean forecast probability in each bin.
        - observed_freq: Observed frequency in each bin.
        - bin_counts: Number of samples in each bin.
    """
    obs, mod_prob = _align_mixed_pair(obs, mod_prob)

    def _reliability_numpy(o: np.ndarray, m_p: np.ndarray, bins: int) -> np.ndarray:
        o_bin = (o >= threshold).astype(float)
        m_p = np.clip(m_p, 0, 1)

        bin_edges = np.linspace(0, 1, bins + 1)
        # Use digitize to assign each probability to a bin
        bin_indices = np.digitize(m_p, bin_edges) - 1
        # Handle 1.0 being assigned to bins index
        bin_indices[bin_indices == bins] = bins - 1

        forecast_prob = np.zeros(bins)
        observed_freq = np.zeros(bins)
        bin_counts = np.zeros(bins)

        for i in range(bins):
            mask = bin_indices == i
            count = np.sum(mask)
            if count > 0:
                forecast_prob[i] = np.mean(m_p[mask])
                observed_freq[i] = np.mean(o_bin[mask])
                bin_counts[i] = count
            else:
                forecast_prob[i] = np.nan
                observed_freq[i] = np.nan
                bin_counts[i] = 0

        return np.stack([forecast_prob, observed_freq, bin_counts])

    if isinstance(obs, xr.DataArray) and isinstance(mod_prob, xr.DataArray):
        obs, mod_prob = xr.align(obs, mod_prob, join="inner")
        reduction_dim = _resolve_axis_to_dim(obs, dim if dim is not None else axis)

        if isinstance(reduction_dim, str):
            core_dims = [reduction_dim]
        else:
            core_dims = list(reduction_dim)

        # Decomposable per-bin sums: counts and weighted sums over chunks,
        # so no single-chunk forcing along the reduction dimensions.
        # Binning mirrors the NumPy path: probabilities are clipped to
        # [0, 1], assigned by floor(prob * n_bins) clipped to the last bin,
        # and NaN probabilities fall in the last bin (np.digitize semantics).
        if _is_dask_backed(obs) and _is_dask_backed(mod_prob):
            # One map_blocks pass per chunk (bincount histograms) instead of
            # three reduction trees per bin.
            from .distribution_metrics import _block_rows

            if mod_prob.dims != obs.dims and set(mod_prob.dims) == set(obs.dims):
                mod_prob = mod_prob.transpose(*obs.dims)
            noncore = [d for d in obs.dims if d not in core_dims]
            n_noncore = len(noncore)
            perm = [obs.dims.index(d) for d in noncore] + [obs.dims.index(d) for d in core_dims]
            mod_aligned = mod_prob.data.rechunk(tuple(obs.chunksizes[d] for d in obs.dims))

            def _rel_blk(o_blk, p_blk):
                orows, nb = _block_rows(np.asarray(o_blk), perm, n_noncore)
                prows, _ = _block_rows(np.asarray(p_blk), perm, n_noncore)
                out = np.zeros((orows.shape[0], 3, n_bins))
                for i in range(orows.shape[0]):
                    p = np.clip(prows[i], 0, 1)
                    idx = np.floor(p * n_bins)
                    idx = np.where(np.isnan(p), n_bins - 1, np.clip(idx, 0, n_bins - 1)).astype(int)
                    o_bin_row = (orows[i] >= threshold).astype(float)
                    out[i, 0] = np.bincount(idx, minlength=n_bins)
                    out[i, 1] = np.bincount(idx, weights=p, minlength=n_bins)
                    out[i, 2] = np.bincount(idx, weights=o_bin_row, minlength=n_bins)
                return out.reshape(*nb, 3, n_bins)

            partials_da = obs.data.map_blocks(
                _rel_blk,
                mod_aligned,
                dtype=float,
                new_axis=[n_noncore, n_noncore + 1],
                drop_axis=[obs.dims.index(d) for d in core_dims],
                chunks=tuple(tuple(obs.chunksizes[d]) for d in noncore) + ((3,), (n_bins,)),
            )
            pcoords = {d: obs.coords[d] for d in noncore if d in obs.coords}
            partials = xr.DataArray(
                partials_da,
                dims=[*noncore, "component", "bin"],
                coords={**pcoords, "bin": np.arange(n_bins), "component": np.arange(3)},
            )
            count = partials.isel(component=0)
            prob_sum = partials.isel(component=1)
            obs_sum = partials.isel(component=2)
            ds = xr.Dataset(
                {
                    "forecast_prob": xr.where(count > 0, prob_sum / xr.where(count > 0, count, 1), np.nan),
                    "observed_freq": xr.where(count > 0, obs_sum / xr.where(count > 0, count, 1), np.nan),
                    "bin_counts": count.astype(float),
                }
            )
            ds = ds.assign_coords(bin=np.arange(n_bins))
            return _update_history(ds, "Reliability Diagram")

        o_bin = xr.where(obs >= threshold, 1.0, 0.0)
        prob = mod_prob.clip(0, 1)
        bin_idx = np.floor(prob * n_bins).clip(0, n_bins - 1)
        nan_prob = prob.isnull()

        forecast_prob = []
        observed_freq = []
        bin_counts = []
        for i in range(n_bins):
            in_bin = bin_idx == i
            if i == n_bins - 1:
                in_bin = in_bin | nan_prob
            count = in_bin.sum(dim=core_dims)
            # skipna=False: NaN probabilities in the last bin propagate to a
            # NaN mean forecast probability, matching the NumPy path.
            prob_sum = xr.where(in_bin, prob, 0.0).sum(dim=core_dims, skipna=False)
            obs_sum = xr.where(in_bin, o_bin, 0.0).sum(dim=core_dims)
            bin_counts.append(count.astype(float))
            forecast_prob.append(xr.where(count > 0, prob_sum / xr.where(count > 0, count, 1), np.nan))
            observed_freq.append(xr.where(count > 0, obs_sum / xr.where(count > 0, count, 1), np.nan))

        ds = xr.Dataset(
            {
                "forecast_prob": xr.concat(forecast_prob, dim="bin"),
                "observed_freq": xr.concat(observed_freq, dim="bin"),
                "bin_counts": xr.concat(bin_counts, dim="bin"),
            }
        )
        ds = ds.assign_coords(bin=np.arange(n_bins))
        return _update_history(ds, "Reliability Diagram")

    # NumPy path
    res = _reliability_numpy(np.asarray(obs), np.asarray(mod_prob), n_bins)
    return {"forecast_prob": res[0], "observed_freq": res[1], "bin_counts": res[2]}
