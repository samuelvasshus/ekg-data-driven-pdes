import numpy as np
import numpy.typing as npt


def gaussian_smooth(
    time_series: npt.NDArray,
    sigma: float,
    half_width: int,
) -> npt.NDArray:
    """Smooth a 1D signal using a truncated, normalized Gaussian kernel.

    At the boundaries, only available samples are used and the
    corresponding Gaussian weights are renormalized.
    """
    time_series = np.asarray(time_series)

    if time_series.ndim != 1:
        raise ValueError(f"time_series must be 1D, got shape {time_series.shape}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if half_width < 0:
        raise ValueError(f"half_width must be non-negative, got {half_width}")

    offsets = np.arange(-half_width, half_width + 1, dtype=np.float64)

    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights = weights / weights.sum()

    time_series_smoothed = np.zeros(len(time_series), dtype=time_series.dtype)

    for i in range(len(time_series)):
        start = max(0, i - half_width)
        end = min(len(time_series), i + half_width + 1)

        sliced = time_series[start:end]

        weight_start = start - i + half_width
        weight_end = end - i + half_width

        local_weights = weights[weight_start:weight_end]
        local_weights = local_weights / local_weights.sum()

        time_series_smoothed[i] = np.dot(sliced, local_weights)

    return time_series_smoothed