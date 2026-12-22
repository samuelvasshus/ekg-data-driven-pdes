import numpy as np
import numpy.typing as npt
from scipy.signal.windows import tukey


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

def taper_and_pad(
    time_series: npt.NDArray[np.float64],
    alpha: float,
    n_zeros: int,
) -> npt.NDArray[np.float64]:
    """Multiply by a Tukey window and append zeros.

    Args:
        time_series: Uniformly sampled signal u.
        alpha: Fraction of the interval used by the two ramps together (0 = no window).
        n_zeros: Number of zeros added at the end.

    Returns:
        npt.NDArray[np.float64]: w*u followed by n_zeros zeros.
    """
    return np.pad(time_series*tukey(len(time_series), alpha, sym=False), (0, n_zeros))
