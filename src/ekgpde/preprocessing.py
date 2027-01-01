import numpy as np
import numpy.typing as npt
from scipy.signal.windows import tukey


def gaussian_smooth(
    time_series: npt.NDArray,
    sigma: float,
    half_width: int,
    trim_edges: bool = False,
) -> npt.NDArray:
    """Smooth a 1D real or complex signal with a truncated Gaussian kernel.

    Args:
        time_series: Uniformly sampled signal.
        sigma: Standard deviation of the kernel, in samples.
        half_width: Number of samples used on each side.
        trim_edges: If True, drop the first and last half_width samples, which
            are smoothed against padded values. The caller must shorten the
            time array to match.

    Returns:
        npt.NDArray: Smoothed signal, 2*half_width samples shorter if
            trim_edges is True.
    """

    time_series = np.asarray(time_series)

    if time_series.ndim != 1:
        raise ValueError(
            f"time_series must be 1D, got {time_series.shape}"
        )

    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    if half_width < 0:
        raise ValueError(
            f"half_width must be non-negative, got {half_width}"
        )

    if trim_edges and len(time_series) <= 2 * half_width:
        raise ValueError(
            f"time_series needs more than {2 * half_width} samples "
            f"when trim_edges is True, got {len(time_series)}"
        )

    offsets = np.arange(
        -half_width,
        half_width + 1,
        dtype=np.float64,
    )

    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()

    time_series_padded = np.pad(
        time_series,
        pad_width=half_width,
        mode="edge",
    )

    dtype = np.result_type(time_series.dtype, np.float64)

    time_series_smoothed = np.zeros(
        len(time_series),
        dtype=dtype,
    )

    for i in range(len(time_series)):
        sliced = time_series_padded[
            i:i + 2 * half_width + 1
        ]

        time_series_smoothed[i] = np.dot(sliced, weights)

    if trim_edges:
        return time_series_smoothed[
            half_width:len(time_series_smoothed) - half_width
        ]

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
