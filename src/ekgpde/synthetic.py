from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp


def damped_oscillator(
    t: float,
    y: npt.NDArray[np.float64],
    alpha: float,
    w: float,
    a_0: float,
) -> list[float]:
    """Damped oscillator with constant term, as a first-order system.

    u'' + 2*alpha*u' + (alpha^2 + w^2)*u + a_0 = 0, with y = [u, u'].
    Roots are -alpha +- i*w; the signal settles around -a_0/(alpha^2 + w^2).

    Args:
        t: Time (unused).
        y: State [u, u'].
        alpha: Decay rate, in 1/s.
        w: Angular frequency of the oscillation, in rad/s.
        a_0: Constant term.

    Returns:
        list[float]: [u', u''].
    """
    return [y[1], -2*alpha*y[1] - (alpha**2 + w**2)*y[0] - a_0]


def coefficients_from_roots(roots: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Coefficients [c_0, ..., c_N] of the monic polynomial with the given roots.

    Args:
        roots: Characteristic roots; complex roots must come in conjugate pairs.

    Returns:
        npt.NDArray[np.float64]: [c_0, ..., c_N], lowest order first, c_N = 1.
    """
    coefficients = np.poly(roots)[::-1]
    if np.max(np.abs(np.imag(coefficients))) > 1e-9:
        raise ValueError("complex roots must come in conjugate pairs")
    return np.array(np.real(coefficients), dtype = np.float64)


def linear_ode(
    t: float,
    y: npt.NDArray[np.float64],
    coefficients: npt.NDArray[np.float64],
    a_0: float = 0.0,
) -> list[float]:
    """Linear ODE of order N, as a first-order system.

    c_0*u + c_1*u' + ... + c_N*u^(N) + a_0 = 0, with y = [u, u', ..., u^(N-1)].

    Args:
        t: Time (unused).
        y: State [u, ..., u^(N-1)].
        coefficients: [c_0, ..., c_N], c_N != 0.
        a_0: Constant term.

    Returns:
        list[float]: [u', ..., u^(N)].
    """
    highest = -(np.dot(coefficients[:-1], y) + a_0) / coefficients[-1]
    return [*y[1:], highest]


def duffing(
    t: float,
    y: npt.NDArray[np.float64],
    delta: float,
    omega: float,
    beta: float,
) -> list[float]:
    """Duffing oscillator, as a first-order system.

    u'' + delta*u' + omega^2*u + beta*u^3 = 0, with y = [u, u'].

    Args:
        t: Time (unused).
        y: State [u, u'].
        delta: Damping.
        omega: Small-amplitude angular frequency, in rad/s.
        beta: Cubic stiffness; beta = 0 gives a linear oscillator.

    Returns:
        list[float]: [u', u''].
    """
    return [y[1], -delta*y[1] - omega**2*y[0] - beta*y[0]**3]


def van_der_pol(
    t: float,
    y: npt.NDArray[np.float64],
    mu: float = 1.0,
    omega: float = 1.0,
) -> list[float]:
    """Van der Pol oscillator, as a first-order system.

    u'' - mu*omega*(1 - u^2)*u' + omega^2*u = 0, with y = [u, u'].
    omega = 1 is the standard form; larger omega speeds it up.

    Args:
        t: Time (unused).
        y: State [u, u'].
        mu: Nonlinearity strength.
        omega: Time scaling, in rad/s.

    Returns:
        list[float]: [u', u''].
    """
    return [y[1], mu*omega*(1 - y[0]**2)*y[1] - omega**2*y[0]]


def fitzhugh_nagumo(
    t: float,
    y: npt.NDArray[np.float64],
    a: float = 0.7,
    b: float = 0.8,
    epsilon: float = 0.08,
    current: float = 0.5,
    k: float = 1.0,
) -> list[float]:
    """FitzHugh-Nagumo model, as a first-order system.

    v' = k*(v - v^3/3 - w + I),  w' = k*epsilon*(v + a - b*w), with y = [v, w].
    Defaults are the classic parameters, which give periodic spiking.

    Args:
        t: Time (unused).
        y: State [v, w].
        a, b, epsilon: Model parameters.
        current: External input I.
        k: Time scaling.

    Returns:
        list[float]: [v', w'].
    """
    v, w = y
    return [k*(v - v**3/3 - w + current), k*epsilon*(v + a - b*w)]


def simulate(
    fun: Callable[..., npt.NDArray[np.float64]],
    y0: npt.NDArray[np.float64],
    duration: float,
    sampling_rate: float,
    args: tuple = (),
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Integrate an ODE system on a uniform time grid.

    Args:
        fun: Right-hand side, called as fun(t, y, *args).
        y0: Initial state.
        duration: Length of the simulation, in seconds.
        sampling_rate: Samples per second.
        args: Extra arguments passed to `fun`.

    Returns:
        time: Sample times, shape (n_samples,).
        states: States at those times, shape (len(y0), n_samples); row 0 is the signal.
    """
    time = np.arange(0.0, duration, 1.0/sampling_rate)
    solution = solve_ivp(
        fun,
        t_span=(time[0], time[-1]),
        y0=y0,
        t_eval=time,
        args=args,
        rtol=1e-10,
        atol=1e-12,
    )
    if not solution.success:
        raise RuntimeError(f"solve_ivp failed: {solution.message}")

    return solution.t, solution.y



def add_noise(
    signal: npt.NDArray,
    relative_std: float,
    seed: int | None = None,
) -> npt.NDArray:
    """Add independent Gaussian noise.

    For complex signals, the real and imaginary components each receive
    noise relative to their own standard deviation.
    """
    signal = np.asarray(signal)

    if relative_std < 0:
        raise ValueError("relative_std must be non-negative")

    if relative_std == 0:
        return signal.copy()

    rng = np.random.default_rng(seed)

    if np.iscomplexobj(signal):
        # Scale the noise separately for each component.
        noise_real = (
            relative_std
            * np.std(signal.real)
            * rng.standard_normal(signal.shape)
        )

        noise_imag = (
            relative_std
            * np.std(signal.imag)
            * rng.standard_normal(signal.shape)
        )

        return (
            signal.real + noise_real
            + 1j * (signal.imag + noise_imag)
        )

    # Real-valued signal
    noise = (
        relative_std
        * np.std(signal)
        * rng.standard_normal(signal.shape)
    )

    return signal + noise
