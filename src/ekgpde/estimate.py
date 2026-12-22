from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from ekgpde.differentiation import differentiate
from ekgpde.linear_system import build_linear_system
from ekgpde.solve_least_squares import solve_least_squares
from ekgpde.spectral import finite_difference_derivatives


def polynomial_library(degree: int) -> list[tuple[int, int]]:
    """Exponents (i, j) of the nonlinear terms u^i u'^j with 2 <= i + j <= degree.

    Ordered by degree, then by decreasing power of u, e.g. degree 3 gives
    [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)].

    Args:
        degree: Highest total degree i + j.

    Returns:
        list[tuple[int, int]]: Exponent pairs (i, j).
    """
    return [(i, n - i) for n in range(2, degree + 1) for i in range(n, -1, -1)]


def monomials(exponents: Sequence[tuple[int, int]]) -> list[Callable]:
    """Functions f(u, du) = u^i du^j, one per exponent pair, for `extra_columns`.

    Args:
        exponents: Exponent pairs (i, j).

    Returns:
        list[Callable]: Functions of (u, du), in the same order.
    """
    return [lambda u, du, i=i, j=j: u**i*du**j for i, j in exponents]


def estimate_coefficients(
    signal: npt.NDArray,
    time: npt.NDArray[np.float64],
    order: int,
    polynomial_degree: int = 0,
    extra_columns: Sequence[Callable] = (),
    fixed_column: int | None = None,
    complex_coefficients: bool = False,
) -> tuple[npt.NDArray, float]:
    """Estimate the coefficients of an ODE from a sampled signal.

    Columns are [1, t, ..., t^K, u, u', ..., u^(N), *extra columns], where each
    extra column is computed as f(u, u') from the signal.

    Args:
        signal: Uniformly sampled signal u.
        time: Sample times.
        order: Highest derivative N.
        polynomial_degree: Degree K of the polynomial term.
        extra_columns: Functions f(u, du) giving nonlinear columns, e.g. lambda u, du: u**3.
        fixed_column: Index of the coefficient fixed to 1; defaults to u^(N).
        complex_coefficients: Whether the ODE coefficients are complex.

    Returns:
        coefficients: Estimated coefficients, in the column order above.
        cost: Sum of squared residuals.
    """

    if fixed_column is None:
        fixed_column = polynomial_degree + 1 + order

    u_hat_derivs, _, polynomial_hats = finite_difference_derivatives(
        signal, time, order, polynomial_degree
    )

    if extra_columns:
        dt = time[1] - time[0]
        du = np.array([
            differentiate(signal, i, 1, dt)
            for i in range(len(signal))
        ])

        fft = np.fft.fft if np.iscomplexobj(signal) else np.fft.rfft

        extra_hats = [
            fft(f(signal, du))
            for f in extra_columns
        ]

        u_hat_derivs = np.vstack([u_hat_derivs, *extra_hats])

    A, b = build_linear_system(
        u_hat_derivs,
        polynomial_hats,
        polynomial_degree,
        fixed_column,
        complex_coefficients=complex_coefficients,
    )

    return solve_least_squares(A, b, fixed_column)