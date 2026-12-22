import numpy as np
import numpy.typing as npt


def build_linear_system(
    u_hat_derivs: npt.NDArray[np.complex128],
    polynomial_hats: npt.NDArray[np.complex128],
    polynomial_degree: int,
    fixed_column: int,
    complex_coefficients: bool = False,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Build the least-squares system for the ODE coefficients.

    Columns of A are [F(1), F(t), ..., F(t^degree), F(u), F(u'), ...], one row
    per frequency.

    Args:
        u_hat_derivs: Rows F(u), F(u'), ..., from spectral.py.
        polynomial_hats: Rows F(1), F(t), ..., from spectral.py.
        polynomial_degree: Degree of the right-hand side polynomial.
        fixed_column: Index, in the column order above, of the coefficient fixed to 1.
        complex_coefficients: If True, solve a genuinely complex least-squares problem.

    Returns:
        A: Real or complex matrix, with the fixed column removed.
        b: Real or complex right-hand side.
    """
    number_of_terms = polynomial_degree + 1 + len(u_hat_derivs)
    number_of_frequencies = len(u_hat_derivs[0])
    A = np.zeros((number_of_terms, number_of_frequencies), dtype=np.complex128)

    for k in range(polynomial_degree + 1):
        A[k, :] = polynomial_hats[k]

    for n in range(len(u_hat_derivs)):
        A[polynomial_degree + 1 + n, :] = u_hat_derivs[n]

    A = np.transpose(A)  # one row per frequency, one column per term

    # Complex coefficients: solve a genuinely complex least-squares problem
    if complex_coefficients:
        b = -A[:, fixed_column].copy()
        A = np.delete(A, fixed_column, axis=1)

        return A, b

    # Real coefficients: stack real and imaginary parts
    A_real = np.vstack([A.real, A.imag])

    # fix final coef to 1 and move to rhs side of equation
    b_real = -A_real[:, fixed_column].copy()
    A_real = np.delete(A_real, fixed_column, axis=1)

    return A_real, b_real