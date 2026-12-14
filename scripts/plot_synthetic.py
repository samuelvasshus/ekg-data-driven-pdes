import numpy as np
import matplotlib.pyplot as plt

from ekgpde.differentiation import differentiate
from ekgpde.preprocessing import gaussian_smooth
from ekgpde.estimate import estimate_coefficients, polynomial_library, monomials
from ekgpde.synthetic import (
    damped_oscillator,
    coefficients_from_roots,
    linear_ode,
    duffing,
    van_der_pol,
    fitzhugh_nagumo,
    simulate,
    add_noise,
)


def simulate_ode(system: str, relative_std: float = 0.0, seed: int = 0):
    """Simulate a system, drop the transient and add noise.

    The true equation is given as linear coefficients for [1, u, u', ..., u^(N)]
    and nonlinear coefficients {(i, j): value} for the terms u^i u'^j.

    Returns:
        time, signal, true_linear, true_nonlinear, order
    """
    sampling_rate = 128.0

    if system == "damped_oscillator":
        alpha, w, offset = 0.5, 2*np.pi, 0.3
        a_0 = -offset*(alpha**2 + w**2)
        fun, y0, args = damped_oscillator, [1.0, 0.0], (alpha, w, a_0)
        duration, transient = 20.0, 0.0
        order = 2
        true_linear = [a_0, alpha**2 + w**2, 2*alpha, 1.0]
        true_nonlinear = {}

    elif system == "linear_ode":
        roots = [-0.5 + 2j*np.pi, -0.5 - 2j*np.pi, -1.0]
        coefficients, offset = coefficients_from_roots(roots), 0.3
        a_0 = -offset*coefficients[0]
        fun, y0, args = linear_ode, [1.0, 0.0, 0.0], (coefficients, a_0)
        duration, transient = 20.0, 0.0
        order = 3
        true_linear = [a_0, *coefficients]
        true_nonlinear = {}

    elif system == "duffing":
        delta, omega, beta = 0.1, 2*np.pi, 40.0
        fun, y0, args = duffing, [1.0, 0.0], (delta, omega, beta)
        duration, transient = 20.0, 0.0
        order = 2
        true_linear = [0.0, omega**2, delta, 1.0]
        true_nonlinear = {(3, 0): beta}

    elif system == "van_der_pol":
        mu, omega = 1.0, 2*np.pi
        fun, y0, args = van_der_pol, [2.0, 0.0], (mu, omega)
        duration, transient = 20.0, 2.0
        order = 2
        true_linear = [0.0, omega**2, -mu*omega, 1.0]
        true_nonlinear = {(2, 1): mu*omega}

    elif system == "fitzhugh_nagumo":
        # Observed v, with w eliminated. Period ~40 time units at k = 1.
        a, b, epsilon, current, k = 0.7, 0.8, 0.08, 0.5, 1.0
        fun, y0, args = fitzhugh_nagumo, [0.0, 0.0], (a, b, epsilon, current, k)
        duration, transient = 300.0, 100.0
        order = 2
        true_linear = [k**2*epsilon*(a - b*current), k**2*epsilon*(1 - b), -k*(1 - epsilon*b), 1.0]
        true_nonlinear = {(3, 0): k**2*epsilon*b/3, (2, 1): k}

    time, states = simulate(fun, y0, duration, sampling_rate, args)
    keep = time >= transient
    signal = add_noise(states[0][keep], relative_std, seed)

    return time[keep] - transient, signal, true_linear, true_nonlinear, order


def equation_rhs(coefficients, order, extra_columns):
    """Right-hand side for `simulate`: the equation solved for u^(N), with y = [u, ..., u^(N-1)]."""
    def rhs(t, y):
        terms = [1.0, *y, 0.0, *(f(y[0], y[1]) for f in extra_columns)]
        return [*y[1:], -np.dot(coefficients, terms)/coefficients[order + 1]]
    return rhs


def analyze_ode(system: str, relative_std: float = 0, sigma: float | None = None,
                library: str = "full", degree: int = 3):
    """Estimate the coefficients of `system`, print the errors and plot both equations.

    library: "linear" (no nonlinear terms), "known" (the system's true terms)
    or "full" (all terms up to `degree`).
    """
    time, signal, true_linear, true_nonlinear, order = simulate_ode(system, relative_std)
    dt = time[1] - time[0]

    exponents = {"linear": [], "known": list(true_nonlinear), "full": polynomial_library(degree)}[library]
    extra_columns = monomials(exponents)
    true_coefficients = np.array([*true_linear, *(true_nonlinear.get(e, 0.0) for e in exponents)])
    names = ["1", *(f"u^({n})" for n in range(order + 1)), *(f"u^{i} u'^{j}" for i, j in exponents)]

    if sigma:
        signal = gaussian_smooth(signal, sigma, int(np.ceil(3*sigma)))

    estimated_coefficients, cost = estimate_coefficients(signal, time, order, extra_columns=extra_columns)
    true_coefficients = true_coefficients/true_coefficients[order + 1]

    print(f"System: {system}, library {library}, noise {relative_std:g}, sigma {sigma}, cost {cost:.3g}")
    print(f"{'column':>10} {'true':>12} {'estimated':>12} {'abs error':>12} {'rel error':>10}")
    for name, true, estimated in zip(names, true_coefficients, estimated_coefficients):
        error = abs(estimated - true)
        relative = f"{error/abs(true):.2%}" if true != 0 else "-"
        print(f"{name:>10} {true:>12.4f} {estimated:>12.4f} {error:>12.2e} {relative:>10}")

    # Simulate both equations from the same initial state
    y0 = [differentiate(signal, 0, n, dt) for n in range(order)]
    _, true_states = simulate(equation_rhs(true_coefficients, order, extra_columns), y0, time[-1] + dt, 1/dt)

    plt.figure(figsize=(14, 5))
    plt.plot(time, signal, label="Observed signal", color="lightgray", linewidth=3)
    plt.plot(time, true_states[0], label="True equation")
    try:
        _, estimated_states = simulate(equation_rhs(estimated_coefficients, order, extra_columns), y0, time[-1] + dt, 1/dt)
        plt.plot(time, estimated_states[0], label="Estimated equation", linestyle="--")
    except RuntimeError:
        print("The estimated equation blows up when simulated.")
    plt.title(f"{system}: true vs estimated equation ({library} library)")
    plt.xlabel("Time")
    plt.ylabel("u")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    analyze_ode("van_der_pol", library="linear") #linear, known, full
