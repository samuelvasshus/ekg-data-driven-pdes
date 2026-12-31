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

_SUPERSCRIPTS = str.maketrans(
    "0123456789-",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁻",
)


def _format_scalar(value, latex=False):
    value = complex(value)

    if abs(value.imag) < 1e-10:
        return f"{value.real:.4g}"

    if latex:
        return (
            f"{value.real:.4g}"
            f"{value.imag:+.4g}\\,\\mathrm{{i}}"
        )

    return f"{value.real:.4g}{value.imag:+.4g}i"


def _derivative_name(order):
    if order == 0:
        return "u", "u"

    if order == 1:
        return "u′", "u'"

    if order == 2:
        return "u″", "u''"

    return f"u⁽{order}⁾", f"u^{{({order})}}"


def _format_monomial(exponents, latex=False):
    variables = (
        ("u", "u"),
        ("u′", "u'"),
        ("u″", "u''"),
    )

    factors = []

    for index, (power, variable) in enumerate(
        zip(exponents, variables)
    ):
        if power == 0:
            continue

        terminal_name, latex_name = variable

        if power == 1:
            factor = latex_name if latex else terminal_name

        elif latex:
            if index == 0:
                factor = f"{latex_name}^{{{power}}}"
            else:
                factor = f"({latex_name})^{{{power}}}"

        else:
            if index == 0:
                factor = (
                    terminal_name
                    + str(power).translate(_SUPERSCRIPTS)
                )
            else:
                factor = (
                    f"({terminal_name})"
                    + str(power).translate(_SUPERSCRIPTS)
                )

        factors.append(factor)

    return (r"\," if latex else "·").join(factors)


def _format_equation_lines(
    coefficients,
    names,
    latex=False,
    terms_per_line=4,
):
    terms = []

    for coefficient, name in zip(coefficients, names):

        if abs(coefficient) < 1e-12:
            continue

        formatted = _format_scalar(coefficient, latex)

        if latex:
            terms.append(
                rf"\left({formatted}\right){name}"
            )
        else:
            terms.append(
                f"({formatted}){name}"
            )

    if not terms:
        return ["0"]

    return [
        " + ".join(terms[i:i + terms_per_line])
        for i in range(0, len(terms), terms_per_line)
    ]

def simulate_ode(
    system: str,
    relative_std: float = 0.0,
    seed: int = 0,
    *,
    coefficients=None,
    a_0=None,
    y0=None,
    nonlinear_coefficients=None,
    duration: float = 20.0,
    sampling_rate: float = 128.0,
):
    """Simulate a system, drop the transient and add noise.

    The true equation is given as linear coefficients for [1, u, u', ..., u^(N)]
    and nonlinear coefficients {(i, j): value} for the terms u^i u'^j.

    Returns:
        time, signal, true_linear, true_nonlinear, order
    """

    if system == "damped_oscillator":
        alpha, w, offset = 0.5, 2*np.pi, 0.3
        a_0 = -offset*(alpha**2 + w**2)
        fun, y0, args = damped_oscillator, [1.0, 0.0], (alpha, w, a_0)
        duration, transient = 20.0, 0.0
        order = 2
        true_linear = [a_0, alpha**2 + w**2, 2*alpha, 1.0]
        true_nonlinear = {}

    elif system == "linear_ode":
        if coefficients is None:
            roots = [-0.5 + 2j*np.pi, -0.5 - 2j*np.pi, -1.0]
            coefficients = coefficients_from_roots(roots)

            offset = 0.3
            if a_0 is None:
                a_0 = -offset*coefficients[0]

        elif a_0 is None:
            a_0 = 0.0

        coefficients = np.asarray(coefficients)

        if coefficients.ndim != 1 or len(coefficients) < 2:
            raise ValueError("coefficients must be a 1D array with at least two elements")

        if coefficients[-1] == 0:
            raise ValueError("The coefficient of the highest derivative cannot be zero")

        order = len(coefficients) - 1

        # Preserve complex dtype if any input is complex
        dtype = np.result_type(
            coefficients.dtype,
            np.asarray(a_0).dtype,
            np.asarray(y0).dtype if y0 is not None else np.float64,
        )

        coefficients = coefficients.astype(dtype)
        a_0 = np.asarray(a_0, dtype=dtype).item()

        if y0 is None:
            y0 = np.zeros(order, dtype=dtype)
            y0[0] = 1.0
        else:
            y0 = np.asarray(y0, dtype=dtype)

        if y0.shape != (order,):
            raise ValueError(f"y0 must contain {order} initial values")

        fun, y0, args = linear_ode, y0, (coefficients, a_0)
        transient = 0.0
        true_linear = [a_0, *coefficients]
        true_nonlinear = {}

    elif system == "quadratic_ode":
        if coefficients is None:
            coefficients = [4.0, 0.6, 1.0]

        if a_0 is None:
            a_0 = 0.0

        if nonlinear_coefficients is None:
            nonlinear_coefficients = {(2, 0): 0.2}

        coefficients = np.asarray(coefficients)
        nonlinear_coefficients = dict(nonlinear_coefficients)

        if coefficients.ndim != 1 or len(coefficients) != 3:
            raise ValueError("quadratic_ode requires three linear coefficients")

        if coefficients[-1] == 0:
            raise ValueError("The coefficient of the highest derivative cannot be zero")

        order = 2

        # Preserve complex dtype if any input is complex
        dtype = np.result_type(
            coefficients.dtype,
            np.asarray(a_0).dtype,
            np.asarray(y0).dtype if y0 is not None else np.float64,
            *[np.asarray(value).dtype for value in nonlinear_coefficients.values()],
        )

        coefficients = coefficients.astype(dtype)
        a_0 = np.asarray(a_0, dtype=dtype).item()

        if y0 is None:
            y0 = np.array([1.0, 0.0], dtype=dtype)
        else:
            y0 = np.asarray(y0, dtype=dtype)

        if y0.shape != (order,):
            raise ValueError("y0 must contain two initial values")

        true_linear = [a_0, *coefficients]
        true_nonlinear = {
            exponent: np.asarray(value, dtype=dtype).item()
            for exponent, value in nonlinear_coefficients.items()
        }

        exponents = list(true_nonlinear)
        extra_columns = monomials(exponents)

        all_coefficients = np.asarray(
            [
                *true_linear,
                *(true_nonlinear[e] for e in exponents),
            ],
            dtype=dtype,
        )

        fun = equation_rhs(all_coefficients, order, extra_columns)
        args = ()
        transient = 0.0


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
    """Construct the first-order system corresponding to the ODE."""

    def rhs(t, y):

        linear_terms = [1.0, *y, 0.0]

        if order == 2:
            # Here u'' is the highest derivative, so it must be
            # collected into the denominator.

            extra_at_zero = np.asarray([
                f(y[0], y[1], 0.0)
                for f in extra_columns
            ])

            extra_at_one = np.asarray([
                f(y[0], y[1], 1.0)
                for f in extra_columns
            ])

            nonlinear_coefficients = coefficients[order + 2:]

            numerator = np.dot(
                coefficients[:order + 2],
                linear_terms,
            )

            denominator = coefficients[order + 1]

            if extra_columns:
                numerator += np.dot(
                    nonlinear_coefficients,
                    extra_at_zero,
                )

                denominator += np.dot(
                    nonlinear_coefficients,
                    extra_at_one - extra_at_zero,
                )

            if abs(denominator) < 1e-12:
                raise RuntimeError(
                    "The coefficient multiplying u'' "
                    "is zero or nearly zero."
                )

            highest = -numerator / denominator

        else:
            # For higher-order equations, u'' is already a state
            # variable rather than the highest derivative.
            ddu = y[2] if order >= 3 else 0.0

            extra_values = [
                f(y[0], y[1], ddu)
                for f in extra_columns
            ]

            terms = [*linear_terms, *extra_values]

            highest = (
                -np.dot(coefficients, terms)
                / coefficients[order + 1]
            )

        return [*y[1:], highest]

    return rhs


def analyze_ode(
    system: str,
    relative_std: float = 0,
    sigma: float | None = None,
    half_width: int | None = None,
    library: str = "full",
    degree: int = 3,
    *,
    coefficients=None,
    a_0=None,
    initial_state=None,
    nonlinear_coefficients=None,
    duration: float = 20.0,
    sampling_rate: float = 128.0,
    complex_coefficients: bool | None = None,
    plot_axes=None,
    plot_label: str | None = None,
    plot_true: bool = True,
):
    """Estimate coefficients of an ODE and compare true and estimated solutions.

    library:
        "linear": no nonlinear terms
        "known": only the system's true nonlinear terms
        "full": all polynomial terms up to degree
    """

    time, signal, true_linear, true_nonlinear, order = simulate_ode(
        system,
        relative_std,
        coefficients=coefficients,
        a_0=a_0,
        y0=initial_state,
        nonlinear_coefficients=nonlinear_coefficients,
        duration=duration,
        sampling_rate=sampling_rate,
    )

    dt = time[1] - time[0]

    if complex_coefficients is None:
        complex_coefficients = np.iscomplexobj(signal)

    exponents = {
        "linear": [],
        "known": list(true_nonlinear),
        "u_squared": [(2, 0)],
        "quadratic": [
            (2, 0),
            (1, 1),
            (0, 2),
        ],
        "quadratic_with_second_derivative": [
            (2, 0),
            (1, 1),
            (0, 2),
            (1, 0, 1),
        ],
        "full": polynomial_library(degree),
    }[library]

    extra_columns = monomials(exponents)

    true_coefficients = np.array([
        *true_linear,
        *(true_nonlinear.get(e, 0.0) for e in exponents),
    ])

    derivative_names = [
        _derivative_name(n)
        for n in range(order + 1)
    ]

    terminal_names = [
        "1",
        *(name[0] for name in derivative_names),
        *(_format_monomial(e) for e in exponents),
    ]

    latex_names = [
        "1",
        *(name[1] for name in derivative_names),
        *(_format_monomial(e, latex=True) for e in exponents),
    ]

    names = terminal_names

    if sigma is not None:
        if half_width is None:
            half_width = int(np.ceil(3*sigma))

        signal = gaussian_smooth(signal, sigma, half_width, trim_edges=True)
        time = time[half_width:half_width + len(signal)]

    
    estimated_coefficients, cost = estimate_coefficients(
        signal,
        time,
        order,
        extra_columns=extra_columns,
        complex_coefficients=complex_coefficients,
    )

    # Normalize the true equation so that the highest derivative has coefficient 1
    true_coefficients = true_coefficients / true_coefficients[order + 1]

    def format_coefficient(value):
        return _format_scalar(value)
    print(
        f"System: {system}, library: {library}, "
        f"noise: {relative_std:g}, sigma: {sigma}, cost: {cost:.3g}"
    )

    print(f"{'column':>12} {'true':>18} {'estimated':>18} {'abs error':>12}")

    for name, true, estimated in zip(names, true_coefficients, estimated_coefficients):
        error = abs(estimated - true)

        print(
            f"{name:>12} "
            f"{format_coefficient(true):>18} "
            f"{format_coefficient(estimated):>18} "
            f"{error:>12.2e}"
        )

    print("\nTrue differential equation:")
    for line in _format_equation_lines(true_coefficients, terminal_names):
        print("    " + line)

    print("\nEstimated differential equation:")
    for line in _format_equation_lines(estimated_coefficients, terminal_names):
        print("    " + line)



    # Estimate initial state from the observed signal
    y0 = np.asarray(
        [differentiate(signal, 0, n, dt) for n in range(order)],
        dtype=np.result_type(signal.dtype, np.float64),
    )

    # Simulate the true equation
    _, true_states = simulate(
        equation_rhs(true_coefficients, order, extra_columns),
        y0,
        len(time)*dt,
        1/dt,
    )

    # Simulate the estimated equation
    estimated_states = None

    try:
        _, estimated_states = simulate(
            equation_rhs(estimated_coefficients, order, extra_columns),
            y0,
            len(time)*dt,
            1/dt,
        )
    except RuntimeError:
        print("The estimated equation blows up when simulated.")

    
    # Plot real and imaginary parts separately when the signal is complex.
    components = [("Real part", np.real)]

    if np.iscomplexobj(signal):
        components.append(("Imaginary part", np.imag))

    if plot_label is None:
        plot_label = f"{relative_std:.1%} noise"

    # Create a new figure when no external axes are supplied.
    # Otherwise, draw on the axes supplied by the test script.
    own_figure = plot_axes is None

    if own_figure:
        fig, axes = plt.subplots(
            len(components),
            1,
            figsize=(14, 4 * len(components)),
            sharex=True,
        )
        axes = np.atleast_1d(axes)

    else:
        axes = np.atleast_1d(plot_axes).ravel()

        if len(axes) != len(components):
            raise ValueError(
                f"Expected {len(components)} plot axes, got {len(axes)}."
            )

        fig = axes[0].figure

    # Use different line styles for the two noise levels.
    observed_style = "-" if relative_std == 0 else ":"
    estimated_style = "--" if relative_std == 0 else "-."

    for ax, (component_label, component) in zip(axes, components):

        ax.plot(
            time,
            component(signal),
            linewidth=1.8,
            linestyle=observed_style,
            label=f"Observed ({plot_label})",
        )

        if plot_true:
            ax.plot(
                time,
                component(true_states[0]),
                linewidth=2,
                label="True equation",
            )

        if estimated_states is not None:
            ax.plot(
                time,
                component(estimated_states[0]),
                linewidth=1.8,
                linestyle=estimated_style,
                label=f"Estimated ({plot_label})",
            )

        ax.set_ylabel(component_label)
        ax.grid(True)
        ax.legend()

    axes[-1].set_xlabel("Time (s)")

    # Keep the equation annotation when analyze_ode creates its own figure.
    # For combined figures, the equations are still printed in the terminal.
    if own_figure:

        fig.suptitle(
            f"{system}: true vs estimated equation ({library} library) "
            f"| Noise: {plot_label}",
            y=0.995,
        )

        true_equation_lines = _format_equation_lines(
            true_coefficients, latex_names, latex=True
        )

        estimated_equation_lines = _format_equation_lines(
            estimated_coefficients, latex_names, latex=True
        )

        equation_text = [
            "True equation:",
            *[f"${line}$" for line in true_equation_lines],
            "Estimated equation:",
            *[f"${line}$" for line in estimated_equation_lines],
        ]

        fig.text(
            0.02,
            0.94,
            "\n".join(equation_text),
            horizontalalignment="left",
            verticalalignment="top",
            fontsize=9,
            bbox={
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "lightgray",
            },
        )

        plt.tight_layout(rect=(0, 0, 1, 0.70))
        plt.show()


    return estimated_coefficients, cost

def analyze_ode_old(system: str, relative_std: float = 0, sigma: float | None = None,
                library: str = "full", degree: int = 3):
    """Estimate the coefficients of `system`, print the errors and plot both equations.

    library: "linear" (no nonlinear terms), "known" (the system's true terms)
    or "full" (all terms up to `degree`).
    """
    time, signal, true_linear, true_nonlinear, order = simulate_ode(system, relative_std)
    dt = time[1] - time[0]

    exponents = {
        "linear": [],
        "known": list(true_nonlinear),
        "u_squared": [(2, 0)],
        "quadratic": [(2, 0), (1, 1), (0, 2)],
        "full": polynomial_library(degree),
    }[library]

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
