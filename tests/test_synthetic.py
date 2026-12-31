import matplotlib.pyplot as plt
import numpy as np

from ekgpde.differentiation import differentiate
from ekgpde.estimate import estimate_coefficients, monomials
from ekgpde.preprocessing import gaussian_smooth
from ekgpde.synthetic import add_noise, simulate
from scripts.plot_synthetic import (
    _derivative_name,
    _format_monomial,
    equation_rhs,
    simulate_ode,
)


# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

NOISE_LEVEL = 0.05  # relative to the standard deviation of the signal
SEED = 0

# Smoothing before estimation, in samples. Only used on the noisy data.
SMOOTHING_SIGMA = 12.0
SMOOTHING_HALF_WIDTH = 36  # 3*sigma, so the Gaussian is not cut off

DURATION = 8.0
SAMPLING_RATE = 128.0

# Figure layout, in inches
HEADER_HEIGHT = 2.65  # title, equations and coefficient table above the plots
TABLE_TOP = 1.4       # distance from the top of the figure to the table
TABLE_ROW_HEIGHT = 0.26
PLOT_HEIGHT = 3.4


# ---------------------------------------------------------------------
# Linear ODE tests
# ---------------------------------------------------------------------

linear_tests = [
    {
        "name": "Real coefficients, no constant",
        "coefficients": [4.0, 0.6, 1.0],
        "a_0": 0.0,
        "initial_state": [1.0, 0.0],
        "complex_coefficients": False,
    },
    {
        "name": "Real coefficients, with constant",
        "coefficients": [4.0, 0.6, 1.0],
        "a_0": -0.8,
        "initial_state": [1.0, 0.0],
        "complex_coefficients": False,
    },
    {
        "name": "Complex coefficients, no constant",
        "coefficients": [2.0 - 1.0j, 3.0 - 0.5j, 1.0],
        "a_0": 0.0 + 0.0j,
        "initial_state": [1.0 + 0.2j, 0.0 + 0.1j],
        "complex_coefficients": True,
    },
    {
        "name": "Complex coefficients, with constant",
        "coefficients": [2.0 - 1.0j, 3.0 - 0.5j, 1.0],
        "a_0": -0.5 + 0.0j,
        "initial_state": [1.0 + 0.2j, 0.0 + 0.1j],
        "complex_coefficients": True,
    },
]


# ---------------------------------------------------------------------
# Quadratic ODE tests
# ---------------------------------------------------------------------

quadratic_tests = [
    {
        "name": "Real coefficients, u² only",
        "system": "quadratic_ode",
        "library": "u_squared",
        "coefficients": [4.0, 0.6, 1.0],
        "a_0": 0.0,
        "initial_state": [1.0, 0.0],
        "nonlinear_coefficients": {
            (2, 0): 0.2,
        },
        "complex_coefficients": False,
    },
    {
        "name": "Complex coefficients, u² only",
        "system": "quadratic_ode",
        "library": "u_squared",
        "coefficients": [4.0 - 0.2j, 0.6 - 0.05j, 1.0],
        "a_0": 0.0 + 0.0j,
        "initial_state": [1.0 + 0.2j, 0.0 + 0.1j],
        "nonlinear_coefficients": {
            (2, 0): 0.2 + 0.05j,
        },
        "complex_coefficients": True,
    },
    {
        "name": "Real coefficients, all quadratic terms",
        "system": "quadratic_ode",
        "library": "quadratic",
        "coefficients": [4.0, 0.6, 1.0],
        "a_0": 0.0,
        "initial_state": [1.0, 0.0],
        "nonlinear_coefficients": {
            (2, 0): 0.2,
            (1, 1): 0.05,
            (0, 2): 0.05,
        },
        "complex_coefficients": False,
    },
    {
        "name": "Complex coefficients, all quadratic terms",
        "system": "quadratic_ode",
        "library": "quadratic",
        "coefficients": [4.0 - 0.2j, 0.6 - 0.05j, 1.0],
        "a_0": 0.0 + 0.0j,
        "initial_state": [1.0 + 0.2j, 0.0 + 0.1j],
        "nonlinear_coefficients": {
            (2, 0): 0.2 + 0.05j,
            (1, 1): 0.05 - 0.02j,
            (0, 2): 0.05 + 0.01j,
        },
        "complex_coefficients": True,
    },
]


# ---------------------------------------------------------------------
# Quadratic ODE tests including u*u''
# ---------------------------------------------------------------------

quadratic_second_derivative_tests = [
    {
        "name": "Complex coefficients, all quadratic terms plus u*u'', no constant",
        "system": "quadratic_ode",
        "library": "quadratic_with_second_derivative",
        "coefficients": [4.0 - 0.2j, 0.6 - 0.05j, 1.0],
        "a_0": 0.0 + 0.0j,
        "initial_state": [1.0 + 0.2j, 0.0 + 0.1j],
        "nonlinear_coefficients": {
            (2, 0): 0.2 + 0.05j,
            (1, 1): 0.05 - 0.02j,
            (0, 2): 0.05 + 0.01j,
            (1, 0, 1): 0.05 + 0.01j,
        },
        "complex_coefficients": True,
    },
    {
        "name": "Complex coefficients, all quadratic terms plus u*u'', with constant",
        "system": "quadratic_ode",
        "library": "quadratic_with_second_derivative",
        "coefficients": [4.0 - 0.2j, 0.6 - 0.05j, 1.0],
        "a_0": -0.5 + 0.0j,
        "initial_state": [1.0 + 0.2j, 0.0 + 0.1j],
        "nonlinear_coefficients": {
            (2, 0): 0.2 + 0.05j,
            (1, 1): 0.05 - 0.02j,
            (0, 2): 0.05 + 0.01j,
            (1, 0, 1): 0.05 + 0.01j,
        },
        "complex_coefficients": True,
    },
]


# ---------------------------------------------------------------------
# Writing equations and coefficients
# ---------------------------------------------------------------------

def format_coefficient(value, decimals=2):
    """Write a real or complex coefficient as rounded text, e.g. 2.17 - 1.26i."""
    value = complex(value)

    # Adding 0.0 turns -0.0 into 0.0
    real = round(value.real, decimals) + 0.0
    imag = round(value.imag, decimals) + 0.0

    if imag == 0:
        return f"{real:.{decimals}f}"

    sign = "+" if imag > 0 else "-"
    return f"{real:.{decimals}f} {sign} {abs(imag):.{decimals}f}i"


def format_equation(coefficients, order, exponents):
    """Write an ODE as text for a figure, with coefficients rounded to 3 decimals.

    Args:
        coefficients: Coefficients of [1, u, u', ..., u^(order), *nonlinear terms].
        order: Order of the ODE.
        exponents: Exponents of the nonlinear terms, in the same order.

    Returns:
        str: The equation in matplotlib math text, e.g. 4.000 u + 0.600 u' + u'' = 0.
    """
    names = [
        "",
        *(_derivative_name(n)[1] for n in range(order + 1)),
        *(_format_monomial(e, latex=True) for e in exponents),
    ]

    terms = []

    for coefficient, name in zip(coefficients, names, strict=True):
        value = complex(coefficient)

        # Skip terms that are zero when rounded to 3 decimals
        if abs(value.real) < 5e-4 and abs(value.imag) < 5e-4:
            continue

        if value == 1 and name:
            terms.append(name)
            continue

        if abs(value.imag) >= 5e-4:
            number = rf"({value.real:.3f}{value.imag:+.3f}\,\mathrm{{i}})"
        elif value.real < 0:
            number = f"({value.real:.3f})"
        else:
            number = f"{value.real:.3f}"

        terms.append(rf"{number}\,{name}")

    return "$" + " + ".join(terms) + " = 0$"


# ---------------------------------------------------------------------
# Estimating the ODE
# ---------------------------------------------------------------------

def estimate_ode(signal, time, order, exponents, complex_coefficients, smooth):
    """Estimate the ODE from a signal and simulate the result.

    Args:
        signal: Sampled signal, with or without noise.
        time: Sample times.
        order: Order of the ODE.
        exponents: Exponents of the nonlinear terms.
        complex_coefficients: Whether the ODE coefficients are complex.
        smooth: Whether to smooth the signal first. This drops the edges, so
            the solution starts later and ends earlier than the signal.

    Returns:
        coefficients: Estimated coefficients of [1, u, ..., u^(order), *nonlinear terms].
        solution_time: Sample times of the solution.
        solution: Solution of the estimated ODE, or None if it blows up.
    """
    dt = time[1] - time[0]
    extra_columns = monomials(exponents)

    if smooth:
        signal = gaussian_smooth(
            signal, SMOOTHING_SIGMA, SMOOTHING_HALF_WIDTH, trim_edges=True
        )
        time = time[SMOOTHING_HALF_WIDTH:SMOOTHING_HALF_WIDTH + len(signal)]

    coefficients, _ = estimate_coefficients(
        signal,
        time,
        order,
        extra_columns=extra_columns,
        complex_coefficients=complex_coefficients,
    )

    # Start the solution from the first values of the signal
    y0 = np.array([differentiate(signal, 0, n, dt) for n in range(order)])

    try:
        _, states = simulate(
            equation_rhs(coefficients, order, extra_columns),
            y0,
            len(signal)*dt,
            1/dt,
        )
    except RuntimeError:
        print("The estimated equation blows up when simulated.")
        return coefficients, time, None

    return coefficients, time, states[0]


# ---------------------------------------------------------------------
# Run all tests: one figure per ODE. Left: equation estimated without noise.
# Right: equation estimated with noise.
# ---------------------------------------------------------------------

tests = [
    *({**test, "system": "linear_ode"} for test in linear_tests),
    *quadratic_tests,
    *quadratic_second_derivative_tests,
]

for i, test in enumerate(tests, start=1):

    nonlinear = test.get("nonlinear_coefficients") or {}
    exponents = list(nonlinear)
    order = len(test["coefficients"]) - 1

    time, clean, *_ = simulate_ode(
        test["system"],
        coefficients=test["coefficients"],
        a_0=test["a_0"],
        y0=test["initial_state"],
        nonlinear_coefficients=test.get("nonlinear_coefficients"),
        duration=DURATION,
        sampling_rate=SAMPLING_RATE,
    )
    noisy = add_noise(clean, NOISE_LEVEL, SEED)

    print("\n" + "=" * 100)
    print(f"TEST {i}/{len(tests)}: {test['name']}")
    print("=" * 100)

    noise_label = f"{NOISE_LEVEL:.0%} noise"
    true_coefficients = [test["a_0"], *test["coefficients"], *nonlinear.values()]

    # One estimate from the clean data and one from the noisy data
    estimates = {
        label: estimate_ode(
            signal, time, order, exponents, test["complex_coefficients"], smooth
        )
        for label, signal, smooth in [
            ("no noise", clean, False),
            (noise_label, noisy, True),
        ]
    }

    # Print the coefficients, one row per term
    names = [
        "constant",
        *(_derivative_name(n)[0] for n in range(order + 1)),
        *(_format_monomial(e) for e in exponents),
    ]

    print(f"{'term':<8} | {'true':>14}" + "".join(
        f" | {label:>14} {'error':>6}" for label in estimates
    ))
    print("-" * 74)

    for k, (name, true) in enumerate(zip(names, true_coefficients, strict=True)):
        print(f"{name:<8} | {format_coefficient(true):>14}" + "".join(
            f" | {format_coefficient(coefficients[k]):>14} {abs(coefficients[k] - true):>6.2f}"
            for coefficients, _, _ in estimates.values()
        ))

    # One column per estimate. Complex signals get a second row for the imaginary part.
    parts = [("Real part", np.real)]
    if test["complex_coefficients"]:
        parts.append(("Imaginary part", np.imag))

    figure_height = PLOT_HEIGHT * len(parts) + HEADER_HEIGHT
    fig, axes = plt.subplots(
        len(parts),
        2,
        figsize=(14, figure_height),
        sharex=True,
        sharey="row",
        squeeze=False,
    )

    for column, (label, (_, solution_time, solution)) in enumerate(estimates.items()):

        axes[0, column].set_title(f"Equation estimated from data with {label}")
        axes[-1, column].set_xlabel("Time (s)")

        for ax, (part_name, part) in zip(axes[:, column], parts):

            # Only show the noisy data next to the equation estimated from it
            if label == noise_label:
                ax.plot(time, part(noisy), color="tab:orange", linewidth=0.8, alpha=0.7,
                        label=f"Data with {noise_label}")

            ax.plot(time, part(clean), color="tab:blue", linewidth=2.5,
                    label="Data without noise")

            if solution is not None:
                ax.plot(solution_time, part(solution), color="black", linewidth=1.5,
                        linestyle="--", label=f"Estimated equation ({label})")

            ax.set_ylabel(part_name)
            ax.grid(True)
            ax.legend(loc="upper right")

    # Write the title and the equations above the plots
    fig.suptitle(f"Test {i}: {test['name']}", y=1 - 0.1/figure_height, va="top")

    equations = [
        ("True equation", true_coefficients),
        *((f"Estimated ({label})", estimate[0]) for label, estimate in estimates.items()),
    ]

    for row, (label, coefficients) in enumerate(equations):
        y = 1 - (0.5 + 0.27*row)/figure_height
        fig.text(0.02, y, label + ":", va="top", fontsize=10)
        fig.text(0.14, y, format_equation(coefficients, order, exponents), va="top", fontsize=10)

    fig.tight_layout(rect=(0, 0, 1, 1 - HEADER_HEIGHT/figure_height))

    # Coefficient table below the equations, one column per term
    table_height = TABLE_ROW_HEIGHT * (len(equations) + 1)
    table_axes = fig.add_axes((
        0.02,
        1 - (TABLE_TOP + table_height)/figure_height,
        0.96,
        table_height/figure_height,
    ))
    table_axes.axis("off")

    latex_names = [
        "constant",
        *(f"${_derivative_name(n)[1]}$" for n in range(order + 1)),
        *(f"${_format_monomial(e, latex=True)}$" for e in exponents),
    ]

    table = table_axes.table(
        cellText=[
            [label, *(format_coefficient(value) for value in coefficients)]
            for label, coefficients in equations
        ],
        colLabels=["", *latex_names],
        colWidths=[0.16] + [0.84/len(latex_names)] * len(latex_names),
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("lightgray")
        if row == 0:
            cell.set_facecolor("whitesmoke")

# ---------------------------------------------------------------------
# Show all figures at once. Esc in any window closes all of them.
# ---------------------------------------------------------------------

def close_all_on_escape(event):
    """Close every figure when Esc is pressed."""
    if event.key == "escape":
        plt.close("all")


for number in plt.get_fignums():
    plt.figure(number).canvas.mpl_connect("key_press_event", close_all_on_escape)

print("\nPress Esc in any figure window to close all of them.")
plt.show()
