from scripts.plot_synthetic import analyze_ode


# Smoothing parameters
SMOOTHING_SIGMA = 6.0
SMOOTHING_HALF_WIDTH = 5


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


quadratic_tests = [
    {
        "name": "Real coefficients, u^2 only",
        "system": "quadratic_ode",
        "library": "u_squared",
        "coefficients": [4.0, 0.6, 1.0],
        "a_0": 0.0,
        "initial_state": [1.0, 0.0],
        "nonlinear_coefficients": {(2, 0): 0.2},
        "complex_coefficients": False,
    },
    {
        "name": "Complex coefficients, u^2 only",
        "system": "quadratic_ode",
        "library": "u_squared",
        "coefficients": [4.0 - 0.2j, 0.6 - 0.05j, 1.0],
        "a_0": 0.0 + 0.0j,
        "initial_state": [1.0 + 0.2j, 0.0 + 0.1j],
        "nonlinear_coefficients": {(2, 0): 0.2 + 0.05j},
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


# Run every test without noise and with 1% noise
tests = []

for test in linear_tests:
    for relative_std in [0.0, 0.01]:
        tests.append({
            **test,
            "system": "linear_ode",
            "library": "linear",
            "relative_std": relative_std,
        })

for test in quadratic_tests:
    for relative_std in [0.0, 0.01]:
        tests.append({
            **test,
            "relative_std": relative_std,
        })


for i, test in enumerate(tests, start=1):

    print("\n" + "="*70)
    print(f"TEST {i}/{len(tests)}: {test['name']}")
    print(f"Noise level: {test['relative_std']:.1%}")
    print("="*70)

    # Only smooth signals with noise
    sigma = SMOOTHING_SIGMA if test["relative_std"] > 0 else None

    analyze_ode(
        system=test["system"],
        relative_std=test["relative_std"],
        sigma=sigma,
        half_width=SMOOTHING_HALF_WIDTH,
        library=test["library"],
        coefficients=test["coefficients"],
        a_0=test["a_0"],
        initial_state=test["initial_state"],
        nonlinear_coefficients=test.get("nonlinear_coefficients"),
        duration=8.0,
        sampling_rate=128.0,
        complex_coefficients=test["complex_coefficients"],
    )