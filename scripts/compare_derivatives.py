import numpy as np
import matplotlib.pyplot as plt

from ekgpde.preprocessing import taper_and_pad
from ekgpde.spectral import spectral_derivatives
from ekgpde.synthetic import add_noise, damped_oscillator, simulate

sampling_rate, duration = 128.0, 10.3
alpha = 0.2
noise = 0.01
args = (0.1, 2*np.pi, 0.0)  # damping, angular frequency, constant

time, states = simulate(damped_oscillator, [1.0, 0.0], duration, sampling_rate, args)
exact = np.array([states[0], *damped_oscillator(0.0, states, *args)])  # u, u', u''
signal = add_noise(states[0], noise, seed=0)
N = len(time)
flat = slice(int(0.3*N), int(0.7*N))  # window is 1 here for alpha <= 0.6


def derivatives(alpha, n_zeros, max_frequency):
    v = taper_and_pad(signal, alpha, n_zeros)
    v_hats, omegas, _ = spectral_derivatives(v, np.arange(len(v))/sampling_rate, 2, 0)
    v_hats[:, omegas > 2*np.pi*max_frequency] = 0
    return np.fft.irfft(v_hats, len(v))[:, :N]


print("alpha  cutoff   u'     u''   total")
for a in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6):
    for max_frequency in (2, 3, 4, 5, 10):
        errors = []
        for seed in range(20):
            signal = add_noise(states[0], noise, seed)
            d = derivatives(a, N, max_frequency)
            errors.append([np.linalg.norm((d[n] - exact[n])[flat])/np.linalg.norm(exact[n][flat]) for n in (1, 2)])
        e1, e2 = np.mean(errors, axis=0)
        print(f"{a:5} {max_frequency:6} {e1:7.2%} {e2:7.2%} {np.hypot(e1, e2):7.2%}")

plt.plot(time, exact[1], "k--", label="exact u'")
plt.plot(time, derivatives(alpha, N, 5)[1], label="Tukey + zeros, cutoff 5 Hz")
plt.xlabel("Time [s]")
plt.legend()
plt.show()