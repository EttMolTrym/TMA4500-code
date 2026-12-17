import matplotlib.pyplot as plt
import numpy as np
from scipy import fft

from OU import Ornstein_Uhlenbeck
from det_base import solver_linear, solver_nonlinear


L = 2.0
dt = 0.0001
T_ou = 2.0       # Original OU generation horizon, to reproduce the path
T_check = 0.55   # Only solve the PDE through the first steepening event

n_steps = round(T_check / dt)
times = dt * np.arange(n_steps + 1)
snap_steps = [round(t / dt) for t in (0.40, 0.46, 0.50)]

# Generate the original three OU paths once. Both grids use the same column.
ou = Ornstein_Uhlenbeck(
    T=T_ou, N=round(T_ou / dt), lamb=2, sigma=1, eta0="random", seed=1
)
_, tau = ou.solve_monte_carlo(3)
rate = np.diff(tau[:n_steps + 1, 2]) / dt   # Path 3


def solve_grid(N):
    x = np.arange(N) * L / N
    xi = 2 * np.pi * fft.fftfreq(N, d=L / N)
    u0 = np.cos(np.pi * x)

    lin = solver_linear(
        u0, dt / 2, L, T_check, N,
        L_op="4.5", mode="fourier", ou_process=rate,
    )
    non = solver_nonlinear(
        u0, dt, L, T_check, N,
        N_op="1", mode="fourier", dealias=True,
    )

    u_hat = fft.fft(u0)
    slope = np.empty(n_steps + 1)
    slope[0] = fft.ifft(1j * xi * u_hat).real.min()
    profiles = {}

    for n in range(n_steps):
        u_hat = lin.fourier_step(u_hat, xi, a=0.022**2, step=n)
        u_hat = non.N_1_fourier_step(u_hat, xi)
        u_hat = lin.fourier_step(u_hat, xi, a=0.022**2, step=n)

        slope[n + 1] = fft.ifft(1j * xi * u_hat).real.min()
        if n + 1 in snap_steps:
            profiles[n + 1] = fft.ifft(u_hat).real

    return x, slope, profiles


# Figure 1: the shared clock rate above the two slope histories.
fig, (ax_rate, ax_slope) = plt.subplots(
    2, 1, sharex=True, layout="constrained"
)
ax_rate.stairs(rate, times, baseline=None)
ax_rate.axhline(0, color="0.5", lw=0.8)
ax_rate.set_ylabel("Clock rate")
ax_rate.set_title("Path 3: first steepening event")

# Figure 2: compare the wave profiles before, during, and after the drop.
fig_u, axes = plt.subplots(
    1, 3, figsize=(10, 3), sharey=True, layout="constrained"
)

for N, style in [(1012, "--"), (2024, "-")]:
    x, slope, profiles = solve_grid(N)
    ax_slope.plot(times, slope, style, label=f"N = {N}")

    for ax, k in zip(axes, snap_steps):
        ax.plot(x, profiles[k], style, label=f"N = {N}")
        ax.set(xlabel="x", title=f"t = {times[k]:.2f}")

    i = np.argmin(slope)
    print(f"N={N}: minimum slope {slope[i]:.1f} at t={times[i]:.4f}")

ax_slope.set(xlabel="Time t", ylabel="Minimum slope", xlim=(0.35, T_check))
ax_slope.legend()
axes[0].set_ylabel("u(t, x)")
axes[0].legend()
plt.show()