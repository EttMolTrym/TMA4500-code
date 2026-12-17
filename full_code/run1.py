import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from OU import Ornstein_Uhlenbeck, Euler_Maruyama
import numpy as np
from scipy import fft
from det_base import solver_linear, solver_nonlinear

animate = False

L = 10 #length
N = 200 #grid
T = 10.0 # end of time
dt = 0.01 #* (L/N)
L_operation = "4.5"
N_operation = "1"
alpha_val = -0.0

#L, T, dt, N = 2.0, 2.0, 0.0005, 2048
def krus_zeb(x):    
    return np.cos(np.pi * x)

x = np.arange(N) * L/N

def u_0_2(x):
    return np.sin(2 * np.pi * x / L)


u_initial = krus_zeb(x) #u_0_2(x)
#u_initial = krus_zeb(x)
h = L / N
dx = h
xi = 2 * np.pi * fft.fftfreq(N, d=h)

Nt = int(T / dt)

N_runs = 500
times = np.arange(Nt + 1) * dt

# ---------------------------------------------------------------
# Generate independent OU paths (vectorized). Each column is one realization.
# ---------------------------------------------------------------
print("started")
stochastic_process = Ornstein_Uhlenbeck(
    T=T, lamb=2, sigma=1, eta0="random", N=Nt
)
eta_paths, tau_paths = stochastic_process.solve_monte_carlo(N_runs)
# The solver multiplies each half-step by dt/2, so supply the average
# random-clock rate over each full time step.
clock_rates = np.diff(tau_paths, axis=0) / dt          # (Nt, N_runs)
print("monte carlo finished")

# Solutions have shape (realization, time, space).
U_stochastic = np.empty((N_runs, Nt + 1, N))
U_deterministic = np.empty((Nt + 1, N))

# ---------------------------------------------------------------
# Deterministic reference: same equation and initial condition, without noise.
# ---------------------------------------------------------------
linear_det = solver_linear(u_initial, dt / 2, L, T, N, L_op=L_operation, mode="fourier")
nonlinear_det = solver_nonlinear(u_initial, dt, L, T, N, N_op=N_operation, mode="fourier")

u_hat = fft.fft(u_initial)
U_deterministic[0] = u_initial

for n in range(Nt):
    u_hat = linear_det.fourier_step(u_hat, xi, a=0.022**2, alpha=alpha_val, step=n)
    u_hat = nonlinear_det.N_1_fourier_step(u_hat, xi)
    u_hat = linear_det.fourier_step(u_hat, xi, a=0.022**2, alpha=alpha_val, step=n)
    U_deterministic[n + 1] = fft.ifft(u_hat).real
print("deterministic finished")

# ---------------------------------------------------------------
# Stochastic runs, batched over realizations.
# u_hat has shape (N_runs, N); ou_step has shape (N_runs, 1) at each step.
# ---------------------------------------------------------------
linear_stoch = solver_linear(
    u_initial, dt / 2, L, T, N, L_op=L_operation, mode="fourier",
    ou_process=clock_rates[:, :, None],                # (Nt, N_runs, 1)
)
nonlinear_stoch = solver_nonlinear(u_initial, dt, L, T, N, N_op=N_operation, mode="fourier")

u_hat = np.tile(fft.fft(u_initial), (N_runs, 1))       # (N_runs, N)
U_stochastic[:, 0] = u_initial

for n in range(Nt):
    u_hat = linear_stoch.fourier_step(u_hat, xi, a=0.022**2, alpha=alpha_val, step=n)
    u_hat = nonlinear_stoch.N_1_fourier_step(u_hat, xi)
    u_hat = linear_stoch.fourier_step(u_hat, xi, a=0.022**2, alpha=alpha_val, step=n)

    U_stochastic[:, n + 1] = fft.ifft(u_hat, axis=-1).real
print("stochastic finished")

# Ensemble statistics in physical space (only needed for animation).
if animate:
    U_mean = np.mean(U_stochastic, axis=0)
    U_q10 = np.percentile(U_stochastic, 10, axis=0)
    U_q90 = np.percentile(U_stochastic, 90, axis=0)


if not animate:
    # Fourier derivative of the deterministic run (small array, fine in one go).
    Ux_det = fft.ifft(1j * xi[None, :] * fft.fft(U_deterministic, axis=1), axis=1).real

    # Wave-steepening indicator: the minimum spatial slope.
    min_slope_det = np.min(Ux_det, axis=1)

    # Stochastic diagnostics, computed one realization at a time to avoid
    # multi-GB temporaries.
    min_slope_stoch = np.empty((N_runs, Nt + 1))
    mass_stoch = np.empty((N_runs, Nt + 1))
    l2_stoch = np.empty((N_runs, Nt + 1))

    for j in range(N_runs):
        Uj = U_stochastic[j]                            # (Nt+1, N)
        Ux_j = fft.ifft(1j * xi[None, :] * fft.fft(Uj, axis=1), axis=1).real
        min_slope_stoch[j] = Ux_j.min(axis=1)
        mass_stoch[j] = dx * np.sum(Uj, axis=1)
        l2_stoch[j] = dx * np.sum(Uj**2, axis=1)

    slope_mean = np.mean(min_slope_stoch, axis=0)
    slope_q10, slope_q90 = np.percentile(
        min_slope_stoch, [10, 90], axis=0
    )

    # Mass and L2 energy for the deterministic run.
    mass_det = dx * np.sum(U_deterministic, axis=1)
    l2_det = dx * np.sum(U_deterministic**2, axis=1)

    mass_error_det = mass_det - mass_det[0]
    mass_error_stoch = mass_stoch - mass_stoch[:, [0]]

    l2_error_det = l2_det - l2_det[0]
    l2_error_stoch = l2_stoch - l2_stoch[:, [0]]

    print(f"Whitham operator: L_operation={L_operation}")
    print(f"Stochastic realizations: {N_runs}")
    print(f"Final time: {times[-1]:.6f}")
    print(
        "Deterministic most negative slope: "
        f"{np.min(min_slope_det):.6e} "
        f"at t={times[np.argmin(min_slope_det)]:.6g}"
    )
    print(
        "Mean stochastic most negative slope: "
        f"{np.mean(np.min(min_slope_stoch, axis=1)):.6e}"
    )
    print(
        "Worst stochastic most negative slope: "
        f"{np.min(min_slope_stoch):.6e}"
    )
    print(
        "Maximum deterministic mass drift: "
        f"{np.max(np.abs(mass_error_det)):.3e}"
    )
    print(
        "Worst stochastic mass drift: "
        f"{np.max(np.abs(mass_error_stoch)):.3e}"
    )
    print(
        "Maximum deterministic L2 drift: "
        f"{np.max(np.abs(l2_error_det)):.3e}"
    )
    print(
        "Worst stochastic L2 drift: "
        f"{np.max(np.abs(l2_error_stoch)):.3e}"
    )

    plt.rcParams.update({
        "font.size": 12,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 120,
    })

    # Minimum slope: deterministic path vs stochastic ensemble.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(times, min_slope_det, label="Deterministic")
    ax.plot(times, slope_mean, label="Stochastic ensemble mean")
    ax.fill_between(
        times, slope_q10, slope_q90,
        alpha=0.22, label="Stochastic 10–90% range"
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"$\min_x u_x(t,x)$")
    ax.set_title(f"Wave steepening, dt= {dt}, N= {N}, runs = {N_runs}")
    ax.legend()
    fig.tight_layout()

    # Conservation errors: show deterministic drift and stochastic spread.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, err_det, err_stoch, label in [
        (axes[0], mass_error_det, mass_error_stoch, "Mass"),
        (axes[1], l2_error_det, l2_error_stoch, r"$L^2$ energy"),
    ]:
        q10, q90 = np.percentile(err_stoch, [10, 90], axis=0)
        mean_error = np.mean(err_stoch, axis=0)

        ax.plot(times, err_det, label="Deterministic")
        ax.plot(times, mean_error, label="Stochastic ensemble mean")
        ax.fill_between(
            times, q10, q90,
            alpha=0.22, label="Stochastic 10–90% range"
        )
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Time t")
        ax.set_ylabel("Change from initial value")
        ax.set_title(f"{label} drift, dt= {dt}, N= {N}, runs = {N_runs}")
        ax.legend()

    fig.tight_layout()
    plt.show()