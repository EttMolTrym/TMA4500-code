from EM import *
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --- Parameters ---
L = 10
N = 256
n = 1000         # Final time step
T_final = 5
N_runs = 5     # Need a decent number for Monte Carlo statistics

animate = True
type2 = True #false is mean value, true is 5 realizations

x = np.linspace(0, L, N, endpoint=False)
u0 = np.exp(-10 * (x - L/2)**2)
u_hat0 = np.fft.fft(u0)
k = 2 * np.pi * np.fft.fftfreq(N, d=L/N)

# 1. Define m(k) as an array. 
# Using advection (m=1) for now, but you can swap to KdV: m = -k**2
m = np.ones_like(k)
nonzero = k != 0
m[nonzero] = np.sqrt(np.tanh(k[nonzero]) / k[nonzero])

# --- Run Monte Carlo ---
ou = Ornstein_Uhlenbeck(T=T_final, lamb=2, sigma=1, eta0="random", N=n, seed=123)
eta_full, tau_full = ou.solve_monte_carlo(N_runs)

# --- 2. Calculate Solutions ---
t = ou.t[n]

# Single path for energy check (run index 0)
u_hat_path_0 = np.exp(-1j * k * m * tau_full[n, 0]) * u_hat0

# All paths & Monte Carlo Mean
u_hat_all = np.exp(-1j * k[:, None] * m[:, None] * tau_full[n, :]) * u_hat0[:, None]
u_hat_mc = np.mean(u_hat_all, axis=1)

# Deterministic
u_hat_det = np.exp(-1j * k * m * t) * u_hat0

# 3. Theoretical Mean-Field Formula
# V(t) = (mu^2 / lambda^2) * (t - (1 - exp(-lambda*t))/lambda)
V_t = (ou.sigma**2 / ou.lamb**2) * (t - (1 - np.exp(-ou.lamb * t)) / ou.lamb)
u_hat_mean_field = np.exp(-1j * k * m * t) * np.exp(-0.5 * (k**2) * (m**2) * V_t) * u_hat0

# Transform back to real space for plotting
u_mc = np.fft.ifft(u_hat_mc).real
u_det = np.fft.ifft(u_hat_det).real
u_mf = np.fft.ifft(u_hat_mean_field).real

# --- 4. Pathwise Energy Check ---
energy_initial = np.sum(np.abs(u_hat0)**2)
energy_path_0 = np.sum(np.abs(u_hat_path_0)**2)
print(f"Initial Energy: {energy_initial:.6f}")
print(f"Path 0 Energy:  {energy_path_0:.6f}")
print(f"Energy Conserved Pathwise? {np.isclose(energy_initial, energy_path_0)}")

# --- Plotting ---
# plt.figure(figsize=(10, 5))
# plt.plot(x, u_det, label="Deterministic", color="blue")
# plt.plot(x, u_mc, label=f"Monte Carlo Mean (N={N_runs})", color="red", linestyle="--")
# plt.plot(x, u_mf, label="Theoretical Mean Field", color="green", linestyle=":")

# plt.xlabel("x")
# plt.ylabel("u")
# plt.title(f"Mean Field vs Monte Carlo at t={t}")
# plt.legend()
# plt.grid(True)
# #plt.savefig("whitham_meanfield_kdv.pdf", format="pdf")
# plt.show()

# Extra plot requested by milestone: Fixed k comparison
k_index = 5 # Pick a specific wave mode to check
mc_value = np.abs(u_hat_mc[k_index])
mf_value = np.abs(u_hat_mean_field[k_index])
print(f"\nAt wave mode index {k_index} (k = {k[k_index]:.2f}):")
print(f"Monte Carlo Mean Amplitude: {mc_value:.6f}")
print(f"Mean Field Amplitude:       {mf_value:.6f}")


if animate and not type2:

    # --- Calculate solutions at every time step ---

    # Time points from the Ornstein-Uhlenbeck solver
    t_values = ou.t

    # Deterministic Fourier solution at every time
    u_hat_det_all = (
        np.exp(-1j * k[:, None] * m[:, None] * t_values[None, :])
        * u_hat0[:, None]
    )

    # Monte Carlo mean in Fourier space at every time
    u_hat_mc_all = (
        np.exp(
            -1j * k[:, None, None]
            * m[:, None, None]
            * tau_full[None, :, :]
        )
        * u_hat0[:, None, None]
    )

    u_hat_mc_mean_all = np.mean(u_hat_mc_all, axis=2)

    # Theoretical mean-field solution at every time
    V_all = (
        (ou.sigma**2 / ou.lamb**2)
        * (
            t_values
            - (1 - np.exp(-ou.lamb * t_values)) / ou.lamb
        )
    )

    u_hat_mf_all = (
        np.exp(
            -1j * k[:, None] * m[:, None] * t_values[None, :]
        )
        * np.exp(
            -0.5
            * (k[:, None]**2)
            * (m[:, None]**2)
            * V_all[None, :]
        )
        * u_hat0[:, None]
    )

    # Transform back to physical space
    U_det = np.fft.ifft(u_hat_det_all, axis=0).real.T
    U_mc = np.fft.ifft(u_hat_mc_mean_all, axis=0).real.T
    U_mf = np.fft.ifft(u_hat_mf_all, axis=0).real.T

    # --- Animation ---

    fig, ax = plt.subplots(figsize=(10, 5))

    line_det, = ax.plot(
        x, U_det[0, :],
        label="Deterministic"
    )

    line_mc, = ax.plot(
        x, U_mc[0, :],
        "--",
        label=f"Monte Carlo mean (N={N_runs})"
    )

    line_mf, = ax.plot(
        x, U_mf[0, :],
        ":",
        label="Theoretical mean field"
    )

    ax.set_xlim(0, L)

    # Fixed axis limits so the solutions can be compared over time
    ymin = min(U_det.min(), U_mc.min(), U_mf.min())
    ymax = max(U_det.max(), U_mc.max(), U_mf.max())

    padding = 0.1 * (ymax - ymin)
    ax.set_ylim(ymin - padding, ymax + padding)

    ax.set_xlabel("x")
    ax.set_ylabel("u(t, x)")
    ax.legend()
    ax.grid(True)

    title = ax.set_title(
        f"Stochastic dispersive equation, t = {t_values[0]:.3f}"
    )

    def update(frame):

        line_det.set_ydata(U_det[frame, :])
        line_mc.set_ydata(U_mc[frame, :])
        line_mf.set_ydata(U_mf[frame, :])

        title.set_text(
            f"Stochastic dispersive equation, "
            f"t = {t_values[frame]:.3f}"
        )

        return line_det, line_mc, line_mf, title

    animation = FuncAnimation(
        fig,
        update,
        frames=len(t_values),
        interval=20,
        blit=False,
        repeat=True
    )

    plt.tight_layout()
    plt.show()

if animate and type2:

    # --------------------------------------------------
    # 1. Select five stochastic realizations
    # --------------------------------------------------

    N_show = min(5, N_runs)

    t_values = ou.t
    tau_show = tau_full[:, :N_show]

    # --------------------------------------------------
    # 2. Deterministic solution at every time
    # --------------------------------------------------

    u_hat_det_all = (
        np.exp(
            -1j * k[:, None] * m[:, None] * t_values[None, :]
        )
        * u_hat0[:, None]
    )

    U_det = np.fft.ifft(u_hat_det_all, axis=0).real.T

    # --------------------------------------------------
    # 3. Five stochastic realizations
    # --------------------------------------------------

    # Shape: (time, x, realization)
    U_stoch = np.empty((len(t_values), N, N_show))

    for j in range(N_show):

        u_hat_path = (
            np.exp(
                -1j * k[:, None]
                * m[:, None]
                * tau_show[:, j][None, :]
            )
            * u_hat0[:, None]
        )

        U_stoch[:, :, j] = np.fft.ifft(
            u_hat_path, axis=0
        ).real.T

    # --------------------------------------------------
    # 4. Theoretical mean field
    # --------------------------------------------------

    V_all = (
        (ou.sigma**2 / ou.lamb**2)
        * (
            t_values
            - (1 - np.exp(-ou.lamb * t_values)) / ou.lamb
        )
    )

    u_hat_mf_all = (
        np.exp(
            -1j * k[:, None] * m[:, None] * t_values[None, :]
        )
        * np.exp(
            -0.5
            * (k[:, None]**2)
            * (m[:, None]**2)
            * V_all[None, :]
        )
        * u_hat0[:, None]
    )

    U_mf = np.fft.ifft(u_hat_mf_all, axis=0).real.T

    # --------------------------------------------------
    # 5. Set up animation
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 6))

    # # Deterministic solution
    # line_det, = ax.plot(
    #     x, U_det[0],
    #     label="Deterministic",
    #     linewidth=2
    # )

    # Five stochastic paths
    stochastic_lines = []

    for j in range(N_show):

        line, = ax.plot(
            x, U_stoch[0, :, j],
            linestyle="--",
            alpha=0.8,
            label=f"Stochastic realization {j + 1}"
        )

        stochastic_lines.append(line)

    # Theoretical mean field
    # line_mf, = ax.plot(
    #     x, U_mf[0],
    #     linestyle=":",
    #     linewidth=2.5,
    #     label="Theoretical mean field"
    # )

    # Fixed axis limits
    ymin = min(U_det.min(), U_stoch.min(), U_mf.min())
    ymax = max(U_det.max(), U_stoch.max(), U_mf.max())

    padding = 0.1 * (ymax - ymin)

    ax.set_xlim(0, L)
    ax.set_ylim(ymin - padding, ymax + padding)

    ax.set_xlabel("x")
    ax.set_ylabel("u(t, x)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8)

    title = ax.set_title(
        f"Stochastic dispersive equation, t = {t_values[0]:.3f}"
    )

    # --------------------------------------------------
    # 6. Animation update
    # --------------------------------------------------

    def update(frame):


        for j, line in enumerate(stochastic_lines):
            line.set_ydata(U_stoch[frame, :, j])

        title.set_text(
            f"Stochastic dispersive equation, "
            f"t = {t_values[frame]:.3f}"
        )

        return (
            *stochastic_lines,
            title
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(t_values),
        interval=20,
        blit=False,
        repeat=True
    )

    plt.tight_layout()
    plt.show()