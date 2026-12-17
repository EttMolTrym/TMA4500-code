"""Whitham steepening experiment for Milestone 3.

Run this file to evolve a periodic moderate-amplitude cosine profile, inspect
its minimum slope and conservation diagnostics, and animate the solution.
"""

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from scipy import fft

from solver import solver_linear
from solver_nonlinear import solver_nonlinear


def run_whitham_breaking(show_animation=True):
    """Run the deterministic Whitham equation with a periodic cosine profile."""
    L = 10.0
    N = 512
    T = 10.0
    dt = 0.002
    amplitude = 0.3
    Nt = int(round(T / dt))
    if not np.isclose(Nt * dt, T):
        raise ValueError("T must be an integer multiple of dt")

    dx = L / N
    x = np.arange(N) * dx
    times = np.arange(Nt + 1) * dt
    u0 = amplitude * np.cos(2 * np.pi * x / L)

    # Operator 7 is the planned Whitham symbol sqrt(tanh(k)/k).
    # Its linear flow is applied exactly; the nonlinear step uses explicit RK4.
    linear = solver_linear(
        u0, dt / 2, L, T, N, L_op="7", mode="fourier"
    )
    nonlinear = solver_nonlinear(
        u0, dt, L, T, N, N_op="1", mode="fourier", dealias=True
    )

    xi = 2 * np.pi * fft.fftfreq(N, d=dx)
    u_hat = fft.fft(u0) * nonlinear.dealias_mask
    u0 = fft.ifft(u_hat).real

    solution = np.empty((Nt + 1, N))
    solution[0] = u0

    for n in range(Nt):
        # Strang splitting with an exact Whitham linear flow and a dealiased
        # explicit RK4 step for u_t + (u^2/2)_x = 0.
        u_hat = linear.fourier_step(u_hat, xi)
        u_hat = nonlinear.N_1_fourier_step(u_hat, xi)
        u_hat = linear.fourier_step(u_hat, xi)
        solution[n + 1] = fft.ifft(u_hat).real

    solution_hat = fft.fft(solution, axis=1)
    ux = fft.ifft(1j * xi[None, :] * solution_hat, axis=1).real
    minimum_slope = np.min(ux, axis=1)
    max_amplitude = np.max(np.abs(solution), axis=1)

    mass = dx * np.sum(solution, axis=1)
    l2_energy = dx * np.sum(solution**2, axis=1)
    mass_drift = np.max(np.abs(mass - mass[0]))
    energy_drift = np.max(np.abs(l2_energy - l2_energy[0]))
    steepest_index = int(np.argmin(minimum_slope))

    print("Whitham steepening experiment")
    print(f"Grid: N={N}, L={L:g}, dt={dt:g}, T={T:g}")
    print(f"Initial cosine amplitude: {amplitude:g}")
    print(f"Initial minimum slope: {minimum_slope[0]:.6e}")
    print(
        "Most negative slope: "
        f"{minimum_slope[steepest_index]:.6e} at t={times[steepest_index]:.6g}"
    )
    print(f"Maximum |u| over the run: {np.max(max_amplitude):.6e}")
    print(f"Maximum mass drift: {mass_drift:.3e}")
    print(f"Maximum L2-energy drift: {energy_drift:.3e}")

    if show_animation:
        fig, (ax_profile, ax_slope) = plt.subplots(
            2, 1, figsize=(8, 7), constrained_layout=True
        )

        profile_line, = ax_profile.plot(x, solution[0], label="u(t, x)")
        ax_profile.set_xlim(0, L)
        padding = 0.08 * max(1.0, np.max(np.abs(solution)))
        ax_profile.set_ylim(
            np.min(solution) - padding, np.max(solution) + padding
        )
        ax_profile.set_xlabel("x")
        ax_profile.set_ylabel("u(t, x)")
        ax_profile.legend(loc="upper right")
        title = ax_profile.set_title("Whitham evolution, t = 0.00")

        slope_line, = ax_slope.plot([], [], color="tab:red")
        ax_slope.set_xlim(0, T)
        slope_padding = 0.08 * max(1.0, np.ptp(minimum_slope))
        ax_slope.set_ylim(
            np.min(minimum_slope) - slope_padding,
            np.max(minimum_slope) + slope_padding,
        )
        ax_slope.set_xlabel("t")
        ax_slope.set_ylabel(r"$\min_x u_x(t,x)$")
        ax_slope.grid(True, alpha=0.3)

        frame_ids = np.unique(
            np.linspace(0, Nt, min(Nt + 1, 240), dtype=int)
        )

        def update(frame_id):
            t = times[frame_id]
            profile_line.set_ydata(solution[frame_id])
            slope_line.set_data(times[: frame_id + 1], minimum_slope[: frame_id + 1])
            title.set_text(f"Whitham evolution, t = {t:.2f}")
            return profile_line, slope_line, title

        animation = FuncAnimation(
            fig, update, frames=frame_ids, interval=35, blit=False,
            repeat=True
        )
        # Keep a reference alive until the animation window is shown.
        fig._whitham_animation = animation
        plt.show()

    return {
        "x": x,
        "times": times,
        "solution": solution,
        "minimum_slope": minimum_slope,
        "max_amplitude": max_amplitude,
        "mass_drift": mass_drift,
        "l2_energy_drift": energy_drift,
    }


if __name__ == "__main__":
    run_whitham_breaking()
