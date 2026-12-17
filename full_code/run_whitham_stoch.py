"""Compare deterministic and stochastic Whitham steepening. Run beside OU.py and
det_base.py. The crossing-fraction figure opens on screen. All simulation output stays in memory.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft

from OU import Ornstein_Uhlenbeck
from det_base import solver_linear, solver_nonlinear


L = 2.0
T = 1.0
DT = 0.0005
GRIDS = (512, 1024)              # coarse, fine
N_PATHS = 50
LAMBDA = 2.0
SIGMAS = (1.0,5.0, 10.0)            # add 5.0 for an intermediate curve
TABLE_SIGMA = 1.0
SEED = 1
LEVELS = (20.0, 100.0)           # positive S means first m(t) <= -S
FIGURE_LEVEL = 100.0


def slope_history(x, initial, rate, times, max_level):
    """Stop this solve after crossing the steepest requested slope."""
    n = len(x)
    dt = times[1] - times[0]
    xi = 2 * np.pi * fft.fftfreq(n, d=L / n)
    lin = solver_linear(initial, dt / 2, L, times[-1], n, L_op="7",
                        mode="fourier", ou_process=rate)
    non = solver_nonlinear(initial, dt, L, times[-1], n, N_op="1",
                           mode="fourier", dealias=True)
    u_hat = fft.fft(initial)
    stop_level = -max_level
    slopes = np.full(times.size, np.nan)
    for i in range(times.size):
        slopes[i] = fft.ifft(1j * xi * u_hat).real.min()
        if not np.isfinite(slopes[i]):
            raise FloatingPointError(f"Nonfinite slope at N={n}, t={times[i]:g}")
        if slopes[i] <= stop_level or i == times.size - 1:
            break
        u_hat = lin.fourier_step(u_hat, xi, step=i)
        u_hat = non.N_1_fourier_step(u_hat, xi)
        u_hat = lin.fourier_step(u_hat, xi, step=i)
    return slopes


def crossing(times, slopes, level):
    """First crossing, linearly interpolated between saved slopes."""
    hits = np.flatnonzero(slopes <= -level)
    if not hits.size:
        return np.nan
    k = hits[0]
    if k == 0:
        return times[0]
    fraction = (-level - slopes[k-1]) / (slopes[k] - slopes[k-1])
    return times[k-1] + fraction * (times[k] - times[k-1])


def crossing_times(n, profile, rates, times, levels):
    """Return first crossings indexed by threshold and then by OU path."""
    x = np.arange(n) * L / n
    initial = profile(x)
    result = np.empty((len(levels), rates.shape[1]))
    for j, rate in enumerate(rates.T):
        slopes = slope_history(x, initial, rate, times, max(levels))
        result[:, j] = [crossing(times, slopes, level) for level in levels]
    return result


def table_row(name, level, det_coarse, det_fine, coarse, fine):
    if not np.isfinite([det_coarse, det_fine]).all():
        raise ValueError(f"{name}: deterministic reference missing at S={level:g}.")
    shift = fine - det_fine
    tol = np.maximum(DT, abs(det_fine - det_coarse) + np.abs(fine - coarse))
    paired = np.isfinite(fine) & np.isfinite(coarse)
    earlier = paired & (shift < -tol)
    later = paired & (shift > tol)
    unresolved = paired & ~(earlier | later)
    observed = shift[np.isfinite(shift)]
    span = f"[{observed.min():+.4f}, {observed.max():+.4f}]" if observed.size else "—"
    return (name, f"{level:g}", f"{det_fine:.4f}", earlier.sum(), later.sum(),
            unresolved.sum(), (~np.isfinite(fine)).sum(),
            (np.isfinite(fine) & ~np.isfinite(coarse)).sum(), span)


def plot_fraction(ax, hits, times, sigma):
    # Each finite first crossing adds 1/M. All M paths stay in the denominator.
    observed = np.sort(hits[np.isfinite(hits)])
    t = np.r_[times[0], observed, times[-1]]
    pct = 100 * np.r_[0, np.arange(1, observed.size + 1), observed.size] / hits.size
    ax.step(t, pct, where="post",
            label=rf"$\sigma={sigma:g}$")


def main():
    n_steps = round(T / DT)
    if not np.isclose(n_steps * DT, T, rtol=0, atol=1e-12):
        raise ValueError("Choose T as an integer multiple of DT.")
    if TABLE_SIGMA not in SIGMAS or FIGURE_LEVEL not in LEVELS:
        raise ValueError("Include TABLE_SIGMA in SIGMAS and FIGURE_LEVEL in LEVELS.")
    times = np.arange(n_steps + 1) * DT
    rates = {}
    for sigma in SIGMAS:
        # Restart with the same seed and batch shape to pair innovations across sigmas.
        ou = Ornstein_Uhlenbeck(T=T, N=n_steps, lamb=LAMBDA, sigma=sigma,
                                eta0="random", seed=SEED)
        _, tau = ou.solve_monte_carlo(N_PATHS)
        rates[sigma] = np.diff(tau, axis=0) / DT

    profiles = [("Gaussian", lambda x: np.exp(-10 * (x - L / 2)**2)),
                ("Cosine", lambda x: np.cos(2 * np.pi * x / L))]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True,
                             layout="constrained", figsize=(9, 4))
    rows = []
    coarse_n, fine_n = GRIDS
    for (name, profile), ax in zip(profiles, axes):
        control = np.ones((n_steps, 1))
        det_c, det_f = [crossing_times(n, profile, control, times, LEVELS)[:, 0]
                        for n in GRIDS]
        idx = LEVELS.index(FIGURE_LEVEL)
        for sigma in SIGMAS:
            if sigma == TABLE_SIGMA:
                coarse = crossing_times(coarse_n, profile, rates[sigma], times, LEVELS)
                fine = crossing_times(fine_n, profile, rates[sigma], times, LEVELS)
                for k, level in enumerate(LEVELS):
                    rows.append(table_row(name, level, det_c[k], det_f[k], coarse[k], fine[k]))
                hits = fine[idx]
            else:
                hits = crossing_times(fine_n, profile, rates[sigma], times, [FIGURE_LEVEL])[0]
            plot_fraction(ax, hits, times, sigma)
        ax.axvline(det_f[idx], color="0.2", ls="--", lw=1.2, label="Deterministic crossing")
        ax.set(title=name, xlabel="Time", xlim=(0, T), ylim=(-2, 103), yticks=range(0, 101, 20))
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel(f"Paths reaching slope −{FIGURE_LEVEL:g}",fontsize=14)
    print(f"Crossing-time shifts, lambda={LAMBDA:g}, sigma={TABLE_SIGMA:g}, M={N_PATHS}")
    print("Profile    S   T_det  Earlier  Later  Unresolved  No fine hit  Fine only   Shift range")
    for row in rows:
        print("{:8} {:>3} {:>7} {:>7} {:>6} {:>11} {:>12} {:>10}   {}".format(*row))
    plt.show()


if __name__ == "__main__":
    main()
