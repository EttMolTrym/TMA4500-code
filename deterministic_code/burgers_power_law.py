"""Burgers and power-law experiments using the project's two Fourier solvers.

Run python burgers_power_law.py with NumPy, SciPy and Matplotlib.
Put solver.py and solver_nonlinear.py beside this script or in det_base/.
The script prints crossing times and displays the figure for manual saving.
Thresholds use the raw minimum slope, sampled on a 4N-point grid.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
from scipy import fft

if (Path(__file__).resolve().parent / "solver.py").is_file():
    from solver import solver_linear
    from solver_nonlinear import solver_nonlinear
else:
    from det_base.solver import solver_linear
    from det_base.solver_nonlinear import solver_nonlinear


def domain(length):
    """Choose one period with its centre at the steepest descent, x=L/4."""
    return -length / 4, 3 * length / 4


def initial_profile(x, length):
    """For length=2 the initial data are cos(pi*x) on [-1/2, 3/2)."""
    return np.cos(2 * np.pi * x / length)


def diagnostics(u_hat, xi, length):
    """Return min(u_x), mass and squared L2 norm from a full SciPy FFT."""
    n = len(u_hat)
    # The solvers use the default, unnormalised forward FFT. Convert to
    # Fourier series coefficients before evaluating on a different grid.
    coeff = u_hat / n
    # irfft reconstructs the negative modes. The dealiased Nyquist mode is zero.
    positive = slice(0, n // 2 + 1)
    ux_hat = 1j * xi[positive] * coeff[positive]
    ux = fft.irfft(ux_hat, n=4*n, norm="forward")
    mass = length * coeff[0].real
    energy = length * np.sum(np.abs(coeff)**2)
    return ux.min(), mass, energy


def simulate(alpha, n, dt_max, end, length, thresholds):
    """Return dt, history [t, min(u_x), M, E2], first crossings and stop reason."""
    steps = int(np.ceil(end / dt_max))
    dt = end / steps
    x_left, x_right = domain(length)
    x = np.linspace(x_left, x_right, n, endpoint=False)
    xi = 2 * np.pi * fft.fftfreq(n, d=length / n)
    u_0 = initial_profile(x, length)

    # Operator 8 handles |xi|^(-alpha) and preserves the mean. At alpha=0
    # it is unit-speed transport. Pass alpha explicitly to each Fourier step.
    linear = solver_linear(u_0, k=dt/2, L=length, T=end, N=n,
                           L_op="8", mode="fourier")
    nonlinear = solver_nonlinear(u_0, k=dt, L=length, T=end, N=n,
                                 N_op="1", mode="fourier", dealias=True)
    u_hat = fft.fft(u_0) * nonlinear.dealias_mask

    t_star = length / (2 * np.pi)
    history = [(0., *diagnostics(u_hat, xi, length))]
    hits = {s: (0. if history[0][1] <= -s else None) for s in thresholds}
    status = "completed"
    # Follow Burgers to the last smooth time step, even after T_100.
    # The power-law comparison only needs the first crossing times.
    for j in range(1, steps + 1):
        t = j * dt
        if alpha == 0 and t >= t_star:
            status = "classical_limit"
            break

        # One Strang step. Both solvers work on the same full Fourier array.
        with np.errstate(over="ignore", invalid="ignore"):
            u_hat = linear.fourier_step(u_hat, xi, alpha=alpha)
            u_hat = nonlinear.N_1_fourier_step(u_hat, xi)
            u_hat = linear.fourier_step(u_hat, xi, alpha=alpha)
            obs = diagnostics(u_hat, xi, length)

        if not np.all(np.isfinite(obs)):
            status = "nonfinite"
            break
        prev_t, prev_m = history[-1][:2]
        m = obs[0]
        for s in hits:
            if hits[s] is None and m <= -s:
                hits[s] = prev_t + dt * (-s - prev_m) / (m - prev_m)
        history.append((t, *obs))
        if alpha != 0 and all(value is not None for value in hits.values()):
            status = "largest_threshold_reached"
            break
    return dt, np.array(history), hits, status


def plot_burgers(histories, length, levels=(20, 40, 100)):
    """Exact moving-frame profiles and computed slope magnitudes near breaking."""
    plt.rcParams.update({
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.edgecolor": "#3c4750", "axes.linewidth": .75,
        "axes.labelsize": 11, "legend.fontsize": 9,
        "text.color": "#172532", "axes.labelcolor": "#172532",
        "xtick.color": "#293b4a", "ytick.color": "#293b4a",
        "pdf.fonttype": 42,
    })
    tstar = length / (2 * np.pi)
    fig, (p, q) = plt.subplots(1, 2, figsize=(7.35, 3.2),
                              gridspec_kw={"width_ratios": [1, 1.2]})
    fig.subplots_adjust(left=.09, right=.985, bottom=.18, top=.84, wspace=.34)
    for ax in (p, q):
        ax.tick_params(length=3, width=.7, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7e0e6", linewidth=.6)

    # v(t,x) = u(t,x+t). In this frame the characteristic with the
    # steepest descent starts at x=L/4 and has speed v_0(L/4)=0.
    x_left, x_right = domain(length)
    a = np.linspace(x_left, x_right, 4001)
    v0 = initial_profile(a, length)
    for time, label, ls in [
        (0., r"$0$", (0, (3, 2))),
        (tstar / 2, r"$t^*/2$", "-."),
        (tstar - 1 / 100, r"$T_{100}$", "-"),
    ]:
        x = a + time * v0
        p.plot(x, v0, label=label, ls=ls, lw=1.65)
    p.set(xlabel=r"$x$", ylabel=r"$v(t,y)$",
          xlim=(x_left, x_right), ylim=(-1.09, 1.09))
    ticks = [-1, -.5, 0, .5, 1]
    p.set_xticks(np.linspace(x_left, x_right, 5))
    p.set_yticks(ticks)
    p.xaxis.set_major_formatter("{x:g}")
    p.yaxis.set_major_formatter("{x:g}")
    p.legend(loc="lower center", bbox_to_anchor=(.5, 1.018), frameon=False,
             handlelength=2, handletextpad=.4, ncol=3, columnspacing=1.25,
             borderaxespad=0.)

    # Zoom in on the interval containing T_20, T_40 and T_100.
    t_left, t_right = 0.26, 0.321
    slope_bottom, slope_top = 15, 400
    styles = ["-.", "--", "-"]
    colors = ["C3", "C4", "C6"]

    for n, ls, color in zip(sorted(histories), styles, colors):
        history = histories[n]
        q.plot(history[:, 0], -history[:, 1], ls=ls,
            color=color, lw=1.65, label=str(n))

    # Sample the exact curve uniformly in log slope up to the plot boundary.
    slope = np.geomspace(1 / (tstar - t_left), slope_top, 900)
    q.plot(tstar - 1 / slope, slope, color="black", ls=(0, (3, 2)),
           lw=1.25, label="Exact")
    q.set_yscale("log")
    q.set(xlabel=r"$t$", ylabel=r"$-\min_y v_y(t,y)$",
          xlim=(t_left, t_right), ylim=(slope_bottom, slope_top))
    q.set_xticks([.26, .27, .28, .29, .30, .31, tstar],
                 labels=["0.26", "0.27", "0.28", "0.29", "0.30", "0.31", r"$t^*$"])
    y_ticks = [20, 40, 100, 200, 400]
    q.set_yticks(y_ticks, labels=y_ticks)
    q.yaxis.set_minor_locator(NullLocator())
    q.axvline(tstar, color="#627282", lw=1, ls=":")
    for s in levels:
        ts = tstar - 1 / s
        q.scatter(ts, s, color="black", s=15, zorder=4)
        q.annotate(fr"$T_{{{s}}}$", (ts, s), xytext=(-5, 7),
                   textcoords="offset points", ha="right", fontsize=10)
    q.legend(loc="lower center", bbox_to_anchor=(.5, 1.018), frameon=False,
             ncol=4, columnspacing=.8, handlelength=1.8, handletextpad=.35,
             borderaxespad=0.)

    plt.show()


def main():
    length, end = 2., 2.
    levels = (20, 40, 100)
    thresholds = (5, 10, *levels)
    grids = (512, 1024, 2048)
    steps = (5.e-4, 2.5e-4)
    histories = {}
    tstar = length / (2 * np.pi)
    print(f"Exact Burgers breaking time t* = {tstar:.9f}")
    for s in thresholds:
        print(f"T_{s} = {tstar - 1/s:.9f}")
    for alpha in (0., 0.5):
        for n in grids:
            for dt in steps:
                h, values, hits, status = simulate(alpha, n, dt, end, length, thresholds)
                if status == "nonfinite":
                    raise ArithmeticError("Non-finite diagnostic")
                if alpha == 0 and dt == min(steps):
                    histories[n] = values
                print(f"alpha={alpha:4.1f}  N={n}  dt={h:g}  " +
                      "  ".join(f"T{s}={x:.9f}" if x is not None else f"T{s}=---"
                                for s, x in hits.items()))
                if alpha == 0:
                    E2 = values[:, 3]
                    print(f"  min slope = {values[:, 1].min():.6f}, "
                          f"max relative E2 drift = {abs(E2/E2[0]-1).max():.3e}")
    plot_burgers(histories, length, levels)


if __name__ == "__main__":
    main()
