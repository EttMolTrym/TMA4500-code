"""Periodic deterministic power-law wave experiment. Requires numpy and matplotlib."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def simulate(alpha, n, dt_max, end, length, thresholds):
    # Real Fourier series with coefficients normalized by 1/N.
    k = np.arange(n // 2 + 1)
    xi = 2 * np.pi * k / length
    keep = 3 * k < n
    x = length * np.arange(n) / n
    v = np.fft.rfft(np.sin(2 * np.pi * x / length), norm="forward")
    v[~keep] = 0
    omega = np.zeros_like(xi)
    active = keep & (k > 0)
    omega[active] = xi[active] ** (1 - alpha)
    # The combined linear operator annihilates the constant mode.
    steps = int(np.ceil(end / dt_max))
    h = end / steps
    half = np.exp(-0.5j * h * omega)

    def burgers(w):
        u = np.fft.irfft(w, n=n, norm="forward")
        product = np.fft.rfft(u * u, norm="forward")
        product[~keep] = 0
        return -0.5j * xi * product

    def diagnostics(w):
        # Zero-padding samples the derivative between the evolution grid nodes.
        slope = np.fft.irfft(1j * xi * w, n=4*n, norm="forward").min()
        mass = length * w[0].real
        energy = length * (abs(w[0])**2 + 2 * np.sum(abs(w[1:])**2))
        return slope, mass, energy

    tb = length / (2 * np.pi)
    history = [(0., *diagnostics(v))]
    hits = {s: (0. if history[0][1] <= -s else None) for s in thresholds}
    status = "completed"
    for j in range(1, steps + 1):
        t = j * h
        if alpha == 0 and t >= tb:
            status = "classical_limit"
            break
        with np.errstate(over="ignore", invalid="ignore"):
            w = half * v
            a = burgers(w)
            b = burgers(w + h*a/2)
            c = burgers(w + h*b/2)
            d = burgers(w + h*c)
            v = half * (w + h*(a + 2*b + 2*c + d)/6)
            obs = diagnostics(v)
        if not np.all(np.isfinite(obs)):
            status = "nonfinite"
            break
        prev_t, prev_m = history[-1][:2]
        m = obs[0]
        for s in thresholds:
            if hits[s] is None and m <= -s:
                hits[s] = prev_t + h * (-s - prev_m) / (m - prev_m)
        history.append((t, *obs))
        if all(value is not None for value in hits.values()):
            status = "largest_threshold_reached"
            break
    return h, np.array(history), hits, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0, -0.4, 0.5])
    parser.add_argument("--grids", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--dt", nargs="+", type=float, default=[0.002, 0.001])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[5, 10, 20, 100])
    parser.add_argument("--end", type=float, default=5.)
    parser.add_argument("--length", type=float, default=10.)
    parser.add_argument("--out", type=Path, default=Path("power_law_results"))
    args = parser.parse_args()
    positive = [args.end, args.length, *args.dt, *args.thresholds]
    if any(v <= 0 or not np.isfinite(v) for v in positive):
        parser.error("Time, length, steps and thresholds must be positive and finite.")
    if not all(np.isfinite(args.alphas)) or min(args.grids) < 8:
        parser.error("Use finite exponents and grids of at least eight points.")
    args.out.mkdir(parents=True, exist_ok=False)
    fig, panels = plt.subplots(len(args.alphas), 1, squeeze=False,
                               figsize=(7, 3.3 * len(args.alphas)), constrained_layout=True)
    tb = args.length / (2*np.pi)
    fields = ("alpha N L requested_end dt threshold crossing exact_crossing "
              "crossing_error last_time min_slope max_abs_mass_drift "
              "max_rel_E2_drift status").split()
    with (args.out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for alpha, ax in zip(args.alphas, panels[:, 0]):
            for n in args.grids:
                for dt in args.dt:
                    h, hist, hits, status = simulate(alpha, n, dt, args.end,
                                                     args.length, args.thresholds)
                    t, m, mass, energy = hist.T
                    name = f"alpha_{alpha}_N_{n}_dt_{dt}"
                    np.savez_compressed(args.out / (name + ".npz"), t=t, min_slope=m,
                                        mass=mass, E2=energy)
                    for s, hit in hits.items():
                        exact = max(0., tb - 1/s) if alpha == 0 else None
                        err = hit-exact if hit is not None and exact is not None else None
                        writer.writerow(dict(zip(fields, (
                            alpha, n, args.length, args.end, h, s, hit, exact, err, t[-1],
                            m.min(), max(abs(mass-mass[0])),
                            max(abs(energy/energy[0]-1)), status))))
                    file.flush()
                    print(name, status, "crossings:", hits, flush=True)
                    if dt == min(args.dt):
                        ax.plot(t, -m, label=f"N={n}")
            if alpha == 0:
                stop = min(args.end, tb - 1/max(max(args.thresholds), 2/tb))
                times = np.linspace(0, stop, 600)
                ax.plot(times, 1/(tb-times), "k--", label="Exact")
            ax.set(title=f"alpha = {alpha:g}", xlabel="Time", ylabel="Magnitude of minimum slope",
                   yscale="log")
            ax.legend()
    fig.savefig(args.out / "slopes.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
