import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft, irfft, rfftfreq

L = 2
profiles = {
    "Cosine": lambda x: np.cos(2*np.pi*x/L),
    "Gaussian": lambda x: np.exp(-10*(x - L/2)**2)
}

grids = [(512, 0.0005), (1024, 0.0005),
         (1024, 0.00025), (2048, 0.00025),
         (2048, 0.000125), (4096, 0.000125)]
plot_grid = (1024, 0.0005)


def solve(u0, N, dt, T=0.46):
    x = np.arange(N)*L/N
    xi = 2*np.pi*rfftfreq(N, L/N)
    mask = xi < 2*np.pi*N/(3*L)

    # Whitham half-step, with omega = xi*ell(xi) for xi >= 0
    omega = np.sqrt(xi*np.tanh(xi))
    half = np.exp(-0.5j*dt*omega)

    def burgers(v):
        u = irfft(v, N)
        return -0.5j*xi*rfft(u**2)*mask

    u_hat = rfft(u0(x))
    history = []
    for i in range(round(T/dt) + 1):
        ux = 1j*xi*u_hat
        if N % 2 == 0:
            ux[-1] = 0  # Nyquist mode
        slope = irfft(ux, N).min()
        slope4 = 4*irfft(ux, 4*N).min()  # same derivative sampled at 4N points
        if not np.isfinite(slope):
            raise FloatingPointError("Nonfinite slope")
        history.append((i*dt, slope, slope4))
        if slope <= -100:
            break

        v = half*u_hat*mask
        k1 = burgers(v)
        k2 = burgers(v + dt*k1/2)
        k3 = burgers(v + dt*k2/2)
        k4 = burgers(v + dt*k3)
        u_hat = half*(v + dt*(k1 + 2*k2 + 2*k3 + k4)/6)

    return np.array(history).T


def crossing(t, slope, S):
    hits = np.flatnonzero(slope <= -S)
    if not len(hits):
        return np.nan
    i = hits[0]
    if i == 0:
        return t[0]
    return np.interp(S, -slope[i-1:i+1], t[i-1:i+1])


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    x = np.linspace(0, L, 1001)
    print("Profile     N     dt          T20        T40        T100      T100 (4N)")
    ax1.grid(True, alpha=0.3)
    for name, u0 in profiles.items():
        for N, dt in grids:
            t, slope, slope4 = solve(u0, N, dt)
            t20, t40, t100 = [crossing(t, slope, S) for S in (20, 40, 100)]
            print(f"{name:8} {N:4}  {dt:.6f}  {t20:.7f}  {t40:.7f}  "
                  f"{t100:.7f}  {crossing(t, slope4, 100):.7f}")

            if (N, dt) == plot_grid:
                ax1.plot(x, u0(x), label=name)
                if np.isfinite(t100):
                    t[-1], slope[-1] = t100, -100
                    ax2.text(t100, -115, f"{t100:.3f}", ha="center", va="top")
                line, = ax2.plot(t, slope)
                ax2.plot([t20, t100], [-20, -100], "o", color=line.get_color())

    ax1.set(xlabel="$x$", ylabel="$u_0(x)$", xlim=(0, L))
    ax1.legend(loc="lower left")

    ax2.set(xlabel="$t$", ylabel=r"$\min_x u_x(t,x)$",
            yscale="symlog", ylim=(-175, -2), xlim=(0, 0.44))
    ticks = [-2, -5, -10, -20, -50, -100]
    ax2.set_yticks(ticks, labels=ticks)
    for ax in (ax1, ax2):
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
    for s in (-20, -100):
        ax2.axhline(s, color="gray", linestyle="--", linewidth=0.8, zorder=0)

    # fig.savefig("whitham_simple.pdf")
    plt.show()


if __name__ == "__main__":
    main()
