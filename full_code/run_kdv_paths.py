import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from OU import Ornstein_Uhlenbeck, Euler_Maruyama
import numpy as np
from scipy import fft
from det_base import solver_linear, solver_nonlinear
from plotting import compute_diagnostics, print_summary, plot_diagnostics, animate_solution, comp_steep_path


animate = False
big_print = False

L = 2 #length
N = 1024 #grid
T = 2.0 # end of time
dt = 0.0001 #* (L/N)
L_operation = "4.5"
N_operation = "1"
alpha_val = -0.0

#L, T, dt, N = 2.0, 2.0, 0.0005, 2048
def krus_zeb(x):    
    return np.cos(np.pi * x)

x = np.arange(N) * L/N

def u_0_2(x):
    return np.sin(2 * np.pi * x / L)
def u_0_gauss(x):
    return np.exp(-10 * (x - L/2)**2)


# u_initial = u_0_2(x)
u_initial = krus_zeb(x)
#u_initial = u_0_gauss(x)
h = L / N
dx = h
xi = 2 * np.pi * fft.fftfreq(N, d=h)

Nt = int(T / dt)

N_runs = 3
times = np.arange(Nt + 1) * dt
 
# ---------------------------------------------------------------
# Generate independent OU paths (vectorized). Each column is one realization.
# ---------------------------------------------------------------
print("started")
stochastic_process = Ornstein_Uhlenbeck(
    T=T, lamb=2, sigma=1.0, eta0= "random", N=Nt, seed=1
)
eta_paths, tau_paths = stochastic_process.solve_monte_carlo(N_runs)
# The solver multiplies each half-step by dt/2, so supply the average
# random-clock rate over each full time step.
clock_rates = np.diff(tau_paths, axis=0) / dt          # (Nt, N_runs)
# t_mid = 0.5 * (times[:-1] + times[1:])
# clock_rates = (1.0 - t_mid)[:, None]  # shape (Nt, 1)
print("monte carlo finished")
rates = 1.0 + eta_paths
min_per_run = rates.min(axis=0)  # one minimum per run, taken over time

for threshold in (0.0, 0.1, 0.2, 0.3):
    count = np.count_nonzero(min_per_run <= threshold)
    print(f"1 + eta <= {threshold:.1f}: {count}/{N_runs} runs")

# Find the lowest sampled rate across all runs and when it occurred.
n, j = np.unravel_index(rates.argmin(), rates.shape)
print(f"Lowest rate: {rates[n, j]:.4f} at t={n * dt:.3f} in run {j + 1}")

# substeps = 10
# clock_rates = np.repeat(clock_rates, substeps, axis=0)
# dt = dt / substeps
# Nt = len(clock_rates)
# times = np.arange(Nt + 1) * dt

# Solutions have shape (realization, time, space).
U_stochastic = np.empty((N_runs, Nt + 1, N))
U_deterministic = np.empty((Nt + 1, N))

# ---------------------------------------------------------------
# Deterministic reference: same equation and initial condition, without noise.
# ---------------------------------------------------------------
linear_det = solver_linear(u_initial, dt / 2, L, T, N, L_op=L_operation, mode="fourier")
nonlinear_det = solver_nonlinear(u_initial, dt, L, T, N,dealias=True, N_op=N_operation, mode="fourier")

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
    anim = animate_solution(
        x, times, U_deterministic, U_stochastic, xi,
        clock_rates=clock_rates,   # shape (Nt, N_runs), already computed above
        path_index=0,              # which realization to follow
        show_all=False,            # True: draw the other runs faintly (N_runs > 1)
        frame_step=5,              # every 5th time step becomes a frame
        interval=30,# ms between frames
        save_path= None #"ZK_noise_comp.html"   
    )
    diag = compute_diagnostics(U_deterministic, U_stochastic, xi, dx)
    print_summary(times, diag, L_operation, N_runs)
    # fig, axes= comp_steep_path(times, diag, clock_rates, include_all=True,
    # title=None,#r"Zabusky–Kruskal steepening, $\lambda=2$, $\sigma=1$",
    # save_path=None #"ZK_steepening_paths.pdf",
    # )
    

else:
    diag = compute_diagnostics(U_deterministic, U_stochastic, xi, dx)
    print_summary(times, diag, L_operation, N_runs)
    #plot_diagnostics(times, diag, dt, N, N_runs)
    fig, axes= comp_steep_path(
    times, diag, clock_rates,
    include_all=True,
    title=None,#r"Zabusky–Kruskal steepening, $\lambda=2$, $\sigma=1$",
    save_path=None #"ZK_steepening_paths.pdf",
)


plt.show()

#---------------------
if big_print:
    def run_with_rates(rates, a, u_initial):
        """rates: (Nt, M) average clock rate per time step."""
        M = rates.shape[1]
        lin = solver_linear(u_initial, dt/2, L, T, N, L_op=L_operation,
                            mode="fourier", ou_process=rates[:, :, None])
        non = solver_nonlinear(u_initial, dt, L, T, N, N_op=N_operation, mode="fourier")
        m = fft.fftfreq(N) * N
        u_hat = np.tile(fft.fft(u_initial), (M, 1))
        min_ux = np.empty((Nt + 1, M)); E2 = np.empty((Nt + 1, M)); tail = np.empty((Nt + 1, M))

        def diag(n, u_hat):
            min_ux[n] = fft.ifft(1j * xi * u_hat, axis=-1).real.min(axis=-1)
            p = np.abs(u_hat) ** 2
            E2[n] = p.sum(-1) * h / N
            tail[n] = p[:, np.abs(m) > N / 6].sum(-1) / p.sum(-1)

        diag(0, u_hat)
        for n in range(Nt):
            u_hat = lin.fourier_step(u_hat, xi, a=a, step=n)
            u_hat = non.N_1_fourier_step(u_hat, xi)
            u_hat = lin.fourier_step(u_hat, xi, a=a, step=n)
            diag(n + 1, u_hat)
        return min_ux, E2, tail

    t_mid = (np.arange(Nt) + 0.5) * dt          # exact step average for a linear rate
    ramp = lambda s, eps=None: (np.maximum(1 - s * t_mid, eps) if eps is not None
                                else 1 - s * t_mid)[:, None]
    pause = lambda t1, D: np.where((t_mid > t1) & (t_mid < t1 + D), 0.0, 1.0)[:, None]

    min_ux, E2, tail = run_with_rates(clock_rates, 0.022**2, u_initial)   # a as in your run
    r = clock_rates[:, 0]
    tstar = times[np.argmin(min_ux[:, 0])]
    drift = np.abs(E2[:, 0] - E2[0, 0]) / E2[0, 0]
    print("t* (steepest):", tstar, " first drift>1e-8 at:", times[np.argmax(drift > 1e-8)])
    i = int(tstar / dt)
    print("rate at t*:", r[min(i, len(r)-1)], " min rate:", r.min(), "at", times[:-1][np.argmin(r)])
    w = int(0.3 / dt)                                   # window ~ Burgers time 1/pi
    budget = np.convolve(r, np.ones(w), "valid") * dt   # = tau(t+0.3) - tau(t)
    print("smallest dispersion budget over 0.3:", budget.min(), "at", times[np.argmin(budget)])


    def slope_vs_N(Nn, rates, a, u0f):
        hh = L / Nn; xn = np.arange(Nn) * hh
        xin = 2*np.pi*fft.fftfreq(Nn, d=hh); u0 = u0f(xn)
        lin = solver_linear(u0, dt/2, L, T, Nn, L_op="4.5", mode="fourier", ou_process=rates[:, :, None])
        non = solver_nonlinear(u0, dt, L, T, Nn, N_op="1", mode="fourier")
        uh = np.tile(fft.fft(u0), (rates.shape[1], 1)); mu = np.empty(Nt + 1)
        mu[0] = fft.ifft(1j*xin*uh, axis=-1).real.min()
        E = np.empty(Nt + 1); E[0] = (np.abs(uh)**2).sum()

        for n in range(Nt):
            uh = lin.fourier_step(uh, xin, a=a, step=n); uh = non.N_1_fourier_step(uh, xin)
            uh = lin.fourier_step(uh, xin, a=a, step=n)
            mu[n+1] = fft.ifft(1j*xin*uh, axis=-1).real.min()
            E[n+1] = (np.abs(uh)**2).sum()
        return mu, np.abs(E - E[0]) / E[0]

    for Nn in (1024, 2048, 4096):
        mu,dr = slope_vs_N(Nn, clock_rates, 0.022**2, krus_zeb)
        for t in (1.46, 1.50, 1.5204, 1.55, 1.60, 1.6429):
            print(Nn, t, round(mu[int(t/dt)], 1), f"rate={clock_rates[int(t/dt),0]:.4f}")
        print(Nn, "drift>1e-8 at", times[np.argmax(dr > 1e-8)])
        print(Nn, mu.min(), times[np.argmin(mu)])