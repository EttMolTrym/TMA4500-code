import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from scipy import fft
from scipy.special import ellipj, ellipk


from solver import solver_linear
from solver_nonlinear import solver_nonlinear


animate = False

L = 10 #length
N = 512 #grid
T = 2.0 # end of time
dt = 0.01 #* (L/N)
L_operation = "4.5"
N_operation = "1"
alpha_val = -0.0

x = np.arange(N) * L/N

def u_0(x):
    return np.exp(-10*(x - L/2)**2)
def u_0_2(x):
    return np.sin(2 * np.pi * x / L)
def u_0_multi(x):
    return np.sin(2 * np.pi * x / L) + 0.5 * np.sin(6 * np.pi * x / L)
def u_0_sech(x, beta):
    return beta * (np.cosh(x))**(-2)

m = 0.8
n_waves = 1
K = ellipk(m)
kappa = 2 * n_waves * K / L   # makes the solution periodic on [0, L)
A = 0.0
a = 0.022**2
b = 0
if L_operation == "4.5":
    a = 1/6
    b = 1

def kdv_cnoidal(x, t, m, kappa,a,b, A=0.0):
    c = b + A + 4 * a * kappa**2 * (2*m - 1)
    _, cn, _, _ = ellipj(kappa * (x - c*t), m)
    return A + 12 *a* m * kappa**2 * cn**2

u_initial = kdv_cnoidal(x, 0.0, m, kappa,a,b,A)

#u_initial = u_0_2(x)
#u_initial = u_0_sech(x, 5)

solver_fourier = solver_linear(u_initial, dt/2, L, T, N,L_op= L_operation,  mode ="fourier")
solver_fourier_n = solver_nonlinear(u_initial, dt, L, T, N,N_op= N_operation,  mode ="fourier")

Nt = int(T / dt)
U_split = np.zeros((Nt + 1, N))
U_split[0, :] = u_initial

# Fourier wave numbers used by the linear solver
h = L / N
xi = 2 * np.pi * fft.fftfreq(N, d=h)

u = u_initial.copy()
u_hat = fft.fft(u)
for n in range(Nt):
    # First half linear step
    u_hat = solver_fourier.fourier_step(u_hat, xi, alpha = alpha_val, a = a, b = b)

    # Full nonlinear step
    u_hat = solver_fourier_n.N_1_fourier_step(u_hat, xi)

    # Second half linear step
    u_hat = solver_fourier.fourier_step(u_hat, xi, alpha = alpha_val, a = a, b = b)

    U_split[n + 1, :] = fft.ifft(u_hat).real


print(dt/(L/N)**2)




if not animate:
    times = np.arange(Nt + 1) * dt
    dx = L / N

    # --------------------------------------------------
    # Conserved quantities and diagnostics
    # --------------------------------------------------
    mass = dx * np.sum(U_split, axis=1)

    U_hat = fft.fft(U_split, axis=1)
    Ux = fft.ifft(1j * xi[None, :] * U_hat, axis=1).real

    minimum_slope = np.min(Ux, axis=1)

    l2_squared = dx * np.sum(U_split**2, axis=1)
    h1_squared = dx * np.sum(U_split**2 + Ux**2, axis=1)

    mass_error = mass - mass[0]
    l2_error = l2_squared - l2_squared[0]
    h1_error = h1_squared - h1_squared[0]

    print(f"alpha: {alpha_val}")
    print(f"Final simulated time: {times[-1]:.6f}")
    print(f"Maximum mass drift: {np.max(np.abs(mass_error)):.3e}")
    print(f"Maximum L2-energy drift: {np.max(np.abs(l2_error)):.3e}")
    print(f"Maximum H1-energy drift: {np.max(np.abs(h1_error)):.3e}")
    print(f"Initial minimum slope: {minimum_slope[0]:.6f}")
    print(f"Final minimum slope: {minimum_slope[-1]:.6f}")
    print(f"Most negative slope: {np.min(minimum_slope):.6f}")

    # Consistent formatting for report figures
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 14,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "lines.linewidth": 1.6,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    # --------------------------------------------------
    # Figure 1: Conservation errors
    # --------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(times, mass_error, label=r"Mass: $M(t)-M(0)$")
    ax.plot(times, l2_error, label=r"$L^2$ energy: $E_2(t)-E_2(0)$")
    # Uncomment if the H1 quantity is theoretically conserved
    # for your chosen equation:
    # ax.plot(times, h1_error, label=r"$H^1$ energy: $E_1(t)-E_1(0)$")

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel("Deviation from initial value")
    ax.set_title("Conservation errors")
    ax.legend()
    fig.tight_layout()
    plt.show()

    # --------------------------------------------------
    # Figure 2: Minimum spatial derivative
    # --------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(times, minimum_slope)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"$\min_{x\in[0,L)} u_x(t,x)$")
    ax.set_title("Evolution of the minimum slope")

    fig.tight_layout()
    plt.show()

    # --------------------------------------------------
    # Figure 3: Numerical solution versus exact solution
    # --------------------------------------------------
    if L_operation in ("4", "4.5"):
        u_exact_final = kdv_cnoidal(
            x, times[-1], m, kappa, a, b, A
        )

        l2_error_final = np.sqrt(
            dx * np.sum((U_split[-1] - u_exact_final)**2)
        )
        linf_error_final = np.max(
            np.abs(U_split[-1] - u_exact_final)
        )

        print(f"Final L2 error: {l2_error_final:.3e}")
        print(f"Final Linf error: {linf_error_final:.3e}")

        fig, ax = plt.subplots(figsize=(7.2, 4.5))

        ax.plot(x, U_split[-1], label="Numerical solution")
        ax.plot(
            x, u_exact_final, "--",
            label="Exact cnoidal solution"
        )

        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$u(T,x)$")
        #ax.set_title(f"Solution at final time $T={times[-1]:g}$")
        ax.legend()

        fig.tight_layout()
        plt.show()


elif animate:

    fig, ax = plt.subplots()


    line_fourier, = ax.plot(
        x,
        U_split[0, :],
        label="Fourier"
    )

    ax.set_xlim(0, L)

    ax.set_ylim(
        1.1 * U_split.min(),
        1.1 * U_split.max()
    )

    ax.set_xlabel("x")
    ax.set_ylabel("u(t,x)")
    ax.legend()
    m_string = ""
    if L_operation == "5":
        m_string = "~ m(xi)=1/xi^2"
    elif L_operation == "6":
        m_string = "~ m(xi)=1/|xi|^(1/2)"
    elif L_operation == "7":
        m_string = "~ m(xi)=(tanh(xi)/xi)^(1/2)"
    elif L_operation == "1":
            m_string = "= 1"
    elif L_operation == "2":
        m_string = "= -del_x"
    elif L_operation == "3":
        m_string = "= 1+del_xx"
    elif L_operation == "4":
            m_string = "= del_xx"

    def update_2(n):

        line_fourier.set_ydata(U_split[n, :])

        t = n * dt

        ax.set_title(f"$u_t + Lu_x + uu_x = 0$, L {m_string},  $t = {t:.2f}$" )

        return line_fourier,


    animation = FuncAnimation(
        fig,
        update_2,
        frames=U_split.shape[0],
        interval=50,
        blit=False,
        repeat=True
    )

    plt.show()
