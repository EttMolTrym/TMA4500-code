import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from scipy import fft
from scipy.special import ellipj, ellipk


from solver import solver_linear
from solver_nonlinear import solver_nonlinear



L = 10 #length
N = 512*2 #grid
T = 2.0 # end of time
dt = 0.01 #* (L/N)
L_operation = "4.5"
N_operation = "1"
alpha_val = -0.0

x = np.arange(N) * L/N


m = 0.8
n_waves = 1
K = ellipk(m)
kappa = 2 * n_waves * K / L   # makes the solution periodic on [0, L)
A = 0.0

if L_operation == "4.5":
    a = 1/6
    b = 1

def kdv_cnoidal(x, t, m, kappa,a,b, A=0.0):
    c = b + A + 4 * a * kappa**2 * (2*m - 1)
    _, cn, _, _ = ellipj(kappa * (x - c*t), m)
    return A + 12 *a* m * kappa**2 * cn**2


dt_arr = 0.01 * 0.5**np.arange(6)   # 0.01, 0.005, ... a factor 2 each time
l2_errors = []
linf_errors = []

h = L / N
xi = 2 * np.pi * fft.fftfreq(N, d=h)

for delta_t in dt_arr:
    Nt = int(round(T / delta_t))
    t_final = Nt * delta_t

    u_initial = kdv_cnoidal(x, 0.0, m, kappa, a, b, A)

    solver_fourier   = solver_linear(u_initial, delta_t/2, L, T, N, L_op=L_operation, mode="fourier")
    solver_fourier_n = solver_nonlinear(u_initial, delta_t, L, T, N, N_op=N_operation, mode="fourier")

    u_hat = fft.fft(u_initial)
    for _ in range(Nt):
        u_hat = solver_fourier.fourier_step(u_hat, xi, alpha=alpha_val, a=a, b=b)
        u_hat = solver_fourier_n.N_1_fourier_step(u_hat, xi)
        u_hat = solver_fourier.fourier_step(u_hat, xi, alpha=alpha_val, a=a, b=b)

    u_num   = fft.ifft(u_hat).real
    u_exact = kdv_cnoidal(x, t_final, m, kappa, a, b, A)

    l2_errors.append(np.sqrt(h * np.sum((u_num - u_exact)**2)))
    linf_errors.append(np.max(np.abs(u_num - u_exact)))

l2_errors = np.array(l2_errors)
linf_errors = np.array(linf_errors)

# Observed order of convergence between successive refinements
orders = np.log(l2_errors[:-1] / l2_errors[1:]) / np.log(dt_arr[:-1] / dt_arr[1:])
print("Observed orders (L2):", orders)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.loglog(dt_arr, l2_errors, "o-", label=r"$L^2$ error")
ax.loglog(dt_arr, linf_errors, "s-", label=r"$L^\infty$ error")

# Reference slope (Strang splitting should be order 2)
ax.loglog(dt_arr, l2_errors[0] * (dt_arr/dt_arr[0])**2, "k--", label=r"$\mathcal{O}(\Delta t^2)$")

ax.set_xlabel(r"$\Delta t$", fontsize =16)
ax.set_ylabel("Error at $t=T$", fontsize = 16)
ax.legend(fontsize=14)
fig.tight_layout()
plt.show()

