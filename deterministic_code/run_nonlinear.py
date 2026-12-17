import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from solver_nonlinear import *

animate = True

L = 10
N = 100
T = 1.8
k = 0.05 * (L/N)
N_operation = "1"

x = np.arange(N) * L/N

def u_0(x):
    return np.exp(-10 * (x - L/2)**2)
def u_0_2(x):
    return np.sin(2 * np.pi * x / L)


solver_fourier_n = solver_nonlinear(u_0_2(x), k, L, T, N,N_op= N_operation,  mode ="fourier")
solver_regular_n = solver_nonlinear(u_0_2(x), k, L, T, N,N_op= N_operation,  mode ="regular")

U_fourier = solver_fourier_n.solve()
U_regular = solver_regular_n.solve()



print(k/(L/N)**2)
Nt = int(T/k +1)

if not animate:
    plt.plot(x, U_fourier[-1,:], label="Last step")
    plt.plot(x, U_fourier[3*(Nt//4),:], label="3/4")
    plt.plot(x, U_fourier[2*Nt//4,:], label="1/2")
    plt.plot(x, U_fourier[1*Nt//4,:], label="1/4")
    plt.plot(x, U_fourier[0,:], label = "first step")
    plt.legend()
    plt.show()

elif N_operation == "1":

    fig, ax = plt.subplots()

    dt = k

    line_fourier, = ax.plot(
        x,
        U_fourier[0, :],
        label="Fourier"
    )
    line_regular, = ax.plot(
            x, U_regular[0, :],
            label="Regular"
        )

    ax.set_xlim(0, L)

    ax.set_ylim(
        1.1 * U_fourier.min(),
        1.1 * U_fourier.max()
    )

    ax.set_xlabel("x")
    ax.set_ylabel("u(t,x)")
    ax.legend()

    def update_2(n):

        line_fourier.set_ydata(U_fourier[n, :])
        line_regular.set_ydata(U_regular[n, :])

        t = n * dt

        ax.set_title(
            f"$u_t + uu_x = 0$,  $t = {t:.2f}$"
        )

        return line_fourier,


    animation = FuncAnimation(
        fig,
        update_2,
        frames=U_fourier.shape[0],
        interval=10,
        blit=False,
        repeat=True
    )

    plt.show()
