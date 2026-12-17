import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from solver import *

animate = True

L = 10
N = 100
T = 5
k = 0.05 * (L/N)
L_operation = "5"

x = np.arange(N) * L/N

def u_0(x):
    return np.exp(-10*(x - L/2)**2)
def u_0_2(x):
    return np.sin(2 * np.pi * x / L)
def u_0_multi(x):
    return np.sin(1 * np.pi * x / L) + np.sin(3 * np.pi * x / L) #+ 2*np.sin(4 * np.pi * x / L)



solver_fourier = solver_linear(u_0_multi(x), k, L, T, N,L_op= L_operation,  mode ="fourier")


U_fourier = solver_fourier.solve()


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

elif animate:

    fig, ax = plt.subplots()

    dt = k

    line_fourier, = ax.plot(
        x,
        U_fourier[0, :],
        label="Fourier"
    )

    ax.set_xlim(0, L)

    ax.set_ylim(
        1.1 * U_fourier.min(),
        1.1 * U_fourier.max()
    )

    ax.set_xlabel("x")
    ax.set_ylabel("u(t,x)")
    ax.legend()
    m_string = ""
    if L_operation == "5":
        m_string = "1/xi^2"
    elif L_operation == "6":
        m_string = "1/|xi|^(1/2)"
    elif L_operation == "7":
        m_string = "(tanh(xi)/xi)^(1/2)"

    def update_2(n):

        line_fourier.set_ydata(U_fourier[n, :])

        t = n * dt

        ax.set_title(f"$u_t + Lu_x = 0$, L ~ m(xi)={m_string},  $t = {t:.2f}$" )

        return line_fourier,


    animation = FuncAnimation(
        fig,
        update_2,
        frames=U_fourier.shape[0],
        interval=5,
        blit=False,
        repeat=True
    )

    plt.show()
