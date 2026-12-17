import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from solver import *

animate = False

L = 10
N = 100
T = 1.8
k = 0.01 * (L/N)
L_operation = "5"


x = np.arange(N) * L/N

def u_0(x):
    return np.exp(-10*(x - L/2)**2)
def u_0_2(x):
    return np.sin(2 * np.pi * x / L)

solver_fourier = solver_linear(u_0_2(x), k, L, T, N,L_op= L_operation,  mode ="fourier")
solver_regular = solver_linear(u_0(x), k, L, T, N,L_op= L_operation,  mode ="regular")

U_fourier = solver_fourier.solve()
U_regular = solver_regular.solve()


#print(k/(L/N)**2)
Nt = int(T/k +1)

if not animate:
    dx = L/N
    L_2_energy = np.sqrt(dx)* np.linalg.norm(U_fourier,ord=2, axis = 1 )
    norm_change = L_2_energy - L_2_energy[0]
    l2_energy = dx * np.sum(U_fourier**2, axis=1)
    energy_change = l2_energy - l2_energy[0]
    print(f"L_2 norm {np.max(np.abs(norm_change))}")
    print(f"Energy change {np.max(np.abs(energy_change))}")


    plt.plot(x, U_fourier[-1,:], label="Last step")
    plt.plot(x, U_fourier[3*(Nt//4),:], label="3/4")
    plt.plot(x, U_fourier[2*Nt//4,:], label="1/2")
    plt.plot(x, U_fourier[1*Nt//4,:], label="1/4")
    plt.plot(x, U_fourier[0,:], label = "first step")
    plt.legend()
    plt.show()

else:
    fig, ax = plt.subplots()

    # Initial time
    t = 0

    #fourier plotting
    line_fourier, = ax.plot(
        x, U_fourier[0, :],
        label="Fourier"
    )
    # regular plotting
    line_regular, = ax.plot(
        x, U_regular[0, :],
        label="Regular"
    )

    # analytical solution
    if L_operation == "1":
        line_exact, = ax.plot(
            x, exact_L1(u_0, x, t),
            "--",
            label="Analytical"
        )
    elif L_operation == "2":
            line_exact, = ax.plot(
                x, exact_L2(x, t, L),
                "--",
                label="Analytical"
            )
    elif L_operation == "3":
            line_exact, = ax.plot(
                x, U_fourier[0, :],
                "--",
                label="Analytical"
            )

    ax.set_xlim(0, L)

    ax.set_ylim(
        U_fourier.min() * 1.1,
        U_fourier.max() * 1.1
    )

    ax.set_xlabel("x")
    ax.set_ylabel("u(t,x)")
    ax.legend()

    def update(n):
        t = n * k

        line_fourier.set_ydata(U_fourier[n, :])
        line_regular.set_ydata(U_regular[n, :])
        if L_operation == "1":
            line_exact.set_ydata(exact_L1(u_0, x, t))
            ax.set_title(f"u_t + u_x = 0,  t = {t:.2f}")
        elif L_operation == "2":
            line_exact.set_ydata(exact_L2(x, t, L))
            ax.set_title(f"u_t - u_xx = 0,  t = {t:.2f}")
        elif L_operation == "3":
            line_exact.set_ydata(U_fourier[n, :])
            ax.set_title(f"u_t + u_x + u_xxx = 0,  t = {t:.2f}")

    

        return line_fourier, line_regular, line_exact


    animation = FuncAnimation(
        fig,
        update,
        frames=U_fourier.shape[0],
        interval=10,
        blit=False
    )

    plt.show()