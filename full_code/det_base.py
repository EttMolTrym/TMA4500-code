import numpy as np
from scipy import fft

class solver_linear:
    def __init__(self, u_0, k, L, T, N,L_op = "1", mode = "regular", ou_process = []):
        self.k = k #step length time
        self.L = L #length in space
        self.N = N #number of steps
        self.Nt = int(T/k) #number of time steps
        self.L_op = L_op #what operator L is
        self.mode = mode #to choose between fourier or regular
        self.u_0 = u_0 #initial condition
        self.stochastic = ou_process
        self.ou_step = 1
    
    def fourier(self):
        """
        Compute the full solution using Fourier time steps.
        """

        h = self.L / self.N
        xi = 2 * np.pi * fft.fftfreq(self.N, d=h)

        U = np.zeros((self.Nt + 1, self.N))

        u = self.u_0.copy()
        U[0, :] = u
        u = fft.fft(u)

        for n in range(self.Nt):
            u = self.fourier_step(u, xi)
            U[n + 1, :] = fft.ifft(u).real

        return U
    def fourier_step(self, u, xi, alpha = 0.5, a = 1, b = 0, step = 0):
        """
        Perform one Fourier step using the selected L operator.
        """

        u_hat = u
        if len(self.stochastic)<1:
            pass
        else:
            self.ou_step = self.stochastic[step]

        if self.L_op == "1":
            u_hat_new = self.L_1_fourier_step(u_hat, xi)

        elif self.L_op == "2":
            u_hat_new = self.L_2_fourier_step(u_hat, xi)

        elif self.L_op == "3":
            u_hat_new = self.L_3_fourier_step(u_hat, xi)
            
        elif self.L_op == "4":
            u_hat_new = self.L_4_fourier_step(u_hat, xi)

        elif self.L_op == "4.5":
            u_hat_new = self.L_4_5_fourier_step(u_hat, xi, a, b)

        elif self.L_op == "5":
            u_hat_new = self.L_5_fourier_step(u_hat, xi)

        elif self.L_op == "6":
            u_hat_new = self.L_6_fourier_step(u_hat, xi)

        elif self.L_op == "7":
            u_hat_new = self.L_7_fourier_step(u_hat, xi)

        elif self.L_op == "8":
            u_hat_new = self.L_8_fourier_step(u_hat, xi, alpha)
        elif self.L_op == "9":
                    u_hat_new = self.L_9_fourier_step(u_hat, xi, alpha)

        else:
            raise ValueError(
                f"Unknown Fourier operator: {self.L_op}"
            )

        return u_hat_new
    
    def L_1_fourier_step(self, u_hat, xi):
        """
        u_t + u_x = 0
        """
        multiplier = np.exp(-1j * xi * self.k * self.ou_step)

        return multiplier * u_hat

    def L_2_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L = -del_x
        """
        multiplier = np.exp(-xi**2 * self.k * self.ou_step)

        return multiplier * u_hat

    def L_3_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L = 1+del_xx
        """
        multiplier = np.exp(1j * xi * (xi**2 - 1) * self.k * self.ou_step)

        return multiplier * u_hat
    def L_4_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L = del_xx
        """
        multiplier = np.exp(1j *(xi**3 ) * self.k * self.ou_step)

        return multiplier * u_hat
    
    def L_4_5_fourier_step(self,u_hat,xi, a, b):
        """
        u_t + L u_x = 0, L = b + a*del_xx
        """
        multiplier = np.exp(1j * xi * (a * xi**2 - b) * self.k * self.ou_step)

        return multiplier * u_hat

    def L_5_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L ~ m(xi) = 1/xi^2

        Restricted to zero-mean functions, so u_hat(xi=0) = 0.
        """
        mask = xi != 0
        u_hat_new = np.zeros_like(u_hat)

        u_hat_new[mask] = (np.exp(-1j * self.k * self.ou_step / xi[mask]) * u_hat[mask])

        u_hat_new[0] = 0

        return u_hat_new
    
    def L_6_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L ~ m(xi) = 1/|xi|^1/2
        """

        mask = xi != 0
        u_hat_new = np.zeros_like(u_hat)

        multiplier = np.exp(-1j * self.k * xi[mask] * self.ou_step / np.abs(xi[mask])**0.5)

        u_hat_new[mask] = multiplier * u_hat[mask]

        return u_hat_new
    
    def L_7_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L ~ m(xi) = (tanh(xi)/xi)^(1/2)
        """
        mask = xi != 0
        m = np.ones_like(xi)

        m[mask] = np.sqrt(np.tanh(xi[mask]) / xi[mask])

        u_hat_new = np.exp(-1j * self.k * xi * m * self.ou_step) * u_hat

        return u_hat_new
    
    def L_8_fourier_step(self, u_hat, xi, alpha):
        """
        u_t + L u_x = 0, L ~ m(xi) = 1/|xi|^ alpha
        """
        mask = xi != 0
        u_hat_new = u_hat.copy()

        multiplier = np.exp(-1j * self.k * xi[mask] * self.ou_step / np.abs(xi[mask])**alpha)

        u_hat_new[mask] = multiplier * u_hat[mask]

        return u_hat_new

    def L_9_fourier_step(self, u_hat, xi, alpha):
        """
        u_t + L u_x = 0, L ~ m(xi) = (tanh(xi)/xi)^alpha
        """
        mask = xi != 0
        m = np.ones_like(xi)

        m[mask] = (np.tanh(xi[mask])  / xi[mask])**(alpha)

        u_hat_new = np.exp(-1j * self.k * xi * m* self.ou_step) * u_hat

        return u_hat_new


    def L_1_regular(self):
        """
        u_t + L u_x = 0, L = 1
        forward in time, backward in space (unstable)
        """
        h = self.L/self.N
        x = np.arange(self.N)*h

        I = np.eye(self.N)
        S = np.roll(I, 1, axis=0)

        U = np.zeros((self.Nt+1, self.N))
        U[0, :] = self.u_0

        u = self.u_0

        A = (1 + self.k/h)*I - self.k/h*S

        for n in range(self.Nt):
            u = np.linalg.solve(A, u)
            U[n+1,:] = u
        return U
    def L_2_regular(self):
        """
        u_t + L u_x = 0, L = -del_x
        forward in time, central in space
        """
        h = self.L / self.N

        I = np.eye(self.N)

        S_plus = np.roll(I, -1, axis=0)
        S_minus = np.roll(I, 1, axis=0)

        D = S_plus - 2*I + S_minus

        A = I + (self.k / h**2) *D
        U = np.zeros((self.Nt+1,self.N))
        u = self.u_0
        U[0,:] = u

        for n in range(self.Nt):
            u = A @ u
            U[n+1, :] = u

        return U
    
    def L_3_regular(self):
        """
        u_t + u_x + u_xxx = 0
        Central differences in space + RK4 in time.
        """

        h = self.L / self.N

        I = np.eye(self.N)

        S_plus = np.roll(I, -1, axis=0)   # u_j+1
        S_minus = np.roll(I, 1, axis=0)   # u_j-1

        D1 = (S_plus - S_minus) / (2*h)

        S_plus2 = np.roll(I, -2, axis=0) #u_j+2
        S_minus2 = np.roll(I, 2, axis=0) #u_j-2

        D3 = (S_plus2- 2*S_plus + 2*S_minus - S_minus2) / (2*h**3)

        D = D1 + D3


        U = np.zeros((self.Nt + 1, self.N))
        u = self.u_0.copy()

        U[0, :] = u

        
        for n in range(self.Nt): # RK4

            k1 = -D @(u)
            k2 = -D @(u + self.k*k1/2)
            k3 = -D @(u + self.k*k2/2)
            k4 = -D @(u + self.k*k3)

            u = u + self.k/6 * (k1 + 2*k2 + 2*k3 + k4)

            U[n + 1, :] = u

        return U







def exact_L1(u_0, x,  t):
    return u_0(x-t)

def exact_L2(x, t, L):
    return (1 / np.sqrt(1 + 40*t)) * np.exp(-10 * (x - L/2)**2 / (1 + 40*t))

import numpy as np
from scipy import fft

class solver_nonlinear:
    def __init__(self, u_0, k, L, T, N, N_op="1", c = 1.0, mode="regular", dealias=True):
        self.k = k #step length time
        self.L = L #length in space
        self.N = N #number of steps
        self.T = T
        self.Nt = int(T/k) #number of time steps
        self.N_op = N_op #what operator N is
        self.mode = mode #to choose between fourier or regular
        self.u_0 = u_0 #initial condition
        self.h = L/N
        self.dealias = dealias
        self.c = c #strength of the nonlinear term

        # Two-thirds rule for quadratic Fourier products.  fftfreq returns
        # signed mode numbers in FFT storage order, including for even N.
        mode_numbers = fft.fftfreq(N) * N
        self.dealias_mask = np.abs(mode_numbers) <= N / 3 if dealias else np.ones(N, dtype=bool)

    def solve(self):
        if self.mode == "fourier":
            if self.N_op == "1":
                U = self.N_1_fourier()
            else:
                raise ValueError(f"we do not know what {self.N_op} means in connection with fourier")
        elif self.mode == "regular":
            if self.N_op == "1":
                U = self.N_1_regular()
            else:
                raise ValueError(f"this does not exict for {self.N_op} operations regarding regular methods")
            
        return  U
    def rhs_N1_fourier(self, u_hat, xi):
        """
        Fourier RHS for u_t + (u^2/2)_x = 0, with two-thirds dealiasing.
        """
        # Project the state before forming the quadratic product, then
        # project the product derivative to remove aliased high modes.
        u_hat = u_hat * self.dealias_mask
        u = fft.ifft(u_hat).real
        u_hat_2 = fft.fft(u**2)
        u_hat_2 *= self.dealias_mask

        return -0.5j*self.c*xi*u_hat_2

    
    def N_1_fourier_step(self, u_hat, xi):
        # Keep every Runge-Kutta stage in the retained spectral band.
        if self.c == 0 or self.N_op == "0":
            return u_hat                              # purely linear: skip the step
        if self.N_op == "1":
            u_hat = u_hat * self.dealias_mask
    
            k1 = self.rhs_N1_fourier(u_hat,xi)
            k2 = self.rhs_N1_fourier(u_hat+0.5*self.k* k1, xi)
            k3 = self.rhs_N1_fourier(u_hat+0.5*self.k* k2, xi)
            k4 = self.rhs_N1_fourier(u_hat+self.k* k3, xi)
    
            u_hat_new = u_hat + self.k/6 * (k1 + 2*k2 + 2*k3 + k4)
            return u_hat_new * self.dealias_mask
        raise ValueError(f"Unknown nonlinear operator: {self.N_op}")
        
    def N_1_fourier(self):
        
        u_hat = fft.fft(self.u_0) * self.dealias_mask
    

        U = np.zeros((self.Nt + 1, self.N))
        U[0,:] = self.u_0
        xi = 2 * np.pi * fft.fftfreq(self.N, d = self.h)
        for n in range(self.Nt):
            u_hat = self.N_1_fourier_step(u_hat,xi)
            U[n+1, :] = fft.ifft(u_hat).real

        return U

    def lax_friedrichs(self, u):
        u_right = np.roll(u, -1)
        u_left = np.roll(u, 1)

        F_right = 0.5 * u_right**2
        F_left = 0.5 * u_left**2

        return (0.5 * (u_right + u_left) - self.k / (2 * self.h) * (F_right - F_left))

    def lax_w_two_step(self, u):
        """method that solves u(n+1), for the scalar conservation equation with source term:
            du/dt + dF/dx = RHS,
            where F = 0.5u^2 for the burger equation
            with use of the Two-step Lax-Wendroff scheme
            
            Args:
                u(array): an array containg the previous solution of u, u(n).
                t(float): time at t(n+1) 
            Returns:
                u[1:-1](array): the solution of the interior nodes for the next timestep, u(n+1).
        """

        # Values at j-1, j, j+1
        u_left = np.roll(u, 1)
        u_right = np.roll(u, -1)

        F = lambda u: 0.5 * u**2

        u_half_right = (0.5 * (u + u_right) - self.k / (2 * self.h)* (F(u_right) - F(u)))

        u_half_left = (0.5 * (u_left + u) - self.k / (2 * self.h)* (F(u) - F(u_left)))

        u_new = (u - self.k / self.h * (F(u_half_right) - F(u_half_left)))

        return u_new
    
    def N_1_regular(self):

        U = np.zeros((self.Nt + 1, self.N))

        # Initial condition
        U[0, :] = self.u_0

        u = self.u_0.copy()

        # Time stepping
        for n in range(self.Nt):
            u = self.lax_w_two_step(u)

            U[n + 1, :] = u

        return U
