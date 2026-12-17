import numpy as np
from scipy import fft

class solver_nonlinear:
    def __init__(self, u_0, k, L, T, N, N_op="1", mode="regular", dealias=True):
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

        return -0.5j*xi*u_hat_2

    
    def N_1_fourier_step(self, u_hat, xi):
        # Keep every Runge-Kutta stage in the retained spectral band.
        u_hat = u_hat * self.dealias_mask

        k1 = self.rhs_N1_fourier(u_hat,xi)
        k2 = self.rhs_N1_fourier(u_hat+0.5*self.k* k1, xi)
        k3 = self.rhs_N1_fourier(u_hat+0.5*self.k* k2, xi)
        k4 = self.rhs_N1_fourier(u_hat+self.k* k3, xi)

        u_hat_new = u_hat + self.k/6 * (k1 + 2*k2 + 2*k3 + k4)
        return u_hat_new * self.dealias_mask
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
