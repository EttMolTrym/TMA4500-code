import numpy as np
from scipy import fft

class solver_linear:
    def __init__(self, u_0, k, L, T, N,L_op = "1", mode = "regular"):
        self.k = k #step length time
        self.L = L #length in space
        self.N = N #number of steps
        self.Nt = int(T/k) #number of time steps
        self.L_op = L_op #what operator L is
        self.mode = mode #to choose between fourier or regular
        self.u_0 = u_0 #initial condition
    
    def solve(self):
        if self.mode == "regular":
            if self.L_op == "1":
                U = self.L_1_regular()
            elif self.L_op == "2":
                U = self.L_2_regular()
            elif self.L_op == "3":
                U = self.L_3_regular()
            else:
                raise ValueError(f"unkown call for {self.L_op}, this is regular")
            
        elif self.mode == "fourier":
            if self.L_op in ("1", "2", "3", "5", "6", "7"):
                U = self.fourier()
            else:
                raise ValueError(f"unkown call for {self.L_op}, this is fourier")
        else:
            raise ValueError(f"what are you doing trying to use {self.mode}")

        return U
    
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
    def fourier_step(self, u, xi, alpha = 0.5, a = 1, b = 0):
        """
        Perform one Fourier step using the selected L operator.
        """

        u_hat = u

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
        multiplier = np.exp(-1j * xi * self.k)

        return multiplier * u_hat

    def L_2_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L = -del_x
        """
        multiplier = np.exp(-xi**2 * self.k)

        return multiplier * u_hat

    def L_3_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L = 1+del_xx
        """
        multiplier = np.exp(1j * xi * (xi**2 - 1) * self.k)

        return multiplier * u_hat
    def L_4_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L = del_xx
        """
        multiplier = np.exp(1j *(xi**3 ) * self.k)

        return multiplier * u_hat
    
    def L_4_5_fourier_step(self,u_hat,xi, a, b):
        """
        u_t + L u_x = 0, L = b + a*del_xx
        """
        multiplier = np.exp(1j * xi * (a * xi**2 - b) * self.k)

        return multiplier * u_hat

    def L_5_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L ~ m(xi) = 1/xi^2

        Restricted to zero-mean functions, so u_hat(xi=0) = 0.
        """
        mask = xi != 0
        u_hat_new = np.zeros_like(u_hat)

        u_hat_new[mask] = (np.exp(-1j * self.k / xi[mask]) * u_hat[mask])

        u_hat_new[0] = 0

        return u_hat_new
    
    def L_6_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L ~ m(xi) = 1/|xi|^1/2
        """

        mask = xi != 0
        u_hat_new = np.zeros_like(u_hat)

        multiplier = np.exp(-1j * self.k * xi[mask] / np.abs(xi[mask])**0.5)

        u_hat_new[mask] = multiplier * u_hat[mask]

        return u_hat_new
    
    def L_7_fourier_step(self, u_hat, xi):
        """
        u_t + L u_x = 0, L ~ m(xi) = (tanh(xi)/xi)^(1/2)
        """
        mask = xi != 0
        m = np.ones_like(xi)

        m[mask] = np.sqrt(np.tanh(xi[mask]) / xi[mask])

        u_hat_new = np.exp(-1j * self.k * xi * m) * u_hat

        return u_hat_new
    
    def L_8_fourier_step(self, u_hat, xi, alpha):
        """
        u_t + L u_x = 0, L ~ m(xi) = 1/|xi|^ alpha
        """
        mask = xi != 0
        u_hat_new = u_hat.copy()

        multiplier = np.exp(-1j * self.k * xi[mask] / np.abs(xi[mask])**alpha)

        u_hat_new[mask] = multiplier * u_hat[mask]

        return u_hat_new

    def L_9_fourier_step(self, u_hat, xi, alpha):
        """
        u_t + L u_x = 0, L ~ m(xi) = (tanh(xi)/xi)^(1/2)
        """
        mask = xi != 0
        m = np.ones_like(xi)

        m[mask] = (np.tanh(xi[mask]) / xi[mask])**(alpha)

        u_hat_new = np.exp(-1j * self.k * xi * m) * u_hat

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