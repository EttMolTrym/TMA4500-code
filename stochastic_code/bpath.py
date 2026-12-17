import numpy as np
class brownian_motion:
    def __init__(self,T=1,sigma = 1,  N = 500, seed= 123):
        self.N = N
        self.T = T
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)


    def create(self, M = 1):

        n = self.N
        dt = self.T/self.N
        delta = self.sigma
        return self.rng.normal(loc=0.0, scale=delta * np.sqrt(dt), size=(n,M))

def ito_strat_integral(W):
    dW = 1
    H_ito = W[:-1]
    ito_integral = np.sum(H_ito *dW)

    H_strat = 0.5 * (W[:-1] + W[1:])
    strat_integral = np.sum(H_strat * dW)