# Adapted from https://github.com/crispitagorico/torchspde
# Modified for current implementation by the authors of SPDEBench

import numpy as np
from tqdm import tqdm


def general_1d_solver(L, u0, W, mu, sigma=lambda x: 1, T=1, X=1, Burgers=0, KPZ=0, compl=False, D=None):
    # L = [c_0, ... c_3, c_4] corresponds to a differential operator L = \sum c_i \partial^i_x
    # in the parabolic operator (\partial_t - L)

    # NB: including c_0 != 0 allows to ignore it in the non-linearity: taking mu(u) = -u^3 + 3u and c_0 = 0
    # is equivalent to taking mu(u) = -u^3 and c_0 = 3

    # u0 - initial condition
    # xi - space time noise
    # mu - drift term of the equation
    # sigma - diffusion term of the equation
    # T - time horizon
    # X - space domain is [0,X]
    # Burgers - coefficient in front of the Burger's term u*\partial_x u in the equation
    # KPZ - coefficient in front of the KPZ term (\partial_x u)**2 in the equation
    # D - Derivative operator applied to the drift on the RHS

    # E.g. in Cahn-Hilliard L = [0,0,0,0,-1], D = [0,0,1,0,0] since the equation is

    # (\partial_t + \Delta^2) u = \Delta (- u^3) + \xi

    # Check operator conditoins. Must have c_4 < 0 or c_2 > 0 if c_4 = 0
    if (type(L[-1]) != complex) and (L[-1] > 0) or (L[-1] == 0 and type(L[2]) != complex and L[2] < 0):
        print("Differential Operator is not Elliptic.")
        return

    # space time grid
    M, N = W.shape[-1], W.shape[-2] - 1,
    dt = T / N

    if W.ndim == 2:
        W = W[None, ...]

    K = np.fft.fftfreq(M, d=1 / M)
    # Space derivatives in Fourier space. These are analogues of central finite difference in Fourier Space
    # All these give an error of O(N^{-2}) if n-th derivative is approximated by (2*np.pi*K)^n

    dx = M / X * 1j * np.sin(2 * np.pi * K / M)
    d2x = 2 * (M / X) ** 2 * (np.cos(2 * np.pi * K / M) - 1)
    d3x = dx * d2x
    d4x = 2 * (M / X) ** 4 * (np.cos(4 * np.pi * K / M) - 4 * np.cos(2 * np.pi * K / M) + 3)

    Lk = L[0] + L[1] * dx + L[2] * d2x + L[3] * d3x + L[4] * d4x  # Full differential operator in the Fourier space
    if D is not None:
        Dk = D[0] + D[1] * dx + D[2] * d2x + D[3] * d3x + D[4] * d4x
    else:
        Dk = 1

    # Strang splitting on the retained Fourier modes (two-thirds rule).
    keep = 3 * np.abs(K) < M
    half = np.exp(0.5 * dt * Lk)
    mu, sigma = np.vectorize(mu), np.vectorize(sigma)

    def physical(w):
        u = np.fft.ifft(w)
        return u if compl else u.real

    def drift(w):
        u = physical(w)
        rhs = Dk * np.fft.fft(mu(u))
        if Burgers != 0:
            rhs += 0.5 * Burgers * dx * np.fft.fft(u**2)
        if KPZ != 0:
            diff = (u - np.roll(u, 1, axis=-1)) * M / X
            rhs += KPZ * np.fft.fft(diff**2)
        return dt * keep * rhs

    soln = np.empty(W.shape, dtype=complex if compl else float)
    soln[:, 0] = u0
    w = np.fft.fft(u0) * keep
    for i in tqdm(range(1, N + 1)):
        # Freeze the Itô coefficient at the left endpoint. Use each increment once.
        dW = W[:, i] - W[:, i - 1]
        kick = 0.5 * keep * np.fft.fft(sigma(soln[:, i - 1]) * dW)

        # Exact linear half steps surround RK4 for the nonlinear drift.
        v = half * w + kick
        k1 = drift(v)
        k2 = drift(v + 0.5 * k1)
        k3 = drift(v + 0.5 * k2)
        k4 = drift(v + k3)
        w = half * (v + (k1 + 2 * k2 + 2 * k3 + k4) / 6 + kick)
        soln[:, i] = physical(w)

    return soln, np.linspace(0, T, N + 1), np.linspace(0, X, M + 1)[:-1]
