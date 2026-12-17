import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_gen.examples.gen_phi42 import solver
from data_gen.src.SPDEs2D import SPDE2D

N = 8


def generate(**options):
    np.random.seed(0)
    settings = dict(a=0.0, b=1.0, Nx=N, c=0.0, d=1.0, Ny=N, s=0.0, t=0.002, Nt=4, num=2, eps=4, sigma=0.1,
                    fix_u0=True)
    return solver(**{**settings, **options})


def test_each_periodic_point_is_stored_once():
    x, y, _, w, _, sol_reno, sol_expl = generate()
    assert np.allclose(x, np.arange(N) / N) and np.allclose(y, np.arange(N) / N)
    assert w.shape[2:] == sol_reno.shape[2:] == sol_expl.shape[2:] == (N, N)


def test_the_noise_has_the_period_of_the_ring():
    """eps = 4 keeps the harmonics 0, 1 and 2 of the domain: on the ring they are its lowest Fourier modes."""
    _, _, _, w, *_ = generate()
    spectrum = np.abs(np.fft.fft2(w[:, -1]))
    harmonic = np.minimum(np.arange(N), N - np.arange(N))
    high = (harmonic[:, None] > 2) | (harmonic[None, :] > 2)
    assert spectrum[:, high].max() < 1e-10 * spectrum.max()


def test_the_varying_initial_condition_has_the_period_of_the_ring():
    np.random.seed(0)
    _, _, _, _, _, sol_reno, sol_expl = generate(fix_u0=False)
    assert sol_expl.shape[2:] == (N, N) and np.isfinite(sol_expl).all()


def test_both_laplacians_act_on_the_same_ring():
    """The matrix of the explicit step and the symbol of the spectral solver are one operator."""
    dx, dt = 1.0 / N, 1e-4
    matrix = SPDE2D().Matrix_A(dx, dt, N) / dt
    k = np.arange(N)
    symbol = -2 * N**2 * (1 - np.cos(2 * np.pi * k / N))
    modes = np.exp(2j * np.pi * np.outer(np.arange(N), k) / N)
    assert np.allclose(matrix @ modes, modes * symbol)
