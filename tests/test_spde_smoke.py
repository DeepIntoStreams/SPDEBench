import os
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import scipy.io
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_gen.examples.gen_KPZ import simulator as kpz_simulator
from data_gen.examples.gen_KdV import simulator as kdv_simulator
from data_gen.examples.gen_KdV_unit_dispersion import simulator as kdv_unit_dispersion_simulator
from data_gen.examples.gen_navier_stokes import simulator as ns_simulator
from data_gen.examples.gen_phi41 import simulator as phi41_simulator
from data_gen.examples.gen_phi42 import solver as phi42_simulator
from data_gen.examples import gen_phi43
from data_gen.examples.gen_phi43 import simulator as phi43_simulator
from data_gen.examples.gen_wave import simulator as wave_simulator
from data_gen.src.general_solver import general_1d_solver


def test_phi41_smoke():
    np.random.seed(0)
    x, t, w, sol = phi41_simulator(
        a=0.0, b=1.0, Nx=4, s=0.0, t=0.02, Nt=4, truncation=4, sigma=0.1, fix_u0=True, num=2
    )

    assert x.shape == (5,)
    assert t.shape == (5,)
    assert w.shape == (2, 5, 5)
    assert sol.shape == (2, 5, 5)


def test_phi42_smoke():
    np.random.seed(0)
    x, y, t, w, eps, sol_reno, sol_expl = phi42_simulator(
        a=0.0,
        b=1.0,
        Nx=2,
        c=0.0,
        d=1.0,
        Ny=2,
        s=0.0,
        t=0.002,
        Nt=2,
        num=1,
        eps=4,
        sigma=0.1,
        fix_u0=True,
    )

    assert x.shape == (2,)
    assert y.shape == (2,)
    assert t.shape == (3,)
    assert eps == 4
    assert w.shape == (1, 3, 2, 2)
    assert sol_reno.shape == (1, 3, 2, 2)
    assert sol_expl.shape == (1, 3, 2, 2)


def test_phi43_smoke(tmp_path, monkeypatch):
    np.random.seed(0)
    torch.manual_seed(0)

    x, y, z, t, w, sol, spde, pre = phi43_simulator(
        N=1,
        dt=0.01,
        steps=2,
        num=1,
        fix_u0=True,
        num_tau=8,
        tau_max_multiplier=4.0,
        renormalization="invariant_measure",
        seed=0,
    )

    assert x.shape == (3,)
    assert y.shape == (3,)
    assert z.shape == (3,)
    assert t.shape == (3,)
    assert w.shape == (1, 3, 3, 3, 3)
    assert sol.shape == (1, 3, 3, 3, 3)

    arrays = gen_phi43.build_save_dict(x, y, z, t, w, sol, spde, pre, save_single_path_tcxyz=True)
    stem = str(tmp_path / "phi43_smoke")
    data = scipy.io.loadmat(gen_phi43.save_dataset(stem, arrays))
    assert data["W_single_tcxyz"].shape == (3, 1, 3, 3, 3)
    assert data["sol_single_tcxyz"].shape == (3, 1, 3, 3, 3)
    monkeypatch.setattr(gen_phi43, "MAT_V5_LIMIT", w.nbytes)
    with h5py.File(gen_phi43.save_dataset(stem, arrays), "r") as handle:
        for name, value in arrays.items():
            np.testing.assert_array_equal(handle[name][()], value)


def test_kpz_smoke():
    np.random.seed(0)
    x, t, w, sol = kpz_simulator(
        a=0.0,
        b=1.0,
        Nx=4,
        s=0.0,
        t=0.02,
        Nt=4,
        truncation=4,
        sigma=0.1,
        fix_u0=True,
        num=2,
        lam=0.05,
    )

    assert x.shape == (5,)
    assert t.shape == (5,)
    assert w.shape == (2, 5, 5)
    assert sol.shape == (2, 5, 5)


def test_wave_smoke():
    np.random.seed(0)
    x, t, w, sol = wave_simulator(
        a=0.0, b=1.0, Nx=4, s=0.0, t=0.02, Nt=4, truncation=4, fix_u0=True, num=2
    )

    assert x.shape == (5,)
    assert t.shape == (5,)
    assert w.shape == (2, 5, 5)
    assert sol.shape == (2, 5, 5)


def test_dispersive_step_preserves_small_high_modes():
    # At 8000 steps the old update amplified this perturbation by six orders of magnitude.
    x = np.arange(128) / 128
    u0 = np.sin(2 * np.pi * x) + 1e-8 * np.cos(40 * 2 * np.pi * x)
    sol, _, _ = general_1d_solver([0, 0, 0, -0.1, 0], u0, np.zeros((8001, 128)),
                                  mu=lambda u: 0, T=0.5, Burgers=6)
    amplitude = 2 * np.max(np.abs(np.fft.rfft(sol[0, -1])[38:])) / len(x)
    assert 1e-9 < amplitude < 1e-7


def test_multiplicative_noise_uses_left_endpoint():
    w = np.broadcast_to(np.array([0., 1., 3.])[:, None], (3, 8))
    sol, _, _ = general_1d_solver([0] * 5, np.ones(8), w, mu=lambda u: 0, sigma=lambda u: u)
    np.testing.assert_allclose(sol[0, :, 0], [1., 2., 6.])


def test_kdv_q_noise():
    # Two paths on the default grid. The coarse solve can blow up even for smooth noise.
    for simulate in (kdv_simulator, kdv_unit_dispersion_simulator):
        np.random.seed(42)
        _, t, w, sol = simulate(a=0, b=1, Nx=128, s=0, t=0.5, Nt=50, noise_type="Q",
                                sigma=0.1, truncation=256, fix_u0=True, num=2)
        assert len(t) == w.shape[-1] == sol.shape[-1] == 51
        assert w.shape[0] == sol.shape[0] == 2
        assert np.max(np.abs(sol)) < 2


def test_kdv_smoke():
    np.random.seed(0)
    x, t, w, sol = kdv_simulator(
        a=0.0,
        b=1.0,
        Nx=8,
        s=0.0,
        t=0.02,
        Nt=4,
        noise_type="cyl",
        sigma=0.1,
        truncation=4,
        fix_u0=True,
        num=2,
    )

    assert x.shape == (9,)
    assert t.shape == (5,)
    assert w.shape == (2, 9, 5)
    assert sol.shape == (2, 8, 5)


def test_kdv_unit_dispersion_smoke():
    np.random.seed(0)
    x, t, w, sol = kdv_unit_dispersion_simulator(
        a=0.0,
        b=1.0,
        Nx=8,
        s=0.0,
        t=0.02,
        Nt=4,
        noise_type="cyl",
        sigma=0.1,
        truncation=4,
        fix_u0=True,
        num=2,
    )

    assert x.shape == (9,)
    assert t.shape == (5,)
    assert w.shape == (2, 9, 5)
    assert sol.shape == (2, 8, 5)


def test_navier_stokes_smoke(tmp_path):
    np.random.seed(0)
    cfg = SimpleNamespace(
        s=8,
        alpha=2.0,
        tau=3.0,
        alpha_Q=0.5,
        kappa=1,
        sigma=0.05,
        truncation=8,
        T=0.04,
        delta_t=0.01,
        save_dir=f"{tmp_path}/",
        fix_u0=True,
        bsize=1,
        sub_x=1,
        sub_t=1,
        N=1,
        nu=1e-3,
    )

    torch.manual_seed(0)
    folder = ns_simulator(cfg)
    output_path = os.path.join(folder, "NS_small_0.mat")
    data = scipy.io.loadmat(output_path)

    assert os.path.isdir(folder)
    assert os.path.exists(output_path)
    assert data["sol"].shape == (1, 8, 8, 5)
    assert data["forcing"].shape == (1, 8, 8, 4)
    cfg.sub_t = 2
    torch.manual_seed(0)
    ns_simulator(cfg)
    coarse = scipy.io.loadmat(output_path)
    np.testing.assert_array_equal(coarse["t"], data["t"][:, ::2])
    np.testing.assert_array_equal(coarse["sol"], data["sol"][..., ::2])
    np.testing.assert_allclose(coarse["forcing"], data["forcing"][..., ::2] + data["forcing"][..., 1::2])
