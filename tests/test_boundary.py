import os
import sys
from collections import OrderedDict

import numpy as np
import pytest
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data_gen.src.boundary import BOUNDARIES, check_boundary
from data_gen.src.SPDEs import SPDE
from data_gen.src.SPDEs2D import SPDE2D
from model.DLR.RSlayer import ParabolicIntegrate
from model.DLR.RSlayer_2d import ParabolicIntegrate_2d
from model.NORS.layers import ParabolicIntegrate1D, ParabolicIntegrate2D, parabolic_matrix_1d

T = np.linspace(0.0, 0.05, 6)
X = np.linspace(0.0, 1.0, 17)
GRAPH = OrderedDict({"xi": {}, "u_0": {}})


def heat_flow(u0, boundary):
    """The implicit Euler heat flow of the solver, with its boundary condition."""
    step = SPDE(BC=boundary, T=T, X=X).Parabolic_Matrix(len(X) - 1, T[1] - T[0], X[1] - X[0])
    out = [u0]
    for _ in T[1:]:
        out.append(out[-1] @ step.T)
    return np.stack(out, axis=1)


@pytest.mark.parametrize("boundary", ["P", "D", "Periodic", "PERIODIC", "", None])
def test_unknown_boundary_raises(boundary):
    with pytest.raises(ValueError):
        check_boundary(boundary)
    with pytest.raises(ValueError):
        SPDE(BC=boundary, T=T, X=X)
    with pytest.raises(ValueError):
        parabolic_matrix_1d(len(X), 0.01, 0.1, 1.0, boundary)


def test_the_solver_matrix_depends_on_the_boundary():
    steps = [SPDE(BC=b, T=T, X=X).Parabolic_Matrix(len(X) - 1, T[1] - T[0], X[1] - X[0]) for b in BOUNDARIES]
    for i in range(len(steps)):
        for j in range(i):
            assert not np.allclose(steps[i], steps[j])


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_initial_condition_feature_uses_the_boundary_of_the_equation(boundary):
    u0 = np.random.default_rng(0).normal(size=(3, len(X)))
    expected = heat_flow(u0, boundary)

    nors = ParabolicIntegrate1D(GRAPH, T, X, bc=boundary).double()
    np.testing.assert_allclose(nors.I_c(torch.as_tensor(u0)).numpy(), expected, rtol=1e-4, atol=1e-5)

    dlr = ParabolicIntegrate(GRAPH, BC=boundary, T=torch.as_tensor(T), X=torch.as_tensor(X), dtype=torch.float64)
    np.testing.assert_allclose(dlr.I_c(torch.as_tensor(u0)).numpy(), expected, rtol=1e-8, atol=1e-10)


def test_periodic_initial_condition_feature_conserves_mass():
    u0 = torch.ones(1, len(X), dtype=torch.float64)
    flow = ParabolicIntegrate1D(GRAPH, T, X, bc="periodic").double().I_c(u0)
    torch.testing.assert_close(flow, torch.ones_like(flow), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("boundary", ["dirichlet", "neumann"])
def test_2d_supports_only_periodic(boundary):
    Y = X
    with pytest.raises(NotImplementedError):
        SPDE2D(BC=boundary, T=T, X=X, Y=Y)
    with pytest.raises(NotImplementedError):
        ParabolicIntegrate2D(GRAPH, T, X, Y, bc=boundary)
    with pytest.raises(NotImplementedError):
        ParabolicIntegrate_2d(GRAPH, torch.as_tensor(T), torch.as_tensor(X), torch.as_tensor(Y), BC=boundary)
    SPDE2D(BC="periodic", T=T, X=X, Y=Y)
    ParabolicIntegrate2D(GRAPH, T, X, Y, bc="periodic")


def test_periodic_derivative_does_not_count_the_repeated_endpoint():
    x = np.linspace(0.0, 1.0, 33)                        # both endpoints: x[-1] is x[0] again
    u = np.sin(2 * np.pi * x)[None]
    dx = x[1] - x[0]
    derivative = SPDE(BC="periodic", T=T, X=x).spatial_derivative(u, dx)
    expected = 2 * np.pi * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * dx) / (2 * np.pi * dx)
    np.testing.assert_allclose(derivative[0], expected, atol=1e-12)
