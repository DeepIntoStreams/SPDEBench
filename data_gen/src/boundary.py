"""The boundary condition of an equation, named in one way everywhere: by solvers, feature layers and configs."""
from typing import Literal, Sequence, get_args

Boundary = Literal["periodic", "dirichlet", "neumann"]
BOUNDARIES = get_args(Boundary)


def check_boundary(boundary: str, supported: Sequence[str] = BOUNDARIES) -> Boundary:
    """``boundary`` if it is one of ``supported``; otherwise an error that names the choices.

    Code that implements a single boundary condition passes ``supported=("periodic",)``, so that asking it for
    another one fails instead of being ignored."""
    if boundary not in BOUNDARIES:
        raise ValueError(f"Unknown boundary condition {boundary!r}: use one of {', '.join(map(repr, BOUNDARIES))}.")
    if boundary not in supported:
        raise NotImplementedError(f"Only {' and '.join(map(repr, supported))} boundary conditions are implemented "
                                  f"here, not {boundary!r}.")
    return boundary  # type: ignore[return-value]
