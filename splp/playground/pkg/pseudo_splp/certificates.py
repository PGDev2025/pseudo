"""Certificate Extraction via Support Shrinking (Step 3 & Step 4)."""

from __future__ import annotations

import logging
from fractions import Fraction
from typing import Callable, List, Optional, Sequence, Tuple

from .config import SolverConfig
from .subspaces import (
    AmbientSubspace,
    RationalMatrix,
    RationalVectorList,
    build_ambient_from_dual_restriction,
    build_ambient_from_subspace,
    build_strict_complementarity_subspace,
    build_unbounded_ray_subspace,
    restrict_subspace_zero,
    solve_linear_system,
)
from .types import SPLPError

logger = logging.getLogger(__name__)

DecideSidesFn = Callable[[AmbientSubspace, RationalMatrix, SolverConfig], List[int]]


def SOLVE_LINE_GENERATOR(
    restricted_subspace: RationalMatrix, target_i: int
) -> RationalVectorList:
    """Extract exact generator of a 1D subspace normalized so u[target_i] == 1."""
    if not restricted_subspace:
        raise SPLPError("Empty subspace in SOLVE_LINE_GENERATOR")
    for row in restricted_subspace:
        if row[target_i] != 0:
            scale = row[target_i]
            return [v / scale for v in row]
    raise SPLPError(f"Target coordinate {target_i} is zero in restricted subspace")


def RECOVER_WITNESS(
    subspace_basis: RationalMatrix,
    num_coords: int,
    target_i: int,
    side: int,
    decide_sides_fn: DecideSidesFn,
    config: SolverConfig,
) -> RationalVectorList:
    """RECOVER_WITNESS(Subspace, target_i, side) via support shrinking."""
    restricted = [row[:] for row in subspace_basis]
    for j in range(num_coords):
        if j == target_i:
            continue
        candidate = restrict_subspace_zero(restricted, j)
        if not candidate:
            continue
        if side == 1:
            w_cand = build_ambient_from_subspace(candidate, num_coords)
        else:
            w_cand = build_ambient_from_dual_restriction(candidate, num_coords)
        sides = decide_sides_fn(w_cand, w_cand.b0, config)
        if sides[target_i] == side:
            restricted = candidate

    return SOLVE_LINE_GENERATOR(restricted, target_i)


def recover_primal_feasible(
    a_mat: RationalMatrix,
    b_vec: Sequence[Fraction],
    w_space: AmbientSubspace,
    decide_sides_fn: DecideSidesFn,
    config: SolverConfig,
    num_vars: int | None = None,
) -> RationalVectorList:
    """Recover exact primal feasible point x with Ax <= b."""
    m = len(b_vec)
    target_i = w_space.num_coords - 1
    u = RECOVER_WITNESS(
        w_space.basis_c, w_space.num_coords, target_i, 1, decide_sides_fn, config
    )
    s = u[:m]
    rhs = [b_vec[i] - s[i] for i in range(m)]
    x_feas = solve_linear_system(a_mat, rhs, num_vars=num_vars)
    if x_feas is None:
        raise SPLPError("Recovered slack vector is inconsistent with A x = b - s")
    return x_feas


def recover_farkas_infeasible(
    w_space: AmbientSubspace,
    decide_sides_fn: DecideSidesFn,
    config: SolverConfig,
) -> RationalVectorList:
    """Recover Farkas infeasibility certificate y >= 0, A^T y = 0, b^T y < 0."""
    target_i = w_space.num_coords - 1
    u = RECOVER_WITNESS(
        w_space.basis_c_perp, w_space.num_coords, target_i, -1, decide_sides_fn, config
    )
    return u[:target_i]


def TEST_UNBOUNDED_RAY(
    a_mat: RationalMatrix,
    c_vec: Sequence[Fraction],
    decide_sides_fn: DecideSidesFn,
    config: SolverConfig,
) -> Optional[RationalVectorList]:
    """Test if there exists r with A r <= 0 and c^T r > 0; return r or None."""
    m = len(a_mat)
    w_ray = build_unbounded_ray_subspace(a_mat, c_vec)
    sides = decide_sides_fn(w_ray, w_ray.b0, config)
    target_i = w_ray.num_coords - 1
    if sides[target_i] != 1:
        return None

    u = RECOVER_WITNESS(
        w_ray.basis_c, w_ray.num_coords, target_i, 1, decide_sides_fn, config
    )
    s_ray = u[:m]
    gap = u[m]
    sys_mat = [[-val for val in row] for row in a_mat] + [list(c_vec)]
    rhs = s_ray + [Fraction(1) + gap]
    r_ray = solve_linear_system(sys_mat, rhs)
    if r_ray is None:
        raise SPLPError("Recovered ray slack is inconsistent with (-A r, c^T r)")
    return r_ray


def RECOVER_STRICT_COMPLEMENTARY_PAIR(
    a_mat: RationalMatrix,
    b_vec: Sequence[Fraction],
    c_vec: Sequence[Fraction],
    decide_sides_fn: DecideSidesFn,
    config: SolverConfig,
) -> Tuple[RationalVectorList, RationalVectorList]:
    """Recover exact strictly complementary primal-dual pair (x_opt, y_opt)."""
    m = len(b_vec)
    w_sc = build_strict_complementarity_subspace(a_mat, b_vec, c_vec)
    sides = decide_sides_fn(w_sc, w_sc.b0, config)

    alpha_idx = 2 * m
    if sides[alpha_idx] != 1:
        raise SPLPError("Strict complementarity subspace has no alpha > 0 witness")

    acc = RECOVER_WITNESS(
        w_sc.basis_c, w_sc.num_coords, alpha_idx, 1, decide_sides_fn, config
    )

    for i in range(m):
        if acc[i] + acc[m + i] == 0:
            if sides[i] == 1:
                w_i = RECOVER_WITNESS(
                    w_sc.basis_c, w_sc.num_coords, i, 1, decide_sides_fn, config
                )
                acc = [acc[k] + w_i[k] for k in range(w_sc.num_coords)]
            elif sides[m + i] == 1:
                w_i = RECOVER_WITNESS(
                    w_sc.basis_c, w_sc.num_coords, m + i, 1, decide_sides_fn, config
                )
                acc = [acc[k] + w_i[k] for k in range(w_sc.num_coords)]

    alpha = acc[alpha_idx]
    s_opt = [acc[i] / alpha for i in range(m)]
    y_opt = [acc[m + i] / alpha for i in range(m)]

    rhs = [b_vec[i] - s_opt[i] for i in range(m)]
    x_opt = solve_linear_system(a_mat, rhs, num_vars=len(c_vec))
    if x_opt is None:
        raise SPLPError(
            "Recovered strict complementary slack is inconsistent with Ax = b - s"
        )

    return x_opt, y_opt
