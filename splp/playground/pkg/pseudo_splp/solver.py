"""Top-level solve_lp / STRONGLY_POLYNOMIAL_LP entrypoints."""

from __future__ import annotations

import logging
from fractions import Fraction
from typing import Sequence

from .certificates import (
    RECOVER_STRICT_COMPLEMENTARY_PAIR,
    TEST_UNBOUNDED_RAY,
    recover_farkas_infeasible,
    recover_primal_feasible,
)
from .config import SolverConfig
from .price_search import DECIDE_SIDES
from .subspaces import (
    build_homogenized_subspaces,
    dot,
    matvec,
    to_fraction_matrix,
    to_fraction_vector,
)
from .types import (
    InfeasibleCertificate,
    LPCertificate,
    OptimalCertificate,
    UnboundedCertificate,
)
from .verify import verify_certificate

logger = logging.getLogger(__name__)


def solve_lp(
    A: Sequence[Sequence[int | float | Fraction | str]],
    b: Sequence[int | float | Fraction | str],
    c: Sequence[int | float | Fraction | str],
    config: SolverConfig | None = None,
) -> LPCertificate:
    """Solve max c^T x s.t. A x <= b returning an exact rational certificate."""
    cfg = config or SolverConfig()
    a_mat = to_fraction_matrix(A)
    b_vec = to_fraction_vector(b)
    c_vec = to_fraction_vector(c)

    m = len(b_vec)
    if len(a_mat) != m:
        raise ValueError(f"Row count mismatch: len(A)={len(a_mat)} != len(b)={m}")
    if m > 0 and len(a_mat[0]) != len(c_vec):
        raise ValueError(
            f"Column count mismatch: cols(A)={len(a_mat[0])} != len(c)={len(c_vec)}"
        )

    w_space = build_homogenized_subspaces(a_mat, b_vec)
    sides = DECIDE_SIDES(w_space, w_space.b0, cfg)

    last_coord = w_space.num_coords - 1
    if sides[last_coord] == 1:
        x_feas = recover_primal_feasible(
            a_mat, b_vec, w_space, DECIDE_SIDES, cfg, num_vars=len(c_vec)
        )
        ax_feas = matvec(a_mat, x_feas)
        if all(b_vec[i] - ax_feas[i] >= 0 for i in range(m)):
            r_ray = TEST_UNBOUNDED_RAY(a_mat, c_vec, DECIDE_SIDES, cfg)
            if r_ray is not None:
                logger.info("LP is UNBOUNDED")
                cert: LPCertificate = UnboundedCertificate(
                    x=tuple(x_feas), r=tuple(r_ray)
                )
                verify_certificate(A, b, c, cert)
                return cert

            x_opt, y_opt = RECOVER_STRICT_COMPLEMENTARY_PAIR(
                a_mat, b_vec, c_vec, DECIDE_SIDES, cfg
            )
            obj = dot(c_vec, x_opt)
            logger.info("LP is OPTIMAL (obj=%s)", obj)
            cert = OptimalCertificate(x=tuple(x_opt), y=tuple(y_opt), objective=obj)
            verify_certificate(A, b, c, cert)
            return cert
        logger.warning("Recovered x_feas violated exact Ax <= b; falling back to Farkas")

    y_inf = recover_farkas_infeasible(w_space, DECIDE_SIDES, cfg)
    logger.info("LP is INFEASIBLE")
    cert = InfeasibleCertificate(y=tuple(y_inf))
    verify_certificate(A, b, c, cert)
    return cert


STRONGLY_POLYNOMIAL_LP = solve_lp
