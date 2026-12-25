"""LP Label Testing (Section 3)."""

from __future__ import annotations

from fractions import Fraction
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from .calibration import CalibrationEngine
from .compression import MinorIndex
from .config import SolverConfig
from .subspaces import AmbientSubspace, RationalMatrix


def _max_slot_in_candidate_set(
    b_np: np.ndarray,
    H: float,
    eps: float,
    slot_col: int,
    primal_tol: float,
    dual_tol: float,
    cutoff: float,
) -> float:
    r, num_slots = b_np.shape
    if r == 0:
        return 0.0

    b_t = b_np.T
    a_ub = np.vstack([b_t, -b_t])
    b_ub = np.concatenate([np.full(num_slots, 2.0), np.full(num_slots, eps)])
    bounds = [(-H, H)] * r
    c_obj = -b_np[:, slot_col]

    res = linprog(
        c=c_obj,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
        options={
            "primal_feasibility_tolerance": primal_tol,
            "dual_feasibility_tolerance": dual_tol,
        },
    )
    if not res.success or res.x is None:
        return 0.0

    max_y = float(res.x @ b_np[:, slot_col])
    if max_y < cutoff:
        return max_y

    # Guard against HiGHS feasibility slack masking small negative violations (< 1e-9)
    y_vec = res.x @ b_np
    if float(np.min(y_vec)) >= -eps:
        return max_y

    # Verify whether a witness with y_s >= -eps genuinely exists by maximizing min_s(y_s)
    # Variables: [xi (r), t (1)]
    col_t_ub = np.zeros((num_slots, 1), dtype=np.float64)
    col_t_lb = np.ones((num_slots, 1), dtype=np.float64)
    a_upper = np.hstack([b_t, col_t_ub])
    a_lower = np.hstack([-b_t, col_t_lb])
    a_slot = np.hstack([-b_np[:, slot_col : slot_col + 1].T, np.array([[0.0]])])
    a_ub2 = np.vstack([a_upper, a_lower, a_slot])
    b_ub2 = np.concatenate(
        [np.full(num_slots, 2.0), np.zeros(num_slots), np.array([-cutoff])]
    )
    c_obj2 = np.zeros(r + 1, dtype=np.float64)
    c_obj2[-1] = -1e6  # scale t for numerical sensitivity
    bounds2 = [(-H, H)] * r + [(-1.0, 1.0)]

    res2 = linprog(
        c=c_obj2,
        A_ub=a_ub2,
        b_ub=b_ub2,
        bounds=bounds2,
        method="highs",
        options={
            "primal_feasibility_tolerance": primal_tol,
            "dual_feasibility_tolerance": dual_tol,
        },
    )
    if not res2.success or res2.x is None:
        return 0.0
    xi2 = res2.x[:r]
    min_slack = float(np.min(xi2 @ b_np))
    if min_slack < -eps:
        return 0.0
    return float(xi2 @ b_np[:, slot_col])


def QUERY_LABEL_TEST(
    p: Sequence[Fraction],
    calibration: CalibrationEngine,
    config: SolverConfig | None = None,
) -> Tuple[str, List[int] | MinorIndex]:
    """QUERY_LABEL_TEST(p) over B(B)."""
    cfg = config or SolverConfig()
    status, payload, _ = calibration.calibrate(p)
    if status == "RESTART":
        assert not isinstance(payload, list)
        return "RESTART", payload

    B: RationalMatrix = payload  # type: ignore[assignment]
    r = len(B)
    num_slots = len(B[0]) if r > 0 else 0
    num_coords = num_slots // 2

    b_np = np.array([[float(val) for val in row] for row in B], dtype=np.float64)
    H = float(calibration.H)
    eps = float(calibration.epsilon)
    cutoff = cfg.label_threshold - cfg.label_threshold_tol

    z: List[int] = []
    for i in range(num_coords):
        col_plus = AmbientSubspace.slot_index(i, 1)
        max_y = _max_slot_in_candidate_set(
            b_np, H, eps, col_plus, cfg.lp_primal_tol, cfg.lp_dual_tol, cutoff
        )
        z.append(1 if max_y >= cutoff else -1)

    return "SUCCESS", z


def query_both_sides_visibility(
    p: Sequence[Fraction],
    calibration: CalibrationEngine,
    config: SolverConfig | None = None,
) -> Tuple[str, Tuple[List[int], List[int]] | MinorIndex]:
    """Evaluate visibility in B(B) for both (i, +1) and (i, -1) slots."""
    cfg = config or SolverConfig()
    status, payload, _ = calibration.calibrate(p)
    if status == "RESTART":
        assert not isinstance(payload, list)
        return "RESTART", payload

    B: RationalMatrix = payload  # type: ignore[assignment]
    r = len(B)
    num_slots = len(B[0]) if r > 0 else 0
    num_coords = num_slots // 2

    b_np = np.array([[float(val) for val in row] for row in B], dtype=np.float64)
    H = float(calibration.H)
    eps = float(calibration.epsilon)
    cutoff = cfg.label_threshold - cfg.label_threshold_tol

    vis_plus: List[int] = []
    vis_minus: List[int] = []
    for i in range(num_coords):
        col_plus = AmbientSubspace.slot_index(i, 1)
        col_minus = AmbientSubspace.slot_index(i, -1)
        vp = (
            1
            if _max_slot_in_candidate_set(
                b_np, H, eps, col_plus, cfg.lp_primal_tol, cfg.lp_dual_tol, cutoff
            )
            >= cutoff
            else -1
        )
        vm = (
            1
            if _max_slot_in_candidate_set(
                b_np, H, eps, col_minus, cfg.lp_primal_tol, cfg.lp_dual_tol, cutoff
            )
            >= cutoff
            else -1
        )
        vis_plus.append(vp)
        vis_minus.append(vm)

    return "SUCCESS", (vis_plus, vis_minus)
