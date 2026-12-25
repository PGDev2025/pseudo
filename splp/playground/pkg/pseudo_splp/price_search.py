"""Extremal Price Search & Market Learning (Section 6)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from .calibration import CALIBRATION_ENGINE, CalibrationEngine
from .compression import COMPRESSION_ENGINE, CompressionEngine, MinorIndex
from .config import SolverConfig
from .label_lp import QUERY_LABEL_TEST, query_both_sides_visibility
from .subspaces import AmbientSubspace, RationalMatrix
from .types import ProbeBudgetExceededError, RestartBudgetExceededError

logger = logging.getLogger(__name__)


def _median_prices(history: Sequence[List[Fraction]]) -> List[Fraction]:
    if not history:
        return []
    n = len(history[0])
    out: List[Fraction] = []
    for i in range(n):
        col = sorted(p[i] for p in history)
        mid = len(col) // 2
        if len(col) % 2 == 1:
            out.append(col[mid])
        else:
            out.append((col[mid - 1] + col[mid]) / 2)
    return out


def _sgn(val: Fraction | float | int) -> int:
    if val > 0:
        return 1
    if val < 0:
        return -1
    return 1


def MINIMIZE_PHI(
    local_wealths: np.ndarray,
    resolved: Dict[int, int],
    step_scale: float,
) -> List[Fraction]:
    """Propose price vector y in Q^N via bit-polynomial LP minimizing market potential."""
    n = local_wealths.shape[0]
    if n == 0:
        return []

    c_obj = np.zeros(n, dtype=np.float64)
    bounds: List[Tuple[float, float]] = []
    for i in range(n):
        if i in resolved:
            val = float(resolved[i])
            bounds.append((val, val))
            c_obj[i] = 0.0
        else:
            diff = float(local_wealths[i, 0] - local_wealths[i, 1])
            c_obj[i] = diff if abs(diff) > 1e-12 else 1.0
            bounds.append((-step_scale, step_scale))

    res = linprog(c=c_obj, bounds=bounds, method="highs")
    if res.success and res.x is not None:
        return [Fraction(int(round(v * 4)), 4) for v in res.x]
    return [Fraction(0)] * n


@dataclass
class _SearchContext:
    num_coords: int
    calibration: CalibrationEngine
    config: SolverConfig
    max_depth: int
    r_probes: int
    resolved: Dict[int, int] = field(default_factory=dict)
    probe_count: int = 0


def RUN_PRICE_SEARCH_PROBE(
    depth: int,
    price_history: List[List[Fraction]],
    expert_wealths: np.ndarray,
    ctx: _SearchContext,
) -> Tuple[str, List[Fraction] | MinorIndex, np.ndarray]:
    """Recursive market probe RUN_PRICE_SEARCH_PROBE(node, price_history, expert_wealths)."""
    if depth >= ctx.max_depth:
        return "OK", _median_prices(price_history), expert_wealths

    cfg = ctx.config
    w = expert_wealths.copy()
    children_prices: List[List[Fraction]] = []
    n = ctx.num_coords

    for step in range(ctx.r_probes):
        ctx.probe_count += 1
        if ctx.probe_count > cfg.max_probes:
            raise ProbeBudgetExceededError(
                f"Price search exceeded max_probes={cfg.max_probes}"
            )

        step_scale = min(cfg.max_step_scale, float(4 * (step + 1)))
        w_local = (1.0 - cfg.c_split) * w
        y = MINIMIZE_PHI(w_local, ctx.resolved, step_scale)

        status, x_or_u, w_child = RUN_PRICE_SEARCH_PROBE(
            depth + 1,
            price_history + [y],
            cfg.c_split * w,
            ctx,
        )
        if status == "RESTART_REQUIRED":
            return "RESTART_REQUIRED", x_or_u, w

        x: List[Fraction] = x_or_u  # type: ignore[assignment]
        children_prices.append(x)

        l_status, z_or_restart = QUERY_LABEL_TEST(x, ctx.calibration, cfg)
        if l_status == "RESTART":
            return "RESTART_REQUIRED", z_or_restart, w  # type: ignore[return-value]
        z_labels: List[int] = z_or_restart  # type: ignore[assignment]

        b_status, both_or_restart = query_both_sides_visibility(
            x, ctx.calibration, cfg
        )
        if b_status == "RESTART":
            return "RESTART_REQUIRED", both_or_restart, w  # type: ignore[return-value]
        vis_plus, vis_minus = both_or_restart  # type: ignore[misc]

        g = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            if vis_plus[i] == 1 and vis_minus[i] == -1:
                g[i, 0] = 1.0
                g[i, 1] = -1.0
            elif vis_minus[i] == 1 and vis_plus[i] == -1:
                g[i, 0] = -1.0
                g[i, 1] = 1.0
            else:
                v_i = _sgn(x[i] - y[i]) if x[i] != y[i] else z_labels[i]
                g[i, 0] = float(v_i)
                g[i, 1] = float(-v_i)

        w_new = (1.0 - cfg.c_split) * w * (1.0 + cfg.eta * g) + w_child
        w = np.maximum(w_new, 1e-12)

    return "OK", _median_prices(children_prices), w


def _resolve_remaining_coordinates(
    ctx: _SearchContext,
) -> Tuple[str, Optional[MinorIndex]]:
    n = ctx.num_coords
    cfg = ctx.config
    for exp in range(0, cfg.scale_sweep_max + 1, cfg.scale_sweep_step):
        if len(ctx.resolved) == n:
            break
        scale = Fraction(exp)
        for sign in (-1, 1):
            if len(ctx.resolved) == n:
                break
            p = [
                Fraction(0) if i in ctx.resolved else sign * scale
                for i in range(n)
            ]
            status, both_or_u = query_both_sides_visibility(p, ctx.calibration, cfg)
            if status == "RESTART":
                return "RESTART_REQUIRED", both_or_u  # type: ignore[return-value]
            vis_plus, vis_minus = both_or_u  # type: ignore[misc]
            for i in range(n):
                if i in ctx.resolved:
                    continue
                if vis_plus[i] == 1 and vis_minus[i] == -1:
                    ctx.resolved[i] = 1
                elif vis_minus[i] == 1 and vis_plus[i] == -1:
                    ctx.resolved[i] = -1

        if exp > 0 and len(ctx.resolved) < n:
            for target_i in range(n):
                if target_i in ctx.resolved:
                    continue
                for sign in (-1, 1):
                    p = [Fraction(0)] * n
                    p[target_i] = sign * scale
                    status, both_or_u = query_both_sides_visibility(
                        p, ctx.calibration, cfg
                    )
                    if status == "RESTART":
                        return "RESTART_REQUIRED", both_or_u  # type: ignore[return-value]
                    vis_plus, vis_minus = both_or_u  # type: ignore[misc]
                    if vis_plus[target_i] == 1 and vis_minus[target_i] == -1:
                        ctx.resolved[target_i] = 1
                        break
                    if vis_minus[target_i] == 1 and vis_plus[target_i] == -1:
                        ctx.resolved[target_i] = -1
                        break
    return "OK", None


def DECIDE_SIDES(
    W: AmbientSubspace,
    B_0: RationalMatrix | None = None,
    config: SolverConfig | None = None,
) -> List[int]:
    """DECIDE_SIDES(W, B_0) returning z in {-1, +1}^N."""
    cfg = config or SolverConfig()
    if B_0 is None:
        B_0 = W.b0
    n = W.num_coords
    J: set[MinorIndex] = set()
    max_depth = 1 if n <= 1 else cfg.max_depth
    r_probes = cfg.r_probes

    for restart_idx in range(cfg.max_restarts):
        comp_engine: CompressionEngine = COMPRESSION_ENGINE(J, B_0, cfg)
        cal_engine: CalibrationEngine = CALIBRATION_ENGINE(B_0, comp_engine, cfg)
        ctx = _SearchContext(
            num_coords=n,
            calibration=cal_engine,
            config=cfg,
            max_depth=max_depth,
            r_probes=r_probes,
        )
        init_wealths = np.ones((n, 2), dtype=np.float64)
        init_history = [[Fraction(0)] * n]

        status, result, _ = RUN_PRICE_SEARCH_PROBE(0, init_history, init_wealths, ctx)
        if status == "RESTART_REQUIRED":
            assert not isinstance(result, list)
            logger.debug("Restart #%d adding minor %s", restart_idx + 1, result)
            J.add(result)
            continue

        if len(ctx.resolved) < n:
            r_status, restart_u = _resolve_remaining_coordinates(ctx)
            if r_status == "RESTART_REQUIRED" and restart_u is not None:
                logger.debug(
                    "Sweep restart #%d adding minor %s", restart_idx + 1, restart_u
                )
                J.add(restart_u)
                continue

        base_prices: List[Fraction] = result  # type: ignore[assignment]
        final_prices = [
            Fraction(ctx.resolved[i]) if i in ctx.resolved else Fraction(_sgn(base_prices[i]))
            for i in range(n)
        ]
        return [_sgn(x_i) for x_i in final_prices]

    raise RestartBudgetExceededError(
        f"DECIDE_SIDES exceeded max_restarts={cfg.max_restarts}"
    )
