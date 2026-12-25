"""Centralized configuration for pseudo-splp solver."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Optional


@dataclass(frozen=True)
class SolverConfig:
    """Configuration parameters, tolerances, and budgets for SPLP.

    All defaults match the verified prototype baseline.
    """

    # Logarithmic compression parameters
    proxy_bits: int = 16
    base_scale_tol: float = 4.0
    rep_tol: float = 0.5
    max_dissociated_size: Optional[int] = None

    # Geometric calibration parameters
    E: int = 48
    H: Fraction = Fraction(2)
    epsilon: Optional[Fraction] = None

    # Label LP / HiGHS parameters
    label_threshold: float = 0.25
    label_threshold_tol: float = 1e-7
    lp_primal_tol: float = 1e-9
    lp_dual_tol: float = 1e-9

    # Price search & market learning parameters
    max_depth: int = 2
    r_probes: int = 3
    c_split: float = 0.5
    eta: float = 0.25
    max_step_scale: float = 24.0
    scale_sweep_max: int = 52
    scale_sweep_step: int = 4

    # Safety budgets
    max_restarts: int = 128
    max_probes: int = 100_000

    def __post_init__(self) -> None:
        if self.proxy_bits < 1:
            raise ValueError(f"proxy_bits must be >= 1, got {self.proxy_bits}")
        if self.base_scale_tol <= 0:
            raise ValueError(f"base_scale_tol must be > 0, got {self.base_scale_tol}")
        if self.rep_tol <= 0:
            raise ValueError(f"rep_tol must be > 0, got {self.rep_tol}")
        if self.max_dissociated_size is not None and self.max_dissociated_size < 1:
            raise ValueError(
                f"max_dissociated_size must be >= 1, got {self.max_dissociated_size}"
            )
        if self.E < 4:
            raise ValueError(f"E must be >= 4, got {self.E}")
        if self.H <= 0:
            raise ValueError(f"H must be > 0, got {self.H}")
        if self.epsilon is not None and self.epsilon <= 0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        if not (0.0 < self.label_threshold < 1.0):
            raise ValueError(
                f"label_threshold must be in (0, 1), got {self.label_threshold}"
            )
        if self.label_threshold_tol < 0:
            raise ValueError(
                f"label_threshold_tol must be >= 0, got {self.label_threshold_tol}"
            )
        if self.lp_primal_tol <= 0 or self.lp_dual_tol <= 0:
            raise ValueError("LP tolerances must be > 0")
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if self.r_probes < 1:
            raise ValueError(f"r_probes must be >= 1, got {self.r_probes}")
        if not (0.0 < self.c_split < 1.0):
            raise ValueError(f"c_split must be in (0, 1), got {self.c_split}")
        if not (0.0 < self.eta <= 1.0):
            raise ValueError(f"eta must be in (0, 1], got {self.eta}")
        if self.max_step_scale <= 0:
            raise ValueError(f"max_step_scale must be > 0, got {self.max_step_scale}")
        if self.scale_sweep_max < 0 or self.scale_sweep_step < 1:
            raise ValueError("Invalid scale_sweep_max or scale_sweep_step")
        if self.max_restarts < 1:
            raise ValueError(f"max_restarts must be >= 1, got {self.max_restarts}")
        if self.max_probes < 1:
            raise ValueError(f"max_probes must be >= 1, got {self.max_probes}")

    @property
    def e(self) -> Fraction:
        """Row entrywise approximation bound e = 2^{-E}."""
        return Fraction(1, 1 << self.E)

    def resolved_epsilon(self, num_coords: int) -> Fraction:
        """Return configured epsilon or default 2^{-46} (capped for Lemma 3.1)."""
        if self.epsilon is not None:
            return self.epsilon
        return Fraction(1, max(1 << 46, 64 * max(1, num_coords)))
