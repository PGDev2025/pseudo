"""Geometric Calibration Engine (Section 4)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .compression import CompressionEngine, MinorIndex
from .config import SolverConfig
from .subspaces import AmbientSubspace, RationalMatrix, RationalVectorList


def _permutation_parity(seq: Sequence[int]) -> int:
    inversions = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                inversions += 1
    return -1 if (inversions % 2) else 1


@dataclass
class CalibrationEngine:
    """CALIBRATION_ENGINE(B_0, E, e, H, epsilon)."""

    b0: RationalMatrix
    E: int = 48
    e: Fraction | None = None
    H: Fraction = Fraction(2)
    epsilon: Fraction | None = None
    compression: CompressionEngine | None = None

    def __post_init__(self) -> None:
        if self.e is None:
            self.e = Fraction(1, 1 << self.E)
        num_coords = (len(self.b0[0]) // 2) if self.b0 else 1
        if self.epsilon is None:
            self.epsilon = Fraction(1, max(1 << 28, 64 * num_coords))
        if self.compression is None:
            self.compression = CompressionEngine(b0=self.b0)

    def calibrate(
        self, prices: Sequence[Fraction]
    ) -> Tuple[str, RationalMatrix | MinorIndex, Optional[List[int]]]:
        assert self.compression is not None
        r = len(self.b0)
        num_slots = len(self.b0[0]) if r > 0 else 0
        T: List[int] = []
        B: RationalMatrix = []

        for j in range(r):
            supported: Dict[int, Tuple[Fraction, int, float]] = {}
            t_set = set(T)

            for s in range(num_slots):
                if s in t_set:
                    continue
                cols_ordered = T + [s]
                cols_sorted = tuple(sorted(cols_ordered))
                u: MinorIndex = (j + 1, cols_sorted)

                status, proxy_or_u = self.compression.get_minor_proxy(u)
                if status == "ZERO":
                    continue
                if status == "RESTART":
                    return "RESTART", u, None

                f_u = proxy_or_u
                assert isinstance(f_u, Fraction)
                det_sorted = self.compression.get_minor_det(u)
                sign_s = (1 if det_sorted > 0 else -1) * _permutation_parity(cols_ordered)

                coord_i, side_h = AmbientSubspace.slot_from_col(s)
                surplus = float(f_u) - side_h * float(prices[coord_i])
                supported[s] = (f_u, sign_s, surplus)

            if not supported:
                raise RuntimeError(
                    f"No supported pivot found at row {j}; B_0 may be rank-deficient."
                )

            t = max(supported.keys(), key=lambda s: (supported[s][2], -s))
            T.append(t)
            B.append(self.approximate_row(supported, t, num_slots))

        return "OK", B, T

    def approximate_row(
        self,
        supported: Dict[int, Tuple[Fraction, int, float]],
        pivot_t: int,
        num_slots: int,
    ) -> RationalVectorList:
        _, sign_t, surplus_t = supported[pivot_t]
        scale = 1 << self.E
        row: RationalVectorList = [Fraction(0)] * num_slots

        for s, (_, sign_s, surplus_s) in supported.items():
            if s == pivot_t:
                row[s] = Fraction(1)
                continue
            diff = surplus_s - surplus_t
            if diff < -(self.E + 6):
                continue
            mag = 2.0 ** diff
            sgn = sign_s * sign_t
            quantized = int(round(sgn * mag * scale))
            if quantized != 0:
                row[s] = Fraction(quantized, scale)

        return row


def CALIBRATION_ENGINE(
    b0: RationalMatrix,
    compression: CompressionEngine | None = None,
    config: SolverConfig | None = None,
) -> CalibrationEngine:
    """Factory matching CALIBRATION_ENGINE wired to SolverConfig."""
    cfg = config or SolverConfig()
    num_coords = (len(b0[0]) // 2) if b0 else 1
    return CalibrationEngine(
        b0=b0,
        E=cfg.E,
        e=cfg.e,
        H=cfg.H,
        epsilon=cfg.resolved_epsilon(num_coords),
        compression=compression,
    )
