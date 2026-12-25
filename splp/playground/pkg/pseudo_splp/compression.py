"""Logarithmic Compression on Demand (Section 5)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Sequence, Set, Tuple

from .config import SolverConfig
from .subspaces import RationalMatrix, exact_det

logger = logging.getLogger(__name__)

MinorIndex = Tuple[int, Tuple[int, ...]]


def exact_fraction_log2(val: Fraction) -> float:
    """Compute log2(|val|) accurately for arbitrarily large/small Fractions."""
    num = abs(val.numerator)
    den = abs(val.denominator)
    if num == 0:
        raise ValueError("Cannot take log2 of zero")
    nb = num.bit_length()
    db = den.bit_length()
    shift_n = nb - 53
    shift_d = db - 53
    mant_n = (num >> shift_n) if shift_n >= 0 else (num << (-shift_n))
    mant_d = (den >> shift_d) if shift_d >= 0 else (den << (-shift_d))
    return (nb - db) + math.log2(mant_n / mant_d)


def quantize_dyadic(val: float, bits: int = 16) -> Fraction:
    """Quantize a float to a short dyadic rational round(val * 2^bits) / 2^bits."""
    scale = 1 << bits
    return Fraction(int(round(val * scale)), scale)


@dataclass
class CompressionEngine:
    """COMPRESSION_ENGINE(J) for minor log proxies and restart signaling."""

    b0: RationalMatrix
    dissociated_set: Set[MinorIndex] = field(default_factory=set)
    proxy_bits: int = 16
    base_scale_tol: float = 4.0
    rep_tol: float = 0.5
    max_dissociated_size: int = 0

    def __post_init__(self) -> None:
        self._det_cache: Dict[MinorIndex, Fraction] = {}
        self._ell_cache: Dict[MinorIndex, float] = {}
        self._proxy_cache: Dict[MinorIndex, Fraction] = {}
        self._scales: List[float] = []
        r = len(self.b0)
        if self.max_dissociated_size <= 0:
            self.max_dissociated_size = max(16, (r + 1) ** 3)
        for u in sorted(self.dissociated_set):
            det_u = self.get_minor_det(u)
            if det_u != 0:
                ell_u = exact_fraction_log2(det_u)
                self._ell_cache[u] = ell_u
                self._scales.append(ell_u)

    def get_minor_det(self, u: MinorIndex) -> Fraction:
        if u in self._det_cache:
            return self._det_cache[u]
        k, cols = u
        sub = [[self.b0[row][col] for col in cols] for row in range(k)]
        det_val = exact_det(sub)
        self._det_cache[u] = det_val
        return det_val

    def _is_representable(self, ell_u: float) -> bool:
        if abs(ell_u) <= self.base_scale_tol:
            return True
        if len(self.dissociated_set) >= self.max_dissociated_size:
            return True
        if not self._scales:
            return False

        for s1 in self._scales:
            for c1 in (-2, -1, 1, 2):
                rem = ell_u - c1 * s1
                if abs(rem - round(rem)) <= self.rep_tol and abs(rem) <= self.base_scale_tol:
                    return True
        for i, s1 in enumerate(self._scales):
            for s2 in self._scales[i + 1 :]:
                for c1 in (-1, 1):
                    for c2 in (-1, 1):
                        rem = ell_u - (c1 * s1 + c2 * s2)
                        if abs(rem) <= self.base_scale_tol:
                            return True
        return False

    def get_minor_proxy(self, u: MinorIndex) -> Tuple[str, Fraction | MinorIndex | None]:
        det_u = self.get_minor_det(u)
        if det_u == 0:
            return "ZERO", None

        if u in self._proxy_cache:
            return "OK", self._proxy_cache[u]

        ell_u = self._ell_cache.get(u)
        if ell_u is None:
            ell_u = exact_fraction_log2(det_u)
            self._ell_cache[u] = ell_u

        if u not in self.dissociated_set and not self._is_representable(ell_u):
            logger.debug("Compression restart triggered for minor %s (ell=%.3f)", u, ell_u)
            return "RESTART", u

        f_u = quantize_dyadic(ell_u, self.proxy_bits)
        self._proxy_cache[u] = f_u
        return "OK", f_u


def COMPRESSION_ENGINE(
    J: Sequence[MinorIndex] | Set[MinorIndex],
    b0: RationalMatrix,
    config: SolverConfig | None = None,
) -> CompressionEngine:
    """Factory matching COMPRESSION_ENGINE(J) wired to SolverConfig."""
    cfg = config or SolverConfig()
    return CompressionEngine(
        b0=b0,
        dissociated_set=set(J),
        proxy_bits=cfg.proxy_bits,
        base_scale_tol=cfg.base_scale_tol,
        rep_tol=cfg.rep_tol,
        max_dissociated_size=cfg.max_dissociated_size or 0,
    )
