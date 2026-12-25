"""Typed certificate dataclasses and domain exceptions for pseudo-splp."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Literal, Tuple, Union


RationalVector = Tuple[Fraction, ...]
RationalMatrix = List[List[Fraction]]


class SPLPError(Exception):
    """Base exception for pseudo-splp errors."""


class CertificateVerificationError(SPLPError, AssertionError):
    """Raised when an LP certificate fails exact rational verification."""


class RestartBudgetExceededError(SPLPError):
    """Raised when DECIDE_SIDES exceeds its compression restart budget."""


class ProbeBudgetExceededError(SPLPError):
    """Raised when price search exceeds its probe budget."""


@dataclass(frozen=True)
class OptimalCertificate:
    """Exact strictly complementary primal-dual optimality certificate."""

    x: RationalVector
    y: RationalVector
    objective: Fraction
    status: Literal["OPTIMAL"] = "OPTIMAL"

    def x_float(self) -> List[float]:
        return [float(v) for v in self.x]

    def y_float(self) -> List[float]:
        return [float(v) for v in self.y]

    @property
    def objective_float(self) -> float:
        return float(self.objective)


@dataclass(frozen=True)
class UnboundedCertificate:
    """Exact primal feasible point and improving recession ray certificate."""

    x: RationalVector
    r: RationalVector
    status: Literal["UNBOUNDED"] = "UNBOUNDED"

    def x_float(self) -> List[float]:
        return [float(v) for v in self.x]

    def r_float(self) -> List[float]:
        return [float(v) for v in self.r]


@dataclass(frozen=True)
class InfeasibleCertificate:
    """Exact Farkas infeasibility certificate."""

    y: RationalVector
    status: Literal["INFEASIBLE"] = "INFEASIBLE"

    def y_float(self) -> List[float]:
        return [float(v) for v in self.y]


LPCertificate = Union[OptimalCertificate, UnboundedCertificate, InfeasibleCertificate]
