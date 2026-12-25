"""Independent exact rational certificate verifier for pseudo-splp."""

from __future__ import annotations

from fractions import Fraction
from typing import Sequence

from .subspaces import (
    dot,
    matvec,
    rref,
    to_fraction_matrix,
    to_fraction_vector,
    transpose,
)
from .types import (
    CertificateVerificationError,
    InfeasibleCertificate,
    LPCertificate,
    OptimalCertificate,
    UnboundedCertificate,
)


def verify_certificate(
    A: Sequence[Sequence[int | float | Fraction | str]],
    b: Sequence[int | float | Fraction | str],
    c: Sequence[int | float | Fraction | str],
    certificate: LPCertificate,
) -> bool:
    """Independently verify an LP certificate using 100% exact Fraction arithmetic.

    Raises CertificateVerificationError if any optimality, unboundedness,
    or Farkas infeasibility condition fails.
    """
    a_mat = to_fraction_matrix(A)
    b_vec = to_fraction_vector(b)
    c_vec = to_fraction_vector(c)
    m = len(b_vec)
    n = len(c_vec)

    if isinstance(certificate, OptimalCertificate):
        x = certificate.x
        y = certificate.y
        if len(x) != n:
            raise CertificateVerificationError(f"Expected len(x)={n}, got {len(x)}")
        if len(y) != m:
            raise CertificateVerificationError(f"Expected len(y)={m}, got {len(y)}")

        ax = matvec(a_mat, x)
        s = [b_vec[i] - ax[i] for i in range(m)]
        if not all(si >= 0 for si in s):
            raise CertificateVerificationError(f"Primal slack violation: s={s}")
        if not all(yi >= 0 for yi in y):
            raise CertificateVerificationError(f"Dual nonnegativity violation: y={y}")

        aty = matvec(transpose(a_mat), y) if m > 0 else [Fraction(0)] * n
        if aty != c_vec:
            raise CertificateVerificationError(
                f"Dual feasibility violation: A^T y={aty} != c={c_vec}"
            )

        comp = dot(s, y)
        if comp != 0:
            raise CertificateVerificationError(
                f"Complementarity violation: s^T y={comp} != 0"
            )

        if not all(s[i] + y[i] > 0 for i in range(m)):
            raise CertificateVerificationError(
                f"Strict complementarity violation: s+y={[s[i] + y[i] for i in range(m)]}"
            )

        expected_obj = dot(c_vec, x)
        if certificate.objective != expected_obj:
            raise CertificateVerificationError(
                f"Objective mismatch: certificate.objective={certificate.objective} != c^T x={expected_obj}"
            )
        return True

    if isinstance(certificate, UnboundedCertificate):
        x = certificate.x
        r = certificate.r
        if len(x) != n or len(r) != n:
            raise CertificateVerificationError("Dimension mismatch in UnboundedCertificate")

        ax = matvec(a_mat, x)
        if not all(ax[i] <= b_vec[i] for i in range(m)):
            raise CertificateVerificationError("Primal feasibility violation for x")

        ar = matvec(a_mat, r)
        if not all(ari <= 0 for ari in ar):
            raise CertificateVerificationError(f"Recession ray violation: A r={ar}")

        cr = dot(c_vec, r)
        if cr <= 0:
            raise CertificateVerificationError(
                f"Improving ray violation: c^T r={cr} <= 0"
            )
        return True

    if isinstance(certificate, InfeasibleCertificate):
        y = certificate.y
        if len(y) != m:
            raise CertificateVerificationError(f"Expected len(y)={m}, got {len(y)}")
        if not all(yi >= 0 for yi in y):
            raise CertificateVerificationError(f"Farkas nonnegativity violation: y={y}")

        aty = matvec(transpose(a_mat), y) if m > 0 else [Fraction(0)] * n
        if not all(v == 0 for v in aty):
            raise CertificateVerificationError(f"Farkas A^T y={aty} != 0")

        by = dot(b_vec, y)
        if by >= 0:
            raise CertificateVerificationError(f"Farkas b^T y={by} >= 0")

        _, pivots = rref(a_mat)
        rank_a = len(pivots)
        supp_size = sum(1 for yi in y if yi != 0)
        if supp_size > 1 + rank_a:
            raise CertificateVerificationError(
                f"Support size {supp_size} > 1 + rank(A) = {1 + rank_a}"
            )
        return True

    raise CertificateVerificationError(f"Unknown certificate type: {type(certificate)}")
