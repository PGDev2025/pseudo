"""Exact rational subspace construction for homogenized primal/dual LP spaces."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Sequence, Tuple


RationalMatrix = List[List[Fraction]]
RationalVectorList = List[Fraction]


def to_fraction(val: int | float | Fraction | str) -> Fraction:
    """Convert a scalar to an exact Fraction."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        return Fraction(val).limit_denominator(10**12)
    return Fraction(val)


def to_fraction_matrix(
    mat: Sequence[Sequence[int | float | Fraction | str]],
) -> RationalMatrix:
    """Convert a 2D sequence to a matrix of Fractions."""
    return [[to_fraction(x) for x in row] for row in mat]


def to_fraction_vector(
    vec: Sequence[int | float | Fraction | str],
) -> RationalVectorList:
    """Convert a 1D sequence to a vector of Fractions."""
    return [to_fraction(x) for x in vec]


def transpose(mat: RationalMatrix) -> RationalMatrix:
    """Return the transpose of a rational matrix."""
    if not mat:
        return []
    m = len(mat)
    n = len(mat[0])
    return [[mat[i][j] for i in range(m)] for j in range(n)]


def matmul(a: RationalMatrix, b: RationalMatrix) -> RationalMatrix:
    """Multiply two rational matrices A (m x k) and B (k x n)."""
    if not a or not b:
        return []
    m, k, n = len(a), len(a[0]), len(b[0])
    return [
        [sum(a[i][p] * b[p][j] for p in range(k)) for j in range(n)]
        for i in range(m)
    ]


def matvec(a: RationalMatrix, x: Sequence[Fraction]) -> RationalVectorList:
    """Multiply rational matrix A (m x n) by vector x (n)."""
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def dot(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    """Exact dot product of two rational vectors."""
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def rref(mat: RationalMatrix) -> Tuple[RationalMatrix, List[int]]:
    """Compute Reduced Row Echelon Form (RREF) of a rational matrix."""
    if not mat:
        return [], []
    m = len(mat)
    n = len(mat[0])
    work = [row[:] for row in mat]
    pivots: List[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if work[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        work[r], work[piv] = work[piv], work[r]
        scale = work[r][c]
        work[r] = [v / scale for v in work[r]]
        for i in range(m):
            if i != r and work[i][c] != 0:
                factor = work[i][c]
                work[i] = [work[i][j] - factor * work[r][j] for j in range(n)]
        pivots.append(c)
        r += 1
    return work[: len(pivots)], pivots


def row_basis(mat: RationalMatrix) -> RationalMatrix:
    """Return a linearly independent row basis for the row space of mat."""
    basis, _ = rref(mat)
    return basis


def nullspace_basis(
    mat: RationalMatrix, num_cols: int | None = None
) -> RationalMatrix:
    """Compute a row basis for the right nullspace { x : mat @ x = 0 }."""
    if not mat:
        if num_cols is None:
            return []
        return [
            [Fraction(1) if i == j else Fraction(0) for j in range(num_cols)]
            for i in range(num_cols)
        ]
    n = len(mat[0])
    reduced, pivots = rref(mat)
    pivot_set = set(pivots)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis: RationalMatrix = []
    for fc in free_cols:
        vec = [Fraction(0)] * n
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivots):
            vec[pc] = -reduced[row_idx][fc]
        basis.append(vec)
    return basis


def solve_linear_system(
    a: RationalMatrix, b: Sequence[Fraction], num_vars: int | None = None
) -> RationalVectorList | None:
    """Solve A x = b exactly over Fraction. Returns None if inconsistent."""
    m = len(a)
    if m == 0:
        return [Fraction(0)] * (num_vars or 0)
    n = len(a[0])
    aug = [a[i][:] + [b[i]] for i in range(m)]
    reduced, pivots = rref(aug)
    for pc in pivots:
        if pc == n:
            return None
    x = [Fraction(0)] * n
    for idx, pc in enumerate(pivots):
        x[pc] = reduced[idx][n]
    return x


def exact_det(mat: RationalMatrix) -> Fraction:
    """Compute exact determinant of a square rational matrix."""
    k = len(mat)
    if k == 0:
        return Fraction(1)
    if k == 1:
        return mat[0][0]
    if k == 2:
        return mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]
    work = [row[:] for row in mat]
    sign = Fraction(1)
    det = Fraction(1)
    for i in range(k):
        piv = None
        for r in range(i, k):
            if work[r][i] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0)
        if piv != i:
            work[i], work[piv] = work[piv], work[i]
            sign = -sign
        diag = work[i][i]
        det *= diag
        for r in range(i + 1, k):
            if work[r][i] != 0:
                factor = work[r][i] / diag
                for c in range(i + 1, k):
                    work[r][c] -= factor * work[i][c]
    return sign * det


def restrict_subspace_zero(basis: RationalMatrix, coord: int) -> RationalMatrix:
    """Return a row basis for { v in rowspan(basis) : v[coord] = 0 }."""
    if not basis:
        return []
    col_vec = [[row[coord] for row in basis]]
    coeffs = nullspace_basis(col_vec, len(basis))
    if not coeffs:
        return []
    restricted = matmul(coeffs, basis)
    return row_basis(restricted)


@dataclass(frozen=True)
class AmbientSubspace:
    """Ambient space W = C x C_perp over N paired slots S = [N] x {+1, -1}."""

    num_coords: int
    basis_c: RationalMatrix
    basis_c_perp: RationalMatrix
    b0: RationalMatrix

    @property
    def num_rows(self) -> int:
        return len(self.b0)

    @property
    def num_slots(self) -> int:
        return 2 * self.num_coords

    @staticmethod
    def slot_index(coord: int, side: int) -> int:
        if side == 1:
            return 2 * coord
        if side == -1:
            return 2 * coord + 1
        raise ValueError(f"Invalid side {side}; expected +1 or -1")

    @staticmethod
    def slot_from_col(col: int) -> Tuple[int, int]:
        return col // 2, 1 if col % 2 == 0 else -1


def build_ambient_from_subspace(
    basis_plus: RationalMatrix, num_coords: int
) -> AmbientSubspace:
    """Build W = C x C_perp and ordered row basis B_0 from a row basis of C."""
    c_basis = row_basis(basis_plus)
    c_perp_basis = nullspace_basis(c_basis, num_coords)
    return _assemble_ambient(c_basis, c_perp_basis, num_coords)


def build_ambient_from_dual_restriction(
    basis_minus: RationalMatrix, num_coords: int
) -> AmbientSubspace:
    """Build W = (C_minus)^perp x C_minus from a row basis of C_minus."""
    c_perp_basis = row_basis(basis_minus)
    c_basis = nullspace_basis(c_perp_basis, num_coords)
    return _assemble_ambient(c_basis, c_perp_basis, num_coords)


def _assemble_ambient(
    c_basis: RationalMatrix, c_perp_basis: RationalMatrix, num_coords: int
) -> AmbientSubspace:
    num_slots = 2 * num_coords
    b0: RationalMatrix = []
    for row in c_basis:
        full_row = [Fraction(0)] * num_slots
        for i, val in enumerate(row):
            full_row[2 * i] = val
        b0.append(full_row)
    for row in c_perp_basis:
        full_row = [Fraction(0)] * num_slots
        for i, val in enumerate(row):
            full_row[2 * i + 1] = val
        b0.append(full_row)
    return AmbientSubspace(
        num_coords=num_coords,
        basis_c=c_basis,
        basis_c_perp=c_perp_basis,
        b0=b0,
    )


def build_homogenized_subspaces(
    a_mat: RationalMatrix, b_vec: Sequence[Fraction]
) -> AmbientSubspace:
    """Construct C, C_perp, and W = C x C_perp for Ax <= b."""
    m = len(b_vec)
    n = len(a_mat[0]) if m > 0 and a_mat else 0
    num_coords = m + 1

    generators_c: RationalMatrix = []
    for j in range(n):
        row = [-a_mat[i][j] for i in range(m)] + [Fraction(0)]
        generators_c.append(row)
    generators_c.append(list(b_vec) + [Fraction(1)])

    c_basis = row_basis(generators_c)
    c_perp_basis = nullspace_basis(c_basis, num_coords)
    return _assemble_ambient(c_basis, c_perp_basis, num_coords)


def build_unbounded_ray_subspace(
    a_mat: RationalMatrix, c_vec: Sequence[Fraction]
) -> AmbientSubspace:
    """Construct C_ray = { (-A r, c^T r - beta, beta) : r in R^n, beta in R }."""
    m = len(a_mat)
    n = len(c_vec)
    num_coords = m + 2

    generators: RationalMatrix = []
    for j in range(n):
        row = [-a_mat[i][j] for i in range(m)] + [c_vec[j], Fraction(0)]
        generators.append(row)
    beta_row = [Fraction(0)] * m + [Fraction(-1), Fraction(1)]
    generators.append(beta_row)

    return build_ambient_from_subspace(generators, num_coords)


def build_strict_complementarity_subspace(
    a_mat: RationalMatrix, b_vec: Sequence[Fraction], c_vec: Sequence[Fraction]
) -> AmbientSubspace:
    """Construct joint mixed subspace C_sc for strict complementarity."""
    m = len(b_vec)
    n = len(c_vec)
    total_vars = n + m + 1
    eqs: RationalMatrix = []

    for j in range(n):
        row = [Fraction(0)] * total_vars
        for i in range(m):
            row[n + i] = a_mat[i][j]
        row[n + m] = -c_vec[j]
        eqs.append(row)

    duality_row = [Fraction(0)] * total_vars
    for j in range(n):
        duality_row[j] = -c_vec[j]
    for i in range(m):
        duality_row[n + i] = b_vec[i]
    eqs.append(duality_row)

    param_basis = nullspace_basis(eqs, total_vars)
    num_coords = 2 * m + 1
    generators: RationalMatrix = []
    for z in param_basis:
        x_part = z[:n]
        y_part = z[n : n + m]
        alpha = z[n + m]
        s_part = [
            alpha * b_vec[i] - sum(a_mat[i][j] * x_part[j] for j in range(n))
            for i in range(m)
        ]
        generators.append(s_part + y_part + [alpha])

    return build_ambient_from_subspace(generators, num_coords)
