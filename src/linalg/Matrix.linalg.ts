import { clip } from '../math/clip.js';
import { Matrix } from './Matrix.js';
import { Vector } from './Vector.js';
import { rankSvd, type SVDCutoffOptions } from './Matrix.svd.js';
import {
  checkNonNegative,
  checkOptions,
  checkPositiveInteger,
  checkRecord,
  checkVectorOut,
  scanExtent,
  scanNonFinite,
  assertSquare
} from './checks.js';

// =======================================================================
// Matrix.linalg.ts
//
// Linear-algebra algorithms for Matrix, including factorizations, linear
// system solves, rank and determinant calculations, QR updates, and
// eigendecomposition. Matrix instance and static methods delegate to the
// exported functions in this module; the remaining helpers are private
// implementation details.
//
// The algorithms operate on arbitrary Matrix instances and use the
// unchecked getUnchecked, setUnchecked, and flatIndex accessors in their
// inner loops. These accessors are public for this internal cooperation,
// but callers should use Matrix's checked API instead.
// =======================================================================

/**
 * A single eigenvalue, real or complex. Complex eigenvalues of a real
 * matrix always occur in conjugate pairs; each conjugate is reported as
 * its own entry (same `re`, opposite-signed `im`).
 */
export interface Eigenvalue {
  /** Real part. */
  re: number;
  /** Imaginary part; `0` for a real eigenvalue. */
  im: number;
}

/**
 * Result of `Matrix.qr()`: a Householder QR factorization such that
 * `A = Q * R`.
 */
export interface QRDecomposition {
  /** Orthogonal factor, `rows x rows`. */
  Q: Matrix;
  /** Upper-triangular factor, `rows x cols` (trapezoidal if `rows > cols`). */
  R: Matrix;
}

/**
 * Result of `Matrix.qrPivot()`: a Householder QR factorization with column
 * pivoting, in compact (LAPACK `dgeqp3`) storage, such that
 * `A[:, perm] = Q * R` with `Q` orthogonal (`rows x k`, `k = min(rows, cols)`,
 * never stored) and `R` upper trapezoidal (`k x cols`) with diagonal
 * entries of nonincreasing magnitude.
 */
export interface QRPivotDecomposition {
  /**
   * `rows x cols` working matrix: `R` on and above the diagonal; below the
   * diagonal, the essential parts of the Householder vectors (the leading
   * `1` of each vector is implicit). Use `Matrix.qrPivotR()` and
   * `Matrix.qrPivotQ()` to extract the factors.
   */
  QR: Matrix;
  /** Scalar factors of the `k = min(rows, cols)` Householder reflectors `H_j = I - tau_j * v_j * v_j^T`. */
  tau: Vector;
  /**
   * Column permutation: `perm[j]` is the index, in the original matrix, of
   * the column now in position `j`, so that `A[:, perm] = Q * R`.
   */
  perm: number[];
}

/**
 * A single eigenvalue paired with its eigenvector, as returned by
 * `Matrix.eig()`. A real matrix's eigenvector for a genuinely complex
 * eigenvalue is itself genuinely complex, so it's split into real and
 * imaginary parts rather than using a single real `Vector`; `vectorIm` is
 * all-zero whenever `value.im` is `0`.
 */
export interface Eigenpair {
  /** The eigenvalue. */
  value: Eigenvalue;
  /** Real part of the eigenvector. */
  vectorRe: Vector;
  /** Imaginary part of the eigenvector; all-zero for a real eigenvalue. */
  vectorIm: Vector;
}

/**
 * Result of `Matrix.lu()`: a partial-pivoted LU factorization such that
 * `P * A = L * U`, where `P` is the row permutation implied by `perm`.
 */
export interface LUDecomposition {
  /** Unit lower-triangular factor (1s on the diagonal). */
  L: Matrix;
  /** Upper-triangular factor. */
  U: Matrix;
  /**
   * Row permutation applied during pivoting: `perm[i]` is the index, in
   * the original matrix, of the row now in position `i`. Apply it to a
   * vector `b` with `perm.map(p => b.data[p])` before the triangular
   * solves.
   */
  perm: number[];
  /**
   * Parity of the row permutation: `+1` for an even number of row swaps,
   * `-1` for an odd number. `sign * product(diag(U))` equals `det(A)`.
   */
  sign: number;
}

/** Options of `Matrix.rank()`. */
export interface RankOptions extends SVDCutoffOptions {
  /**
   * How the rank is computed. `'svd'` counts the singular values above the
   * cutoff `max(atol, rtol * s[0])`: the robust, numpy-compatible choice,
   * `O(rows * cols * min(rows, cols))` with a sizeable constant.
   * `'elimination'` counts the pivots of Gaussian elimination with partial
   * pivoting that exceed `max(atol, rtol * normInf)`: cheaper
   * (`O(rows * cols * min(rows, cols))` with a small constant) but not
   * rank-revealing, so it can miss the rank deficiency of ill-conditioned
   * matrices. `atol` and `rtol` keep their meaning with both methods, but
   * `rtol` is relative to a different quantity and has a different default
   * (see below).
   * @default 'svd'
   */
  method?: 'svd' | 'elimination';
}

// -----------------------------------------------------------------
// Gaussian elimination: shared building block for rank/determinant/
// inverse/lu.
// -----------------------------------------------------------------

/**
 * The error thrown by `cholesky` for a matrix that is not positive definite, so that callers
 * which retry with a perturbed matrix (see `makeHessianSpd`) can tell this expected failure apart
 * from any other one, such as an invalid argument. It is an ordinary `Error` for everybody else,
 * so it is documented as such.
 *
 * @internal
 */
export class NotPositiveDefiniteError extends Error {}

/** A new `rows x cols` matrix of `NaN`: the result for a matrix with a `NaN` entry. */
function nanMatrix(rows: number, cols: number): Matrix {
  return new Matrix(rows, cols).fill(NaN);
}

// A matrix whose largest entry lies in [ELIMINATION_MIN, ELIMINATION_MAX] is eliminated as it
// is. Elimination with partial pivoting never grows an entry by more than a factor 2^(n-1), so
// the upper bound leaves room for n up to ~120 before an intermediate result can overflow,
// and the lower bound keeps the rounding error of subnormal results (an absolute 2^-1074)
// negligible compared with the entries. The window is wide, so ordinary matrices never take the
// scaled path; and since the scale is a power of two, scaling does not even change the bits
// of the results, except where it prevents an overflow or an underflow.
const ELIMINATION_MAX = 2 ** 900;
const ELIMINATION_MIN = 2 ** -900;
// Bands of the running product of the pivots of `determinant`, see there.
const PIVOT_HIGH = 2 ** 200;
const PIVOT_LOW = 2 ** -200;
const PRODUCT_HIGH = 2 ** 500;
const PRODUCT_LOW = 2 ** -500;
/** Smallest positive normal double. */
const MIN_NORMAL = 2 ** -1022;

/**
 * The power of two `σ` by which the entries `data` of a matrix (or a right-hand side) are divided
 * before Gaussian elimination (or substitution), so that these cannot overflow, nor lose the
 * entries to underflow. Used by `lu`, `solve`, `inverse`, `determinant`, `rank` (elimination)
 * and `cond1`.
 *
 * `σ` is `1` if the largest entry is in the safe window, so that ordinary matrices are not
 * touched. Otherwise it is the power of two just below the largest entry (`powerOfTwoScale`,
 * the same helper as for the Householder norms), unless dividing by it would push the
 * smallest nonzero entry out of the normal range: entries that span (nearly) the
 * whole range of doubles cannot be scaled safely, and are used as they are, as before.
 * @param data The entries. `NaN` is ignored, and an infinite entry disables the scaling.
 * @param extent The largest absolute entry, if the caller knows it already (`scanExtent`).
 * @returns `σ`, a power of two (`1` for all zeros).
 * @internal
 */
export function safeScale(data: Float64Array, extent?: number): number {
  let max = extent ?? 0;
  if (extent === undefined) {
    for (let i = 0; i < data.length; i++) {
      const x = Math.abs(data[i]);
      if (x > max) max = x;
    }
  }
  if (max === 0 || max === Infinity || (max >= ELIMINATION_MIN && max <= ELIMINATION_MAX)) {
    return 1;
  }
  const sigma = powerOfTwoScale(data, 0, 1, data.length);
  if (sigma > 1) {
    let min = Infinity;
    for (let i = 0; i < data.length; i++) {
      const x = Math.abs(data[i]);
      if (x !== 0 && x < min) min = x;
    }
    if (min / sigma < MIN_NORMAL) return 1;
  }
  return sigma;
}

/**
 * Multiplies `x` by `2^e` without a spurious overflow or underflow of `2^e` itself, and with
 * at most one rounding (when the result is subnormal), like C's `ldexp`.
 * @param x The number.
 * @param e The integer exponent. Clamped to `±3000`, far beyond the range of doubles.
 * @returns `x * 2^e`.
 * @internal
 */
export function ldexp(x: number, e: number): number {
  let r = x;
  let k = clip(e, -3000, 3000);
  while (k > 1000) {
    r *= 2 ** 1000;
    k -= 1000;
  }
  while (k < -1000) {
    r *= 2 ** -1000;
    k += 1000;
  }
  return r * 2 ** k;
}

/**
 * Undoes the scaling of a solve, in place. The factors are those of `A / sigma`, solved against
 * `b / tau`, so the solution `y` of the scaled system relates to the wanted `x` by
 * `x = y * tau / sigma`. Applying that factor last, with `ldexp`, gives `±Infinity` for an `x`
 * that is out of range, rather than `NaN`. Does nothing when both scales are `1`, as for every
 * ordinary system. Internal; not part of the public API.
 * @param x The solution of the scaled system, overwritten with the solution.
 * @param tau The power of two that the right-hand side was divided by (`safeScale`).
 * @param sigma The power of two that the matrix was divided by (`safeScale`).
 * @internal
 */
export function unscaleSolution(x: Float64Array, tau: number, sigma: number): void {
  if (sigma === 1 && tau === 1) return;
  const shift = Math.round(Math.log2(tau)) - Math.round(Math.log2(sigma));
  for (let i = 0; i < x.length; i++) x[i] = ldexp(x[i], shift);
}

/**
 * A copy of `A` divided by the power of two `sigma` (exactly, barring underflow).
 * @param A The matrix. Not modified.
 * @param sigma A power of two, see `safeScale`.
 * @returns A new matrix `A / sigma`.
 */
function scaledCopy(A: Matrix, sigma: number): Matrix {
  const m = A.copy();
  if (sigma !== 1) {
    const d = m.data;
    for (let i = 0; i < d.length; i++) d[i] /= sigma;
  }
  return m;
}

/**
 * Finds the best pivot row for column `col`, searching rows `startRow..m.rows-1`.
 * Used internally by `forwardEliminate` and `inverse` to share the
 * same partial-pivoting (largest-magnitude-entry) selection logic.
 * @param m The matrix to search (may be a working copy or an augmented matrix).
 * @param col Column to search (0-based).
 * @param startRow First row to consider (0-based).
 * @param tol Entries with absolute value at or below this are never chosen as a pivot.
 * @returns The 0-based row index of the best pivot, or `-1` if none exceeds `tol`.
 */
function findPivotRow(m: Matrix, col: number, startRow: number, tol: number): number {
  let pivotRow = -1;
  let pivotVal = tol;
  for (let i = startRow; i < m.rows; i++) {
    const v = Math.abs(m.getUnchecked(i, col));
    if (v > pivotVal) {
      pivotVal = v;
      pivotRow = i;
    }
  }
  return pivotRow;
}

/**
 * Reduces `m` in place to row echelon form via Gaussian elimination with
 * partial pivoting (forward elimination only, no back-substitution or row
 * scaling). Shared building block for `rank()` and `determinant()`, which
 * both need the same elimination but reduce the result differently — and,
 * deliberately, use different `tol` values: `determinant()` always passes
 * `0` (matching LAPACK/numpy's exact-zero-only convention, same as
 * `lu()`), while `rank()` defaults to an auto-scaled nonzero tolerance
 * (see its own docstring), since detecting near-singularity (not just
 * exact singularity) is rank's whole job.
 * @param m The working matrix, destroyed by the elimination: pass a copy, scaled by
 *   `scaledCopy` if need be.
 * @param tol Absolute tolerance below which a candidate pivot is treated as zero, in the
 *   units of `m`.
 * @returns `rank` is the number of pivots found; `sign` is `+1`/`-1` tracking the row-swap
 *   parity; `pivots` are the pivot values (of `m`) in the order they were chosen.
 */
function forwardEliminate(m: Matrix, tol = 0): { rank: number; sign: number; pivots: number[] } {
  let rank = 0;
  let sign = 1;
  const pivots: number[] = [];
  for (let col = 0; col < m.cols && rank < m.rows; col++) {
    const pivotRow = findPivotRow(m, col, rank, tol);
    if (pivotRow === -1) continue;
    if (pivotRow !== rank) {
      m.swapRowsSelf(rank, pivotRow);
      sign = -sign;
    }
    const pivot = m.getUnchecked(rank, col);
    pivots.push(pivot);
    for (let i = rank + 1; i < m.rows; i++) {
      const factor = m.getUnchecked(i, col) / pivot;
      if (factor !== 0) m.addScaledRowSelf(i, rank, -factor);
    }
    rank++;
  }
  return { rank, sign, pivots };
}

/**
 * The scale factor `c` in the default `rtol` of `rank()` with `method:
 * 'elimination'`, `c * max(rows, cols) * Number.EPSILON`.
 */
const RANK_TOL_SCALE = 10;

/**
 * Computes the rank of `A` (the number of linearly independent
 * rows/columns), by default from the singular values (`method: 'svd'`),
 * the approach of `numpy.linalg.matrix_rank`: the rank is the number of
 * singular values above `max(atol, rtol * s[0])`, with `rtol` defaulting to
 * `max(rows, cols) * Number.EPSILON`. This is reliable for ill-conditioned
 * and badly scaled matrices, and it is the same cutoff `lstsq()` and
 * `pinv()` use, so `rank()` and `lstsq().rank` agree.
 *
 * `method: 'elimination'` selects the cheaper, older estimate: Gaussian
 * elimination with partial pivoting, which counts the pivots above
 * `max(atol, rtol * A.normInf())`, with `rtol` defaulting to `c * max(rows,
 * cols) * Number.EPSILON`, `c = 10` — a scale-relative formula of the same
 * shape as numpy's, with the infinity norm standing in for the largest
 * singular value. Elimination is inherently an approximation, not
 * rank-revealing, and its default is ten times more tolerant than the SVD
 * one: use it for well-scaled matrices when the cost of an SVD matters.
 *
 * Passing a plain number `atol` is shorthand for `{ atol, rtol: 0 }`
 * with the SVD method: an absolute threshold on the singular values, as in
 * `numpy.linalg.matrix_rank(A, tol)`. `0` counts every nonzero singular
 * value.
 * @param A The matrix to inspect.
 * @param options Either an absolute tolerance on the singular values, or
 * `{ method, atol, rtol }`, see {@link RankOptions}.
 * @returns The rank, between `0` and `min(rows, cols)`.
 * @throws {RangeError} If `atol` or `rtol` is negative or `NaN`, if `method`
 * is unknown, or if `A` has an infinite entry.
 * @throws {Error} For the SVD method, if the QR iteration fails to converge,
 * which is not expected for finite input.
 * @throws {TypeError} If `options` is neither a number nor an object, or
 *   `atol` or `rtol` is not a number.
 */
export function rank(A: Matrix, options?: number | RankOptions): number {
  if (typeof options !== 'number') checkOptions(options, 'rank');
  const opts: RankOptions =
    typeof options === 'number' ? { atol: options, rtol: 0 } : (options ?? {});
  const method = opts.method ?? 'svd';
  if (method === 'svd') return rankSvd(A, opts);
  if (method !== 'elimination') {
    throw new RangeError(`Matrix.rank: unknown method '${String(method)}'.`);
  }
  const atol = opts.atol ?? 0;
  const rtol = opts.rtol ?? RANK_TOL_SCALE * Math.max(A.rows, A.cols) * Number.EPSILON;
  checkNonNegative(atol, 'atol', 'rank');
  checkNonNegative(rtol, 'rtol', 'rank');
  const extent = scanExtent(A, 'rank');
  if (Number.isNaN(extent)) return NaN;
  // Eliminate (and measure) the matrix in its safe range, so that neither the pivots nor
  // `normInf` can overflow.
  const sigma = safeScale(A.data, extent);
  const m = scaledCopy(A, sigma);
  return forwardEliminate(m, Math.max(atol / sigma, rtol * m.normInf())).rank;
}

/**
 * Computes the determinant of `A`, via Gaussian elimination with partial
 * pivoting. Like `lu()`, there is no tolerance parameter: a pivot only
 * counts as missing if it's *exactly* `0`, matching the convention LAPACK
 * and numpy use internally (they compute the determinant from the same
 * kind of LU factorization). A near-singular matrix will generally return
 * a small-but-nonzero float here, not `0` — if you need near-singularity
 * detection, use `rank()` instead, which is built for exactly that.
 *
 * The result is not affected by the scale of the matrix: the elimination runs on the
 * matrix scaled into a safe range, and the product of the pivots is accumulated as a
 * mantissa and a binary exponent. So the determinant is exact to rounding whenever it is
 * representable, even if the matrix has entries near `1e308` or `1e-308`, or if the
 * partial products of the pivots would overflow or underflow. It overflows to `±Infinity`
 * (and underflows to `±0`) only if the true determinant does, which is not rare: the
 * determinant of a `3x3` matrix with entries of order `1e200` is out of range.
 * @param A The matrix to compute the determinant of. Must be square.
 * @returns The determinant.
 * @throws {RangeError} If `A` is not square.
 * @throws {RangeError} If `A` has an infinite entry.
 */
export function determinant(A: Matrix): number {
  assertSquare(A, 'determinant');
  const extent = scanExtent(A, 'determinant');
  if (Number.isNaN(extent)) return NaN;
  const n = A.rows;
  const sigma = safeScale(A.data, extent);
  const { rank: r, sign, pivots } = forwardEliminate(scaledCopy(A, sigma), 0);
  if (r < n) return 0;
  // det(A) = sigma^n * sign * product(pivots). The product is accumulated as `prod * 2^exp`, with
  // `prod` renormalized only when a pivot, or the running product, leaves a wide safe band: for
  // ordinary matrices it is the plain product, in the same order as always. After the check
  // `|prod| in [2^-500, 2^500]` and `|p| in [2^-200, 2^200]`, so `prod * p` cannot overflow or
  // underflow; the renormalizations are exact (powers of two).
  let prod = sign;
  let exp = sigma === 1 ? 0 : n * Math.round(Math.log2(sigma));
  for (let k = 0; k < pivots.length; k++) {
    let p = pivots[k];
    const ap = Math.abs(p);
    if (ap > PIVOT_HIGH || ap < PIVOT_LOW) {
      const e = Math.floor(Math.log2(ap));
      p /= 2 ** e;
      exp += e;
    }
    prod *= p;
    const a = Math.abs(prod);
    if (a > PRODUCT_HIGH || a < PRODUCT_LOW) {
      const e = Math.floor(Math.log2(a));
      prod /= 2 ** e;
      exp += e;
    }
  }
  return exp === 0 ? prod : ldexp(prod, exp);
}

/**
 * Gauss-Jordan inversion of `A / sigma`, with partial pivoting.
 * @param A A finite square matrix. Not modified.
 * @param sigma The power of two `A` is divided by, see `safeScale`.
 * @returns The inverse of `A / sigma`, that is `sigma` times the inverse of `A`; `null` if `A`
 * is singular.
 */
function invertScaled(A: Matrix, sigma: number): Matrix | null {
  const n = A.rows;
  // Augment [A | I] and row-reduce the left half to I; the right half
  // then becomes A^-1.
  const aug = new Matrix(n, 2 * n);
  for (let i = 0; i < n; i++) {
    aug.data.set(A.data.subarray(A.flatIndex(i, 0), A.flatIndex(i, 0) + n), aug.flatIndex(i, 0));
    if (sigma !== 1) {
      const offset = aug.flatIndex(i, 0);
      for (let j = 0; j < n; j++) aug.data[offset + j] /= sigma;
    }
    aug.setUnchecked(i, n + i, 1);
  }
  for (let col = 0; col < n; col++) {
    const pivotRow = findPivotRow(aug, col, col, 0);
    if (pivotRow === -1) return null;
    if (pivotRow !== col) aug.swapRowsSelf(col, pivotRow);
    const pivot = aug.getUnchecked(col, col);
    const reciprocal = 1 / pivot;
    if (Number.isFinite(reciprocal)) {
      aug.scaleRowSelf(col, reciprocal);
    } else {
      // A subnormal pivot: its reciprocal overflows, and multiplying by it would turn the
      // zeros of the row into NaN. Divide instead.
      const offset = aug.flatIndex(col, 0);
      for (let j = 0; j < 2 * n; j++) aug.data[offset + j] /= pivot;
    }
    for (let i = 0; i < n; i++) {
      if (i === col) continue;
      const factor = aug.getUnchecked(i, col);
      if (factor !== 0) aug.addScaledRowSelf(i, col, -factor);
    }
  }
  const res = new Matrix(n, n);
  for (let i = 0; i < n; i++) {
    res.data.set(
      aug.data.subarray(aug.flatIndex(i, n), aug.flatIndex(i, n) + n),
      res.flatIndex(i, 0)
    );
  }
  return res;
}

/**
 * Computes the inverse of `A`, via Gauss-Jordan elimination with partial
 * pivoting. The elimination runs on the matrix scaled into a safe range, so
 * it works for entries near `1e308` or `1e-308`; an entry of the inverse
 * that is out of range is `±Infinity` (or `±0`).
 * @param A The matrix to invert. Must be square.
 * @returns A new matrix `M` such that `A.matmul(M)` is (up to
 *   floating-point error) the identity matrix.
 * @throws {RangeError} If `A` is not square.
 * @throws {Error} If `A` is singular (not invertible).
 * @throws {RangeError} If `A` has an infinite entry.
 */
export function inverse(A: Matrix): Matrix {
  assertSquare(A, 'inverse');
  const n = A.rows;
  const extent = scanExtent(A, 'inverse');
  if (Number.isNaN(extent)) return nanMatrix(n, n);
  const sigma = safeScale(A.data, extent);
  const res = invertScaled(A, sigma);
  if (res === null) throw new Error('Matrix.inverse: matrix is singular.');
  // inverse(A) = inverse(A / sigma) / sigma
  if (sigma !== 1) {
    const d = res.data;
    for (let i = 0; i < d.length; i++) d[i] /= sigma;
  }
  return res;
}

/**
 * Computes a partial-pivoted LU factorization of `A`, such that `P * A =
 * L * U` for the row permutation `P` implied by `perm`. Factoring once
 * and reusing the result via `solveLU` (or `solveLower`/`solveUpper`) is
 * much cheaper than calling `solve()` repeatedly against the same matrix
 * with different right-hand sides (e.g. inside a Newton solver that
 * reuses a Jacobian across corrector steps).
 *
 * There is no tolerance parameter: matching the convention used by
 * LAPACK's `dgetrf` (which this is modeled on), the pivot in each column
 * is always the largest-magnitude entry available, regardless of how
 * small it is — only a pivot that is *exactly* `0` counts as missing. A
 * fuzzy "close enough to zero" threshold isn't part of plain LU pivoting
 * in reference implementations; if you need that kind of near-singularity
 * detection, use `rank()`, which does expose a tolerance for exactly this
 * purpose.
 *
 * The elimination is safe for any finite matrix: if the largest entry is
 * close to the limits of the double range (beyond about `1e±270`), the
 * matrix is scaled by a power of two before the elimination and `U` is
 * scaled back after it, so a matrix with entries near `1e308` or `1e-308` is
 * not reported singular. The factors are then exact, except that an entry
 * of `U` that is out of range (it can exceed the largest entry of `A` by the
 * growth of the elimination) is `±Infinity`; `solve()` is not affected by
 * that, since it works on the scaled factors.
 *
 * Repeated factorizations of same-sized matrices (e.g. one per step of
 * an implicit ODE solver) can avoid all allocation by passing the
 * factorization returned by an earlier call as `out`. `A` may even be
 * `out.U` itself, in which case the matrix is factored in place, without
 * copying it first.
 * @param A The matrix to factor. Must be square. It is never modified,
 * except when it is `out.U` (see `out`).
 * @param out Optional storage to reuse: a factorization whose `L` and `U`
 * are `n x n` matrices and whose `perm` has length `n`, as returned by an
 * earlier call for a matrix of the same size. Its `L`, `U`, `perm` and
 * `sign` are overwritten and the same object is returned. `A` may be
 * `out.U`, but not `out.L`. If this function throws, the contents of
 * `out` are undefined. Omit to allocate a new factorization.
 * @returns The `{ L, U, perm, sign }` factorization: `out` if given,
 * otherwise a new object.
 * @throws {RangeError} If `A` is not square, if `out` does not match the
 * size of `A`, or if `A` is `out.L`.
 * @throws {Error} If `A` is singular (some column's largest available
 * pivot is exactly `0`).
 * @throws {RangeError} If `A` has an infinite entry.
 * @throws {TypeError} If `out` is given but is not an `LUDecomposition`.
 */
export function lu(A: Matrix, out?: LUDecomposition): LUDecomposition {
  const result = prepareLU(A, out, 'lu');
  const sigma = factorLU(A, result, 'lu');
  // `factorLU` leaves the factors of `A / sigma`: P * A = L * (sigma * U').
  if (sigma !== 1) {
    const u = result.U.data;
    for (let i = 0; i < u.length; i++) u[i] *= sigma;
  }
  return result;
}

const LU_LABEL = 'an LUDecomposition { L, U, perm, sign }';
const QR_LABEL = 'a QRDecomposition { Q, R }';
const QR_PIVOT_LABEL = 'a QRPivotDecomposition { QR, tau, perm }';

/**
 * Validates the arguments of `lu()` and `solve()` and returns the storage for the
 * factorization: `out`, or a new one. `who` names the public method in error messages.
 */
function prepareLU(A: Matrix, out: LUDecomposition | undefined, who: string): LUDecomposition {
  assertSquare(A, who);
  const n = A.rows;
  if (out !== undefined)
    checkRecord(out, { matrices: ['L', 'U'], arrays: ['perm'] }, who, 'out', LU_LABEL);
  const result = out ?? {
    L: new Matrix(n, n),
    U: new Matrix(n, n),
    perm: new Array<number>(n),
    sign: 1
  };
  const { L, U, perm } = result;
  if (L.rows !== n || L.cols !== n || U.rows !== n || U.cols !== n || perm.length !== n) {
    throw new RangeError(
      `Matrix.${who}: out must hold ${n}x${n} L and U factors and a permutation of length ${n}.`
    );
  }
  if (A === L) throw new RangeError(`Matrix.${who}: A must not be out.L.`);
  return result;
}

/**
 * Factors `A` into `result`, which `prepareLU` has validated: partial-pivoted LU, in
 * the style of `dgetrf`. The matrix is divided by the power of two `sigma` first if its
 * entries are close to the limits of the double range (see `safeScale`), so
 * that the elimination can neither overflow nor underflow. Since the scale is a power of two,
 * the multipliers in `L` are exactly those of `A`, while `U` holds the factor of
 * `A / sigma`, that is `U / sigma`.
 * @param A The matrix to factor, which may be `result.U`.
 * @param result The storage from `prepareLU`.
 * @param who Name of the public method, for the error messages.
 * @returns `sigma`, `1` for ordinary matrices: `U` of the result must be multiplied by it to
 *   get the factor of `A`, and a right-hand side divided by it to be solved against `U`.
 */
function factorLU(A: Matrix, result: LUDecomposition, who: string): number {
  const { L, U, perm } = result;
  const n = A.rows;
  const u = U.data;
  const l = L.data;
  const extent = scanExtent(A, who);
  if (Number.isNaN(extent)) {
    u.fill(NaN);
    l.fill(NaN);
    for (let i = 0; i < n; i++) perm[i] = i;
    result.sign = 1;
    return 1;
  }
  const sigma = safeScale(A.data, extent);
  if (A !== U) u.set(A.data);
  if (sigma !== 1) for (let i = 0; i < u.length; i++) u[i] /= sigma;
  l.fill(0);
  for (let i = 0; i < n; i++) {
    l[i * n + i] = 1;
    perm[i] = i;
  }
  let sign = 1;

  for (let col = 0; col < n; col++) {
    let pivotRow = -1;
    let pivotVal = 0;
    for (let i = col; i < n; i++) {
      const v = Math.abs(u[i * n + col]);
      if (v > pivotVal) {
        pivotVal = v;
        pivotRow = i;
      }
    }
    if (pivotRow === -1) throw new Error(`Matrix.${who}: matrix is singular.`);
    if (pivotRow !== col) {
      const colOffset = col * n;
      const pivotOffset = pivotRow * n;
      for (let j = 0; j < n; j++) {
        const tmp = u[colOffset + j];
        u[colOffset + j] = u[pivotOffset + j];
        u[pivotOffset + j] = tmp;
      }
      // Rows of L to the left of `col` already hold computed
      // multipliers; swap those along with U's rows so that
      // P * A === L * U still holds after the pivot.
      for (let k = 0; k < col; k++) {
        const tmp = l[colOffset + k];
        l[colOffset + k] = l[pivotOffset + k];
        l[pivotOffset + k] = tmp;
      }
      [perm[col], perm[pivotRow]] = [perm[pivotRow], perm[col]];
      sign = -sign;
    }
    const pivotOffset = col * n;
    const pivot = u[pivotOffset + col];
    for (let i = col + 1; i < n; i++) {
      const rowOffset = i * n;
      const factor = u[rowOffset + col] / pivot;
      if (factor !== 0) {
        // Columns up to `col` are eliminated: U's entry is set to
        // an exact 0 and the multiplier is stored in L instead.
        u[rowOffset + col] = 0;
        l[rowOffset + col] = factor;
        for (let j = col + 1; j < n; j++) u[rowOffset + j] -= factor * u[pivotOffset + j];
      }
    }
  }
  result.sign = sign;
  return sigma;
}

/**
 * Solves `A * x = b` for `x`, treating `A` as lower triangular: only
 * entries on and below the diagonal are read, so this can be called
 * directly on the `L` factor from `lu()`.
 * @param A The (conceptually lower-triangular) coefficient matrix. Must be square.
 * @param b The right-hand side vector. Must have `b.size === A.rows`.
 * @param unitDiagonal If `true`, the diagonal is assumed to be all 1s (as
 *   `lu()`'s `L` always is) and is never read, avoiding a division.
 * @param out Optional vector of size `A.rows` that receives the solution,
 *   avoiding an allocation. It may be `b` itself, which is then
 *   overwritten with the solution. If this function throws, the contents
 *   of `out` are undefined.
 * @returns The solution vector `x`: `out` if given, otherwise a new vector.
 * @throws {RangeError} If `A` is not square, `b.size !== A.rows`, or
 *   `out.size !== A.rows`.
 * @throws {Error} If `unitDiagonal` is `false` and a zero diagonal entry is encountered.
 */
export function solveLower(A: Matrix, b: Vector, unitDiagonal = false, out?: Vector): Vector {
  return substituteLower(A, b, unitDiagonal, out, 'solveLower');
}

/** Implementation of `solveLower()`, shared with `solveLU()` and `solveCholesky()`; `who` names the public method in errors. */
function substituteLower(
  A: Matrix,
  b: Vector,
  unitDiagonal: boolean,
  out: Vector | undefined,
  who: string
): Vector {
  assertSquare(A, who);
  if (b.size !== A.rows)
    throw new RangeError(
      `Matrix.${who}: shape mismatch: ${A.rows}x${A.cols} vs vector of size ${b.size}.`
    );
  if (out !== undefined) checkVectorOut(out, `Matrix.${who}`);
  if (out !== undefined && out.size !== A.rows)
    throw new RangeError(`Matrix.${who}: out has size ${out.size}, expected ${A.rows}.`);
  const n = A.rows;
  // Row i reads only x[0..i-1], which are already final, and b[i] before
  // writing x[i]: so `x` may alias `b`.
  const x = out ?? new Vector(n);
  for (let i = 0; i < n; i++) {
    const offset = A.flatIndex(i, 0);
    let s = b.data[i];
    for (let j = 0; j < i; j++) s -= A.data[offset + j] * x.data[j];
    if (unitDiagonal) {
      x.data[i] = s;
    } else {
      const d = A.data[offset + i];
      if (d === 0) throw new Error(`Matrix.${who}: zero diagonal entry, matrix is singular.`);
      x.data[i] = s / d;
    }
  }
  return x;
}

/**
 * Solves `A * x = b` for `x`, treating `A` as upper triangular: only
 * entries on and above the diagonal are read, so this can be called
 * directly on the `U` factor from `lu()`.
 * @param A The (conceptually upper-triangular) coefficient matrix. Must be square.
 * @param b The right-hand side vector. Must have `b.size === A.rows`.
 * @param out Optional vector of size `A.rows` that receives the solution,
 *   avoiding an allocation. It may be `b` itself, which is then
 *   overwritten with the solution. If this function throws, the contents
 *   of `out` are undefined.
 * @returns The solution vector `x`: `out` if given, otherwise a new vector.
 * @throws {RangeError} If `A` is not square, `b.size !== A.rows`, or
 *   `out.size !== A.rows`.
 * @throws {Error} If a zero diagonal entry is encountered.
 */
export function solveUpper(A: Matrix, b: Vector, out?: Vector): Vector {
  return substituteUpper(A, b, out, 'solveUpper');
}

/** Implementation of `solveUpper()`, shared with `solveLU()` and `solveCholesky()`; `who` names the public method in errors. */
function substituteUpper(A: Matrix, b: Vector, out: Vector | undefined, who: string): Vector {
  assertSquare(A, who);
  if (b.size !== A.rows)
    throw new RangeError(
      `Matrix.${who}: shape mismatch: ${A.rows}x${A.cols} vs vector of size ${b.size}.`
    );
  if (out !== undefined) checkVectorOut(out, `Matrix.${who}`);
  if (out !== undefined && out.size !== A.rows)
    throw new RangeError(`Matrix.${who}: out has size ${out.size}, expected ${A.rows}.`);
  const n = A.rows;
  // Row i reads only x[i+1..n-1], which are already final, and b[i] before
  // writing x[i]: so `x` may alias `b`.
  const x = out ?? new Vector(n);
  for (let i = n - 1; i >= 0; i--) {
    const offset = A.flatIndex(i, 0);
    let s = b.data[i];
    for (let j = i + 1; j < n; j++) s -= A.data[offset + j] * x.data[j];
    const d = A.data[offset + i];
    if (d === 0) throw new Error(`Matrix.${who}: zero diagonal entry, matrix is singular.`);
    x.data[i] = s / d;
  }
  return x;
}

/**
 * Solves `A * x = b` for `x`, given the LU factorization of `A` as
 * returned by `lu()`: applies the row permutation to `b`, then forward
 * substitution against `L` and back substitution against `U`, reusing
 * `solveLower`/`solveUpper` rather than duplicating their loops. As with
 * `solve()` vs. `lu()`: if you need to solve against the same matrix with
 * several right-hand sides, call `lu()` once and reuse this instead of
 * refactoring each time.
 * @param decomposition The `{ L, U, perm }` factorization of the
 * coefficient matrix, as returned by `lu()`.
 * @param b The right-hand side vector. Must have `b.size === L.rows`.
 * @param out Optional vector of size `L.rows` that receives the solution,
 * avoiding an allocation. It must not be `b`. If this function throws,
 * the contents of `out` are undefined.
 * @returns The solution vector `x`: `out` if given, otherwise a new vector.
 * @throws {RangeError} If `b` or `out` does not match the size of the
 * factorization, or if `out` is `b`.
 * @throws {Error} If `U` has a zero diagonal entry.
 * @throws {TypeError} If `decomposition` is not an `LUDecomposition`.
 */
export function solveLU(decomposition: LUDecomposition, b: Vector, out?: Vector): Vector {
  checkRecord(
    decomposition,
    { matrices: ['L', 'U'], arrays: ['perm'] },
    'solveLU',
    'decomposition',
    LU_LABEL
  );
  const { L, U, perm } = decomposition;
  const n = L.rows;
  if (L.cols !== n || U.rows !== n || U.cols !== n || perm.length !== n) {
    throw new RangeError('Matrix.solveLU: inconsistent LU factorization shapes.');
  }
  if (b.size !== n)
    throw new RangeError(`Matrix.solveLU: shape mismatch: ${n}x${n} vs vector of size ${b.size}.`);
  if (out !== undefined) checkVectorOut(out, `Matrix.solveLU`);
  if (out !== undefined && out.size !== n)
    throw new RangeError(`Matrix.solveLU: out has size ${out.size}, expected ${n}.`);
  if (out !== undefined && out === b) throw new RangeError('Matrix.solveLU: out must not be b.');
  const x = out ?? new Vector(n);
  for (let i = 0; i < n; i++) x.data[i] = b.data[perm[i]];
  substituteLower(L, x, true, x, 'solveLU');
  return substituteUpper(U, x, x, 'solveLU');
}

/**
 * Solves the linear system `A * x = b` for `x`, via LU decomposition with
 * partial pivoting (`lu()`) followed by forward and back substitution
 * (`solveLU`). If you need to solve against the same matrix with several
 * right-hand sides, call `lu()` once yourself and reuse `solveLU`
 * instead of calling this repeatedly.
 * @param A The coefficient matrix. Must be square.
 * @param b The right-hand side vector. Must have `b.size === A.rows`.
 * @returns The solution vector `x` such that `A.mulVec(x)` is (up to
 *   floating-point error) equal to `b`.
 * @throws {RangeError} If `A` is not square, or `b.size !== A.rows`.
 * @throws {Error} If `A` is singular (no unique solution).
 * @throws {RangeError} If `A` has an infinite entry.
 */
export function solve(A: Matrix, b: Vector): Vector {
  assertSquare(A, 'solve');
  if (b.size !== A.rows)
    throw new RangeError(
      `Matrix.solve: shape mismatch: ${A.rows}x${A.cols} vs vector of size ${b.size}.`
    );
  const n = A.rows;
  // For a matrix with a NaN entry the factorization is all NaN, hence so is the solution.
  const decomposition = prepareLU(A, undefined, 'solve');
  // The factors are those of `A / sigma`, solved against `b / tau`; see `unscaleSolution`.
  const sigma = factorLU(A, decomposition, 'solve');
  const tau = safeScale(b.data);
  const { L, U, perm } = decomposition;
  const x = new Vector(n);
  for (let i = 0; i < n; i++) x.data[i] = b.data[perm[i]];
  if (tau !== 1) for (let i = 0; i < n; i++) x.data[i] /= tau;
  substituteLower(L, x, true, x, 'solve');
  substituteUpper(U, x, x, 'solve');
  unscaleSolution(x.data, tau, sigma);
  return x;
}

// -----------------------------------------------------------------
// Condition number estimation.
// -----------------------------------------------------------------

/**
 * Computes the exact 1-norm condition number of `A`, `‖A‖₁ · ‖A⁻¹‖₁`, via
 * `inverse()`. General-purpose (works for any square matrix), but O(n³) —
 * dominated by the explicit inverse. If `A` is triangular, `cond1Upper()`/
 * `cond1Lower()` compute a reliable O(n²) estimate instead, without ever
 * forming `A⁻¹`; prefer those when applicable.
 * @param A The matrix to evaluate. Must be square.
 * @returns The 1-norm condition number, or `Infinity` if `A` is (numerically) singular.
 * @throws {RangeError} If `A` is not square.
 * @throws {RangeError} If `A` has an infinite entry.
 */
export function cond1(A: Matrix): number {
  assertSquare(A, 'cond1');
  const extent = scanExtent(A, 'cond1');
  if (Number.isNaN(extent)) return NaN;
  // The condition number does not depend on the scale: work on the matrix in its safe range,
  // where the norms cannot overflow either.
  const sigma = safeScale(A.data, extent);
  const m = sigma === 1 ? A : scaledCopy(A, sigma);
  const inv = invertScaled(m, 1);
  return inv === null ? Infinity : m.norm1() * inv.norm1();
}

/**
 * The 1-norm (largest absolute column sum) of `T`, treating it as
 * triangular and honoring `unitDiagonal` exactly like `solveLower`/
 * `solveUpper` do: only the selected triangle is read, and if
 * `unitDiagonal` is `true` the actual stored diagonal is never read either
 * — it's treated as 1. (`Matrix.norm1()` can't be reused here for the
 * `unitDiagonal` case, since it always reads whatever is actually stored.)
 */
function normTriangular1(T: Matrix, lower: boolean, unitDiagonal: boolean): number {
  const n = T.rows;
  let m = 0;
  for (let j = 0; j < n; j++) {
    const iStart = lower ? j : 0;
    const iEnd = lower ? n - 1 : j;
    let colSum = 0;
    for (let i = iStart; i <= iEnd; i++) {
      colSum += i === j && unitDiagonal ? 1 : Math.abs(T.getUnchecked(i, j));
    }
    if (colSum > m) m = colSum;
  }
  return m;
}

/**
 * Shared O(n²) engine behind `cond1Upper()`/`cond1Lower()`: the classic
 * Cline–Moler–Stewart–Wilkinson (1979) condition estimator, as used by
 * LINPACK's `dtrco`/`dgeco` and described in Dennis & Schnabel, "Numerical
 * Methods for Unconstrained Optimization and Nonlinear Equations" (SIAM,
 * 1996), Algorithm A3.3.1. `lower` selects which triangle of `T` is
 * read/solved against; the two exported wrappers just fix that flag.
 *
 * The algorithm estimates `‖T⁻¹‖₁` (never forming `T⁻¹`) in two triangular
 * solves: first `Tᵀ y = e`, choosing each `±1` component of `e` on the fly
 * to provoke maximal growth in `y` (a heuristic search for the direction
 * `T` shrinks the most); then a plain solve `T z = y`. `‖T⁻¹‖₁` is then
 * `‖T‖₁` divided by the final scale factor accumulated while normalizing
 * `y`/`z` to unit 1-norm along the way (with intermittent rescaling to
 * avoid overflow) — see `dtrco`'s source (netlib.org/linpack/dtrco.f) for
 * the derivation; this is a direct 0-indexed transliteration of it.
 * @param T The triangular matrix (only the selected triangle is read). Must be square.
 * @param lower `true` to read/solve the lower triangle, `false` for the upper triangle.
 * @param unitDiagonal If `true`, the diagonal is assumed to be all 1s and is never read.
 * @returns The 1-norm condition number estimate, or `Infinity` if `T` has a zero 1-norm.
 */
function cond1Triangular(T: Matrix, lower: boolean, unitDiagonal: boolean): number {
  const n = T.rows;
  const tnorm = normTriangular1(T, lower, unitDiagonal);
  if (tnorm === 0) return Infinity;
  const diag = (k: number): number => (unitDiagonal ? 1 : T.getUnchecked(k, k));

  // Stage 1: adaptively solve T^T * y = e (right-looking / column-update
  // triangular solve, choosing e's sign at each step to promote growth).
  const z = new Float64Array(n);
  let ek = 1.0;
  for (let kk = 0; kk < n; kk++) {
    const k = lower ? n - 1 - kk : kk;
    const tkk = diag(k);

    if (z[k] !== 0) ek = z[k] > 0 ? -Math.abs(ek) : Math.abs(ek); // dsign(ek, -z[k])
    if (Math.abs(ek - z[k]) > Math.abs(tkk)) {
      const s = Math.abs(tkk) / Math.abs(ek - z[k]);
      for (let i = 0; i < n; i++) z[i] *= s;
      ek *= s;
    }
    let wk = ek - z[k];
    let wkm = -ek - z[k];
    let s = Math.abs(wk);
    let sm = Math.abs(wkm);
    if (tkk === 0) {
      wk = 1;
      wkm = 1;
    } else {
      wk /= tkk;
      wkm /= tkk;
    }

    if (kk !== n - 1) {
      const jStart = lower ? 0 : k + 1;
      const jEnd = lower ? k - 1 : n - 1;
      for (let j = jStart; j <= jEnd; j++) {
        const tkj = T.getUnchecked(k, j);
        sm += Math.abs(z[j] + wkm * tkj);
        z[j] += wk * tkj;
        s += Math.abs(z[j]);
      }
      if (s < sm) {
        const w = wkm - wk;
        wk = wkm;
        for (let j = jStart; j <= jEnd; j++) z[j] += w * T.getUnchecked(k, j);
      }
    }
    z[k] = wk;
  }

  // Normalize y (== z so far) to unit 1-norm.
  {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += Math.abs(z[i]);
    const s = 1 / sum;
    for (let i = 0; i < n; i++) z[i] *= s;
  }
  let ynorm = 1.0;

  // Stage 2: plain solve T * z = y, with intermittent rescaling to avoid overflow.
  for (let kk = 0; kk < n; kk++) {
    const k = lower ? kk : n - 1 - kk;
    const tkk = diag(k);

    if (Math.abs(z[k]) > Math.abs(tkk)) {
      const s = Math.abs(tkk) / Math.abs(z[k]);
      for (let i = 0; i < n; i++) z[i] *= s;
      ynorm *= s;
    }
    z[k] = tkk !== 0 ? z[k] / tkk : 1;

    const iStart = lower ? k + 1 : 0;
    const iEnd = lower ? n - 1 : k - 1;
    for (let i = iStart; i <= iEnd; i++) z[i] -= T.getUnchecked(i, k) * z[k];
  }

  // Normalize z to unit 1-norm, folding the scale factor into `ynorm`.
  {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += Math.abs(z[i]);
    const s = 1 / sum;
    ynorm *= s;
  }

  return tnorm / ynorm;
}

/**
 * Estimates the 1-norm condition number of `T`, treating it as upper
 * triangular (only entries on and above the diagonal are read, as with
 * `solveUpper`), in O(n²) without ever forming `T⁻¹` — see
 * `cond1Triangular`'s docstring for the algorithm. Reliable in practice,
 * though (like any O(n²) estimator) it is a heuristic, not an exact value:
 * pathological matrices exist for which it underestimates the true
 * condition number.
 * @param T The (conceptually upper-triangular) matrix to evaluate. Must be square.
 * @returns The 1-norm condition number estimate, or `Infinity` if `T` has a zero 1-norm.
 * @throws {RangeError} If `T` is not square.
 */
export function cond1Upper(T: Matrix): number {
  assertSquare(T, 'cond1Upper');
  return cond1Triangular(T, false, false);
}

/**
 * Estimates the 1-norm condition number of `T`, treating it as lower
 * triangular (only entries on and below the diagonal are read, as with
 * `solveLower`), in O(n²) without ever forming `T⁻¹` — see
 * `cond1Triangular`'s docstring for the algorithm. Reliable in practice,
 * though (like any O(n²) estimator) it is a heuristic, not an exact value:
 * pathological matrices exist for which it underestimates the true
 * condition number.
 * @param T The (conceptually lower-triangular) matrix to evaluate. Must be square.
 * @param unitDiagonal If `true`, the diagonal is assumed to be all 1s (as
 *   `lu()`'s `L` always is) and is never read.
 * @returns The 1-norm condition number estimate, or `Infinity` if `T` has a zero 1-norm.
 * @throws {RangeError} If `T` is not square.
 */
export function cond1Lower(T: Matrix, unitDiagonal = false): number {
  assertSquare(T, 'cond1Lower');
  return cond1Triangular(T, true, unitDiagonal);
}

// -----------------------------------------------------------------
// Cholesky decomposition: for symmetric positive-definite matrices.
// -----------------------------------------------------------------

/**
 * Computes the Cholesky factorization of `A`, via the Cholesky–Banachiewicz
 * algorithm: `A = L * L^T`, with `L` lower triangular and positive on the
 * diagonal. `A` must be symmetric positive definite.
 *
 * Only the lower triangle of `A` is ever read; the upper triangle is
 * ignored rather than checked against it — the same "just one triangle"
 * convention `solveLower`/`solveUpper` use for their input, and the same
 * convention LAPACK's `dpotrf` uses via its `UPLO` argument. If `A` isn't
 * actually symmetric, you silently get the factorization implied by its
 * lower triangle, not an error.
 *
 * There is no tolerance parameter, matching `lu()`'s LAPACK-aligned
 * convention: a diagonal entry only counts as failing if the running sum
 * is not strictly positive, exactly as `dpotrf` checks it. This means a
 * positive-*semidefinite* matrix (e.g. `A^T * A` for rank-deficient `A`)
 * that is only barely non-positive-definite due to rounding will still be
 * rejected here; there's no fuzzy fallback, by design.
 * @param A The matrix to factor. Must be square.
 * @returns The lower-triangular factor `L` such that `A = L * L^T`.
 * @throws {RangeError} If `A` is not square.
 * @throws {Error} If `A` is not positive definite (some leading principal
 * minor is not strictly positive).
 * @throws {RangeError} If the lower triangle of `A`, diagonal included, has
 *   an infinite entry.
 */
export function cholesky(A: Matrix): Matrix {
  assertSquare(A, 'cholesky');
  const n = A.rows;
  if (scanNonFinite(A, 'cholesky', true)) return nanMatrix(n, n);
  const L = new Matrix(n, n);
  for (let i = 0; i < n; i++) {
    const rowOffsetA = A.flatIndex(i, 0);
    const rowOffsetL = L.flatIndex(i, 0);
    for (let j = 0; j <= i; j++) {
      const colOffsetL = L.flatIndex(j, 0);
      let sum = A.data[rowOffsetA + j];
      for (let k = 0; k < j; k++) sum -= L.data[rowOffsetL + k] * L.data[colOffsetL + k];
      if (i === j) {
        if (sum <= 0)
          throw new NotPositiveDefiniteError(
            `Matrix.cholesky: matrix is not positive definite (leading minor of order ${i + 1} is not positive).`
          );
        L.data[rowOffsetL + j] = Math.sqrt(sum);
      } else {
        L.data[rowOffsetL + j] = sum / L.data[colOffsetL + j];
      }
    }
  }
  return L;
}

/**
 * Solves `A * x = b` for `x`, given the Cholesky factor `L` of `A` (i.e.
 * `A = L * L^T`, as returned by `cholesky()`), via forward substitution
 * against `L` followed by back substitution against `L^T` — reusing
 * `solveLower`/`solveUpper` rather than duplicating their loops. As with
 * `solve()` vs. `lu()`: if you need to solve against the same matrix with
 * several right-hand sides, call `cholesky()` once and reuse this instead
 * of refactoring each time.
 * @param L The lower-triangular Cholesky factor of the coefficient
 * matrix, as returned by `cholesky()`.
 * @param b The right-hand side vector. Must have `b.size === L.rows`.
 * @returns The solution vector `x` such that `L.matmul(L.transpose()).mulVec(x)`
 * is (up to floating-point error) equal to `b`.
 * @throws {RangeError} If `L` is not square, or `b.size !== L.rows`.
 * @throws {Error} If `L` has a zero diagonal entry.
 */
export function solveCholesky(L: Matrix, b: Vector): Vector {
  assertSquare(L, 'solveCholesky');
  if (b.size !== L.rows)
    throw new RangeError(
      `Matrix.solveCholesky: shape mismatch: ${L.rows}x${L.cols} vs vector of size ${b.size}.`
    );
  const x = substituteLower(L, b, false, undefined, 'solveCholesky');
  substituteLowerTransposed(L, x, 'solveCholesky');
  return x;
}

/**
 * Solves `Lᵀ * x = y` in place (`x` replaces `y`) for a lower-triangular `L`, that is back
 * substitution with the upper-triangular `Lᵀ`, without forming it: the entries of `Lᵀ` are read
 * down the columns of `L`. The operations, and their order, are those of `substituteUpper` applied
 * to `L.transpose()`, so the result is bit for bit the same, minus the `n²` temporary.
 * @param L Square matrix; only its lower triangle is read.
 * @param x On entry `y`, on exit the solution. `L.rows` entries.
 * @param who Name of the public method, for the error message.
 * @throws {Error} If `L` has a zero diagonal entry.
 */
function substituteLowerTransposed(L: Matrix, x: Vector, who: string): void {
  const n = L.rows;
  const l = L.data;
  const xd = x.data;
  for (let i = n - 1; i >= 0; i--) {
    let s = xd[i];
    for (let j = i + 1; j < n; j++) s -= l[L.flatIndex(j, i)] * xd[j];
    const d = l[L.flatIndex(i, i)];
    if (d === 0) throw new Error(`Matrix.${who}: zero diagonal entry, matrix is singular.`);
    xd[i] = s / d;
  }
}

// -----------------------------------------------------------------
// QR factorization and rank-1 updates.
// -----------------------------------------------------------------

// A sum of squares in [SUMSQ_MIN, SUMSQ_MAX] is accurate and cannot overflow when
// a Householder vector built from it (up to twice as long) is squared again.
// Outside of it, the squares may have underflowed to zero or to subnormals (below)
// or overflowed to `Infinity` (above), so the norm is recomputed on scaled data.
// The window is wide, so ordinary matrices never take the scaled path.
const SUMSQ_MIN = 1e-280;
// Below this magnitude `1 / x` is no longer guaranteed to be finite (and exact in scale).
const MIN_NORMAL_RECIPROCAL_GUARD = 2 ** -1000;
const SUMSQ_MAX = 1e300;

/**
 * A power of two close to the largest magnitude among the `count` entries
 * `data[offset + i * stride]`, to divide them by exactly so that they are of
 * order one. Used only on the rare scaled path.
 * @param data The storage.
 * @param offset Index of the first entry.
 * @param stride Distance between consecutive entries.
 * @param count Number of entries.
 * @returns The scale, or `0` if all entries are zero.
 */
function powerOfTwoScale(
  data: Float64Array,
  offset: number,
  stride: number,
  count: number
): number {
  let max = 0;
  for (let i = 0; i < count; i++) {
    const x = Math.abs(data[offset + i * stride]);
    if (x > max) max = x;
  }
  return max === 0 ? 0 : Math.pow(2, Math.floor(Math.log2(max)));
}

/**
 * Euclidean norm of the `count` entries `data[offset + i * stride]`, without
 * spurious overflow or underflow. Plain sum of squares when that is safe (so
 * ordinary inputs give the same bits as a naive loop), scaled otherwise.
 * @param data The storage.
 * @param offset Index of the first entry.
 * @param stride Distance between consecutive entries.
 * @param count Number of entries.
 * @returns The 2-norm.
 */
function norm2(data: Float64Array, offset: number, stride: number, count: number): number {
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const x = data[offset + i * stride];
    sum += x * x;
  }
  if (sum >= SUMSQ_MIN && sum <= SUMSQ_MAX) return Math.sqrt(sum);
  const scale = powerOfTwoScale(data, offset, stride, count);
  if (scale === 0) return 0;
  sum = 0;
  for (let i = 0; i < count; i++) {
    const x = data[offset + i * stride] / scale;
    sum += x * x;
  }
  return scale * Math.sqrt(sum);
}

/**
 * Raw Householder QR factorization: `A = Q * R`. Shared implementation
 * used both by the public `qr()` (called on the matrix directly) and
 * internally by `eigenvalues()` (called on small working submatrices
 * each shifted-QR iteration). Works for any shape, not just square.
 * @param A The matrix to factor. Not mutated.
 * @returns The `{ Q, R }` factorization, `Q` being `A.rows x A.rows`
 * and `R` being `A.rows x A.cols` with (up to floating-point cleanup)
 * zeros below the diagonal.
 */
function householderQR(A: Matrix): QRDecomposition {
  const m = A.rows;
  const n = A.cols;
  const R = A.copy();
  const Q = Matrix.identity(m);
  const v = new Float64Array(m);
  const kMax = Math.min(m - 1, n);

  for (let k = 0; k < kMax; k++) {
    // The unit reflector vector does not depend on the scale of the column, so it is built
    // from a copy of the column that is rescaled to order one if its sum of squares is not safe.
    let normXSq = 0;
    for (let i = k; i < m; i++) {
      const x = R.getUnchecked(i, k);
      v[i] = x;
      normXSq += x * x;
    }
    if (!(normXSq >= SUMSQ_MIN && normXSq <= SUMSQ_MAX)) {
      // Also taken for an all-zero column (scale 0), and for one whose squares underflowed.
      const scale = powerOfTwoScale(v, k, 1, m - k);
      if (scale === 0) continue;
      normXSq = 0;
      for (let i = k; i < m; i++) {
        v[i] /= scale;
        normXSq += v[i] * v[i];
      }
    }
    const normX = Math.sqrt(normXSq);

    const x0 = v[k];
    const alpha = x0 >= 0 ? -normX : normX;
    v[k] = x0 - alpha;
    let vnormSq = 0;
    for (let i = k; i < m; i++) vnormSq += v[i] * v[i];
    if (vnormSq === 0) continue;
    const vnorm = Math.sqrt(vnormSq);
    for (let i = k; i < m; i++) v[i] /= vnorm;

    // Apply the reflector I - 2vv^T to R on the left (columns k..n-1).
    for (let j = k; j < n; j++) {
      let dot = 0;
      for (let i = k; i < m; i++) dot += v[i] * R.getUnchecked(i, j);
      dot *= 2;
      if (dot === 0) continue;
      for (let i = k; i < m; i++) R.setUnchecked(i, j, R.getUnchecked(i, j) - dot * v[i]);
    }
    // Accumulate it into Q on the right: Q := Q * (I - 2vv^T).
    for (let i = 0; i < m; i++) {
      let dot = 0;
      for (let c = k; c < m; c++) dot += Q.getUnchecked(i, c) * v[c];
      dot *= 2;
      if (dot === 0) continue;
      for (let c = k; c < m; c++) Q.setUnchecked(i, c, Q.getUnchecked(i, c) - dot * v[c]);
    }
  }

  // Explicit cleanup: force exact zeros below the diagonal, matching
  // the guarantee numpy/LAPACK-based `qr()` wrappers provide (the
  // arithmetic above already drives these to ~0, up to rounding).
  for (let i = 1; i < m; i++) {
    for (let j = 0; j < Math.min(i, n); j++) R.setUnchecked(i, j, 0);
  }
  return { Q, R };
}

/**
 * Computes a Householder QR factorization of `A`: `A = Q * R`, with `Q`
 * orthogonal and `R` upper triangular (trapezoidal if `A.rows > A.cols`).
 * @param A The matrix to factor.
 * @returns The `{ Q, R }` factorization.
 * @throws {RangeError} If `A` has an infinite entry.
 */
export function qr(A: Matrix): QRDecomposition {
  if (scanNonFinite(A, 'qr')) return { Q: nanMatrix(A.rows, A.rows), R: nanMatrix(A.rows, A.cols) };
  return householderQR(A);
}

// -----------------------------------------------------------------
// Pivoted QR in compact storage.
// -----------------------------------------------------------------

/**
 * Computes a Householder QR factorization with column pivoting of `A`
 * (any shape), in compact storage: `A[:, perm] = Q * R`.
 *
 * Unlike `qr()`, the orthogonal factor is never formed: it is kept as
 * `min(rows, cols)` Householder reflectors below the diagonal of `QR`, so
 * memory and time are `O(rows * cols)` and `O(rows * cols^2)`, instead of
 * `O(rows^2)` for a tall matrix. At step `j`, the remaining column with the
 * largest (downdated) 2-norm is moved to position `j`, so the diagonal of
 * `R` has nonincreasing magnitude; its trailing entries reveal the numerical
 * rank. The storage follows LAPACK's `dgeqp3`, and the norm downdating
 * follows `dlaqp2` (with recomputation when cancellation makes the
 * downdated norm unreliable). Reflectors are applied row by row, which is
 * the cache-friendly order for the row-major layout.
 *
 * There is no tolerance parameter: a column that is already zero below the
 * diagonal simply yields a reflector with `tau = 0` (identity).
 * @param A The matrix to factor. Never modified, except when it is `out.QR`
 * (see `out`).
 * @param out Optional storage to reuse: a factorization whose `QR` is
 * `rows x cols`, whose `tau` has `min(rows, cols)` entries and whose `perm`
 * has `cols` entries, as returned by an earlier call for a matrix of the
 * same shape. Overwritten and returned. `A` may be `out.QR` (factored in
 * place). If this function throws, the contents of `out` are undefined.
 * @returns The `{ QR, tau, perm }` factorization: `out` if given, otherwise
 * a new object.
 * @throws {RangeError} If `out` does not match the shape of `A`.
 * @throws {RangeError} If `A` has an infinite entry.
 * @throws {TypeError} If `out` is given but is not a `QRPivotDecomposition`.
 */
export function qrPivot(A: Matrix, out?: QRPivotDecomposition): QRPivotDecomposition {
  const m = A.rows;
  const n = A.cols;
  const k = Math.min(m, n);
  if (out !== undefined) {
    checkRecord(
      out,
      { matrices: ['QR'], vectors: ['tau'], arrays: ['perm'] },
      'qrPivot',
      'out',
      QR_PIVOT_LABEL
    );
  }
  const result = out ?? { QR: new Matrix(m, n), tau: new Vector(k), perm: new Array<number>(n) };
  const { QR, tau, perm } = result;
  if (QR.rows !== m || QR.cols !== n || tau.size !== k || perm.length !== n) {
    throw new RangeError(
      `Matrix.qrPivot: out must hold a ${m}x${n} QR matrix, ${k} tau values and a permutation of length ${n}.`
    );
  }

  const a = QR.data;
  if (scanNonFinite(A, 'qrPivot')) {
    a.fill(NaN);
    tau.data.fill(NaN);
    for (let j = 0; j < n; j++) perm[j] = j;
    return result;
  }
  if (A !== QR) a.set(A.data);

  // vn1: current (downdated) partial column norms; vn2: norms at the last
  // exact computation; w: work row for applying a reflector.
  const vn1 = new Float64Array(n);
  const vn2 = new Float64Array(n);
  const w = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    vn1[j] = norm2(a, j, n, m);
    vn2[j] = vn1[j];
    perm[j] = j;
  }
  const tol3z = Math.sqrt(Number.EPSILON);

  for (let j = 0; j < k; j++) {
    // Bring the remaining column of largest norm into position j.
    let p = j;
    for (let c = j + 1; c < n; c++) if (vn1[c] > vn1[p]) p = c;
    if (p !== j) {
      for (let i = 0; i < m; i++) {
        const t = a[i * n + j];
        a[i * n + j] = a[i * n + p];
        a[i * n + p] = t;
      }
      [perm[j], perm[p]] = [perm[p], perm[j]];
      vn1[p] = vn1[j];
      vn2[p] = vn2[j];
    }

    // Householder reflector that maps column j (rows j..m-1) to beta*e_j
    // (LAPACK `dlarfg`).
    const alpha = a[j * n + j];
    const xnorm = norm2(a, (j + 1) * n + j, n, m - j - 1);
    let tj = 0;
    if (xnorm !== 0) {
      const beta = alpha >= 0 ? -Math.hypot(alpha, xnorm) : Math.hypot(alpha, xnorm);
      tj = (beta - alpha) / beta;
      const denom = alpha - beta;
      if (Math.abs(denom) >= MIN_NORMAL_RECIPROCAL_GUARD) {
        const scale = 1 / denom;
        for (let i = j + 1; i < m; i++) a[i * n + j] *= scale;
      } else {
        // For a (sub)normal-range column the reciprocal would overflow: divide instead.
        for (let i = j + 1; i < m; i++) a[i * n + j] /= denom;
      }
      a[j * n + j] = beta;
    }
    tau.data[j] = tj;

    if (j + 1 < n) {
      if (tj !== 0) {
        // Apply H_j to columns j+1..n-1: with v = [1; a[j+1.., j]],
        // w^T = v^T A, then A -= tau * v * w^T (row-wise sweeps).
        for (let c = j + 1; c < n; c++) w[c] = a[j * n + c];
        for (let i = j + 1; i < m; i++) {
          const vi = a[i * n + j];
          if (vi !== 0) {
            const off = i * n;
            for (let c = j + 1; c < n; c++) w[c] += vi * a[off + c];
          }
        }
        for (let c = j + 1; c < n; c++) {
          w[c] *= tj;
          a[j * n + c] -= w[c];
        }
        for (let i = j + 1; i < m; i++) {
          const vi = a[i * n + j];
          if (vi !== 0) {
            const off = i * n;
            for (let c = j + 1; c < n; c++) a[off + c] -= vi * w[c];
          }
        }
      }

      // Downdate the partial column norms (LAPACK `dlaqp2`).
      for (let c = j + 1; c < n; c++) {
        if (vn1[c] === 0) continue;
        const r = Math.abs(a[j * n + c]) / vn1[c];
        const temp = Math.max(0, 1 - r * r);
        const ratio = vn1[c] / vn2[c];
        if (temp * ratio * ratio <= tol3z) {
          vn1[c] = norm2(a, (j + 1) * n + c, n, m - j - 1);
          vn2[c] = vn1[c];
        } else {
          vn1[c] *= Math.sqrt(temp);
        }
      }
    }
  }
  return result;
}

/**
 * Computes `Q^T * b` for the orthogonal factor `Q` of a pivoted QR
 * factorization, without forming `Q`: the `k = min(rows, cols)` Householder
 * reflectors are applied to `b` in order, in `O(rows * k)` operations.
 * @param dec A factorization, as returned by `qrPivot()`.
 * @param b The vector to transform. Must have `b.size === dec.QR.rows`.
 * @param out Optional vector of size `dec.QR.rows` that receives the result,
 * avoiding an allocation. It may be `b` itself, which is then overwritten.
 * @returns `Q^T * b` (full length `rows`): `out` if given, otherwise a new
 * vector. Its first `k` entries are the components along the columns of the
 * thin `Q`; for a tall matrix the remaining ones hold the part of `b`
 * orthogonal to the range of `A`, whose norm is the least-squares residual.
 * @throws {RangeError} If `b` or `out` does not match the factorization.
 * @throws {TypeError} If `dec` is not a `QRPivotDecomposition`.
 */
export function qrPivotMulQt(dec: QRPivotDecomposition, b: Vector, out?: Vector): Vector {
  checkRecord(
    dec,
    { matrices: ['QR'], vectors: ['tau'], arrays: ['perm'] },
    'qrPivotMulQt',
    'decomposition',
    QR_PIVOT_LABEL
  );
  const { QR, tau } = dec;
  const m = QR.rows;
  const n = QR.cols;
  if (b.size !== m)
    throw new RangeError(
      `Matrix.qrPivotMulQt: shape mismatch: ${m}x${n} vs vector of size ${b.size}.`
    );
  if (out !== undefined) checkVectorOut(out, `Matrix.qrPivotMulQt`);
  if (out !== undefined && out.size !== m)
    throw new RangeError(`Matrix.qrPivotMulQt: out has size ${out.size}, expected ${m}.`);
  const y = out ?? new Vector(m);
  if (y !== b) y.data.set(b.data);
  const d = y.data;
  const a = QR.data;
  const k = tau.size;
  for (let j = 0; j < k; j++) {
    const tj = tau.data[j];
    if (tj === 0) continue;
    let s = d[j];
    for (let i = j + 1; i < m; i++) s += a[i * n + j] * d[i];
    s *= tj;
    d[j] -= s;
    for (let i = j + 1; i < m; i++) d[i] -= a[i * n + j] * s;
  }
  return y;
}

/**
 * Forms the thin orthogonal factor `Q` (`rows x k`, `k = min(rows, cols)`) of
 * a pivoted QR factorization, so that `A[:, perm] = Q * R` with the `R` from
 * `qrPivotR()`. Mainly useful for verification and for callers that really
 * need `Q` explicitly; solvers should prefer `qrPivotMulQt()`.
 * @param dec A factorization, as returned by `qrPivot()`.
 * @returns A new `rows x k` matrix with orthonormal columns.
 * @throws {TypeError} If `dec` is not a `QRPivotDecomposition`.
 */
export function qrPivotQ(dec: QRPivotDecomposition): Matrix {
  checkRecord(
    dec,
    { matrices: ['QR'], vectors: ['tau'], arrays: ['perm'] },
    'qrPivotQ',
    'decomposition',
    QR_PIVOT_LABEL
  );
  const { QR, tau } = dec;
  const m = QR.rows;
  const n = QR.cols;
  const k = tau.size;
  const Q = new Matrix(m, k);
  const q = Q.data;
  for (let j = 0; j < k; j++) q[j * k + j] = 1;
  const a = QR.data;
  // Q = H_0 * H_1 * ... * H_{k-1} * [I_k; 0], applied from the last reflector.
  // Columns c < j are still zero in rows >= j at this point, so only c >= j matter.
  const w = new Float64Array(k);
  for (let j = k - 1; j >= 0; j--) {
    const tj = tau.data[j];
    if (tj === 0) continue;
    for (let c = j; c < k; c++) w[c] = q[j * k + c];
    for (let i = j + 1; i < m; i++) {
      const vi = a[i * n + j];
      if (vi !== 0) for (let c = j; c < k; c++) w[c] += vi * q[i * k + c];
    }
    for (let c = j; c < k; c++) {
      w[c] *= tj;
      q[j * k + c] -= w[c];
    }
    for (let i = j + 1; i < m; i++) {
      const vi = a[i * n + j];
      if (vi !== 0) for (let c = j; c < k; c++) q[i * k + c] -= vi * w[c];
    }
  }
  return Q;
}

/**
 * Extracts the upper-trapezoidal factor `R` (`k x cols`, `k = min(rows,
 * cols)`) of a pivoted QR factorization, with exact zeros below the
 * diagonal. Its diagonal has nonincreasing magnitude.
 * @param dec A factorization, as returned by `qrPivot()`.
 * @returns A new `k x cols` matrix.
 * @throws {TypeError} If `dec` is not a `QRPivotDecomposition`.
 */
export function qrPivotR(dec: QRPivotDecomposition): Matrix {
  checkRecord(
    dec,
    { matrices: ['QR'], vectors: ['tau'], arrays: ['perm'] },
    'qrPivotR',
    'decomposition',
    QR_PIVOT_LABEL
  );
  const { QR, tau } = dec;
  const n = QR.cols;
  const k = tau.size;
  const R = new Matrix(k, n);
  for (let i = 0; i < k; i++) {
    for (let j = i; j < n; j++) R.data[i * n + j] = QR.data[i * n + j];
  }
  return R;
}

/**
 * Computes the stable Givens rotation `{ c, s }` (`c*c + s*s === 1`) that
 * zeros the second component when applied to the pair `[a, b]`: `[c*a +
 * s*b, -s*a + c*b] === [r, 0]`. The classic `drotg`-style formula (Golub
 * & Van Loan, *Matrix Computations*, Algorithm 5.1.3): it divides by
 * whichever of `a`/`b` is larger in magnitude rather than ever
 * squaring-then-rooting the larger one directly, so it doesn't overflow
 * for large inputs the way a naive `hypot`-then-divide computation could.
 * @param a First component.
 * @param b Second component — the one the rotation zeros.
 * @returns The rotation coefficients.
 */
function givens(a: number, b: number): { c: number; s: number } {
  if (b === 0) return { c: 1, s: 0 };
  if (a === 0) return { c: 0, s: 1 };
  if (Math.abs(a) > Math.abs(b)) {
    const t = b / a;
    const u = Math.sign(a) * Math.sqrt(1 + t * t);
    const c = 1 / u;
    return { c, s: c * t };
  } else {
    const t = a / b;
    const u = Math.sign(b) * Math.sqrt(1 + t * t);
    const s = 1 / u;
    return { c: s * t, s };
  }
}

/**
 * Left-multiplies `M` in place by a Givens rotation acting on rows `i`/`j`,
 * across columns `[colStart, colEnd)`: the pair `(row_i, row_j)` becomes
 * `(c*row_i + s*row_j, -s*row_i + c*row_j)`. Shared by both sweeps of
 * `qrUpdateSelf`, which use it to chase a Hessenberg bulge up and then
 * back down through `R`.
 * @param M The matrix to rotate, mutated in place.
 * @param i First row index.
 * @param j Second row index — the one a `givens(a, b)` pair computed from
 * `(M[i][col], M[j][col])` would zero.
 * @param c Rotation cosine.
 * @param s Rotation sine.
 * @param colStart First column to touch, inclusive.
 * @param colEnd Last column to touch, exclusive.
 */
function applyGivensRows(
  M: Matrix,
  i: number,
  j: number,
  c: number,
  s: number,
  colStart: number,
  colEnd: number
): void {
  for (let col = colStart; col < colEnd; col++) {
    const a = M.getUnchecked(i, col);
    const b = M.getUnchecked(j, col);
    M.setUnchecked(i, col, c * a + s * b);
    M.setUnchecked(j, col, -s * a + c * b);
  }
}

/**
 * Right-multiplies `M` in place by the same Givens rotation
 * `applyGivensRows` would apply on the left, but acting on columns
 * `i`/`j` instead of rows: `(col_i, col_j)` becomes `(c*col_i + s*col_j,
 * -s*col_i + c*col_j)`. Used to accumulate each rotation from
 * `qrUpdateSelf`'s two sweeps into `Q`, the same way `householderQR`
 * accumulates its reflectors into `Q` via right-multiplication.
 * @param M The matrix to rotate, mutated in place.
 * @param i First column index.
 * @param j Second column index.
 * @param c Rotation cosine.
 * @param s Rotation sine.
 */
function applyGivensCols(M: Matrix, i: number, j: number, c: number, s: number): void {
  for (let row = 0; row < M.rows; row++) {
    const a = M.getUnchecked(row, i);
    const b = M.getUnchecked(row, j);
    M.setUnchecked(row, i, c * a + s * b);
    M.setUnchecked(row, j, -s * a + c * b);
  }
}

/**
 * Updates a QR decomposition **in place** for the rank-1 modification `A'
 * = A + u * v^T`, without refactoring `A'` from scratch —
 * TypeScript/JS analogue of `scipy.linalg.qr_update`.
 *
 * Algorithm (Gill, Golub, Murray & Saunders 1974; written up as Algorithm
 * 12.5.1 in Golub & Van Loan's *Matrix Computations*; the same approach
 * underlies LINPACK's `dchud`/`dqrup` and, ultimately,
 * `scipy.linalg.qr_update` — the standard, most-used way to do this,
 * because unlike a fresh `qr()` it doesn't cost an extra factor of
 * `min(m, n)` in the flop count):
 *
 * 1. Since `A = Q * R`, `A' = Q * (R + w * v^T)` where `w = Q^T * u`.
 * 2. A sweep of Givens rotations, applied to adjacent rows from the
 *    bottom up, collapses `w` to a multiple of `e_1` — and, applied to
 *    the same row pairs of `R`, simultaneously turns `R` into upper
 *    Hessenberg form (one nonzero sub-diagonal).
 * 3. The now-scalar leftover from `w` is folded into `R`'s first row as
 *    `+= w[0] * v^T`, which doesn't disturb the Hessenberg shape.
 * 4. A second sweep of Givens rotations, applied top-down, chases the
 *    sub-diagonal bulge off the bottom, restoring upper-triangular form.
 *
 * Both sweeps are accumulated into `Q` via right-multiplication (the same
 * trick `householderQR` uses for its reflectors), so `Q * R` keeps
 * equaling `A'` throughout. Total cost is `O(m*(m+n))` (the `m x m` `Q` is updated too), versus
 * `O(m*n*min(m,n))` for `A.add(u.outer(v)).qr()` from scratch — worth it
 * whenever updates are applied repeatedly, e.g. recursive least squares,
 * online/Kalman-filter-style estimation, or a quasi-Newton solver
 * refactoring its Jacobian after every step.
 *
 * For a rank-`k` update, call this `k` times in a loop, once per column
 * of `U`/`V` — the same strategy LINPACK's rank-`k` routines use
 * internally, since a rank-`k` update is just `k` rank-1 updates applied
 * in sequence.
 * @param qrDecomp An existing `{ Q, R }` factorization, as returned by
 * `qr()` (or a previous `qrUpdateSelf`/`qrUpdate` call) — `Q` must be
 * square (`m x m`) and `R` must be `m x n`. **Both `Q` and `R` are
 * mutated in place**; pass `qr()`'s freshly-created result (or your own
 * copies) if you need to keep the pre-update factorization around.
 * @param u The rank-1 update's left vector. Must have `u.size === qrDecomp.Q.rows`.
 * @param v The rank-1 update's right vector. Must have `v.size === qrDecomp.R.cols`.
 * @returns `qrDecomp` itself, mutated in place, for chaining.
 * @throws {RangeError} If `Q` isn't square, or `Q`/`R`/`u`/`v`'s shapes
 * are inconsistent with each other.
 * @throws {TypeError} If `qrDecomp` is not a `QRDecomposition`.
 */
export function qrUpdateSelf(qrDecomp: QRDecomposition, u: Vector, v: Vector): QRDecomposition {
  checkRecord(qrDecomp, { matrices: ['Q', 'R'] }, 'qrUpdateSelf', 'qr', QR_LABEL);
  const { Q, R } = qrDecomp;
  const m = Q.rows;
  const n = R.cols;
  if (Q.rows !== Q.cols)
    throw new RangeError(`Matrix.qrUpdateSelf: Q must be square, got ${Q.rows}x${Q.cols}.`);
  if (R.rows !== m)
    throw new RangeError(
      `Matrix.qrUpdateSelf: shape mismatch: Q is ${m}x${m} but R has ${R.rows} rows.`
    );
  if (u.size !== m)
    throw new RangeError(`Matrix.qrUpdateSelf: u must have size ${m} (Q.rows), got ${u.size}.`);
  if (v.size !== n)
    throw new RangeError(`Matrix.qrUpdateSelf: v must have size ${n} (R.cols), got ${v.size}.`);

  // w = Q^T * u
  const w = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let sum = 0;
    for (let k = 0; k < m; k++) sum += Q.getUnchecked(k, i) * u.data[k];
    w[i] = sum;
  }

  // Phase 1: sweep bottom-to-top, collapsing w to w[0]*e_1 while
  // simultaneously reducing R to upper Hessenberg form.
  for (let k = m - 1; k >= 1; k--) {
    if (w[k] === 0) continue;
    const { c, s } = givens(w[k - 1], w[k]);
    const a = w[k - 1],
      b = w[k];
    w[k - 1] = c * a + s * b;
    w[k] = -s * a + c * b;
    applyGivensRows(R, k - 1, k, c, s, 0, n);
    applyGivensCols(Q, k - 1, k, c, s);
  }

  // Fold the (now scalar) update into R's first row.
  const tau = w[0];
  if (tau !== 0) {
    for (let j = 0; j < n; j++) R.setUnchecked(0, j, R.getUnchecked(0, j) + tau * v.data[j]);
  }

  // Phase 2: sweep top-to-bottom, eliminating the sub-diagonal bulge
  // introduced above and restoring upper-triangular form.
  const kMax = Math.min(m - 1, n);
  for (let k = 0; k < kMax; k++) {
    const sub = R.getUnchecked(k + 1, k);
    if (sub === 0) continue;
    const { c, s } = givens(R.getUnchecked(k, k), sub);
    applyGivensRows(R, k, k + 1, c, s, k, n);
    applyGivensCols(Q, k, k + 1, c, s);
  }

  // Explicit cleanup: force exact zeros below the diagonal, the same
  // guarantee `householderQR` provides (see its own cleanup pass).
  for (let i = 1; i < m; i++) {
    for (let j = 0; j < Math.min(i, n); j++) R.setUnchecked(i, j, 0);
  }
  return qrDecomp;
}

/**
 * Non-mutating counterpart to `qrUpdateSelf`: copies `Q` and `R` first,
 * so the factorization passed in is left untouched.
 * @param qrDecomp An existing `{ Q, R }` factorization, as returned by `qr()`.
 * @param u The rank-1 update's left vector. Must have `u.size === qrDecomp.Q.rows`.
 * @param v The rank-1 update's right vector. Must have `v.size === qrDecomp.R.cols`.
 * @returns A new `{ Q, R }` factorization such that `Q * R` equals (up to
 * floating-point error) `qrDecomp.Q.matmul(qrDecomp.R)`'s value plus the
 * outer product of `u` and `v`.
 * @throws {RangeError} Same conditions as `qrUpdateSelf`.
 * @throws {TypeError} If `qrDecomp` is not a `QRDecomposition`.
 */
export function qrUpdate(qrDecomp: QRDecomposition, u: Vector, v: Vector): QRDecomposition {
  checkRecord(qrDecomp, { matrices: ['Q', 'R'] }, 'qrUpdate', 'qr', QR_LABEL);
  return qrUpdateSelf({ Q: qrDecomp.Q.copy(), R: qrDecomp.R.copy() }, u, v);
}

// -----------------------------------------------------------------
// Eigenvalues and eigenvectors, via Hessenberg reduction + shifted-QR
// (Francis double-shift) iteration to real Schur form.
// -----------------------------------------------------------------

/**
 * Applies an orthogonal similarity transform confined to rows/columns
 * `[lo, hi]`, but correctly to the *whole* matrix: `H := Qfull^T * H *
 * Qfull` where `Qfull` is the identity everywhere except the `[lo, hi] x
 * [lo, hi]` block, which is `Qlocal`. Concretely this means
 * left-multiplying rows `[lo, hi]` (across every column) by `Qlocal^T`,
 * then right-multiplying columns `[lo, hi]` (across every row) by
 * `Qlocal` — touching the coupling entries outside the block, not just
 * the block itself. If `Q` is supplied, the same right-multiplication is
 * applied to its columns `[lo, hi]`, so it keeps accumulating the overall
 * change of basis.
 *
 * Shared by every step of `schurForm()`'s QR iteration and by its final
 * real-2x2-block cleanup pass — both are exactly this operation, just
 * with a different (locally-derived) `Qlocal`.
 */
function applySimilarity(
  H: Matrix,
  Q: Matrix | null,
  lo: number,
  hi: number,
  Qlocal: Matrix
): void {
  const n = H.rows;
  const k = hi - lo + 1;

  // H[lo:hi+1, :] := Qlocal^T * H[lo:hi+1, :]
  const rowBuf = new Float64Array(k * n);
  for (let i = 0; i < k; i++)
    for (let j = 0; j < n; j++) rowBuf[i * n + j] = H.getUnchecked(lo + i, j);
  for (let i = 0; i < k; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let m = 0; m < k; m++) sum += Qlocal.getUnchecked(m, i) * rowBuf[m * n + j];
      H.setUnchecked(lo + i, j, sum);
    }
  }

  // H[:, lo:hi+1] := H[:, lo:hi+1] * Qlocal
  const colBuf = new Float64Array(n * k);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < k; j++) colBuf[i * k + j] = H.getUnchecked(i, lo + j);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < k; j++) {
      let sum = 0;
      for (let m = 0; m < k; m++) sum += colBuf[i * k + m] * Qlocal.getUnchecked(m, j);
      H.setUnchecked(i, lo + j, sum);
    }
  }

  if (Q) {
    const qBuf = new Float64Array(n * k);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < k; j++) qBuf[i * k + j] = Q.getUnchecked(i, lo + j);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < k; j++) {
        let sum = 0;
        for (let m = 0; m < k; m++) sum += qBuf[i * k + m] * Qlocal.getUnchecked(m, j);
        Q.setUnchecked(i, lo + j, sum);
      }
    }
  }
}

/**
 * Reduces a copy of `A` (square) to upper Hessenberg form via orthogonal
 * similarity transforms (Householder reflectors applied on both sides),
 * preserving eigenvalues. Used internally by `schurForm()` as a
 * preprocessing step: it collapses each QR iteration from O(n^3) to
 * O(n^2) and gives shifted QR its usual fast convergence behavior. Not
 * exposed publicly since a Hessenberg-form result isn't useful on its own
 * without the rest of the eigenvalue pipeline.
 * @param A The matrix to reduce. Not mutated.
 * @param accumulateQ If true, also builds and returns the orthogonal
 * matrix `Q` such that `H = Q^T * A * Q` (needed by `eig()`, which has to
 * map eigenvectors back out of the Hessenberg/Schur basis; not needed by
 * `eigenvalues()`, so it's skipped there to avoid the extra O(n^3) of
 * accumulation work).
 * @returns `H`, upper Hessenberg (zero below the subdiagonal) and similar
 * to `A`; and `Q` (or `null` if not requested).
 */
function hessenberg(A: Matrix, accumulateQ = false): { H: Matrix; Q: Matrix | null } {
  const n = A.rows;
  const H = A.copy();
  const Q = accumulateQ ? Matrix.identity(n) : null;
  if (n < 3) return { H, Q };
  const v = new Float64Array(n);

  for (let k = 0; k < n - 2; k++) {
    let normX = 0;
    for (let i = k + 1; i < n; i++) {
      const x = H.getUnchecked(i, k);
      normX += x * x;
    }
    normX = Math.sqrt(normX);
    if (normX === 0) continue;

    const x0 = H.getUnchecked(k + 1, k);
    const alpha = x0 >= 0 ? -normX : normX;
    let vnormSq = 0;
    for (let i = k + 1; i < n; i++) {
      const val = i === k + 1 ? x0 - alpha : H.getUnchecked(i, k);
      v[i] = val;
      vnormSq += val * val;
    }
    if (vnormSq === 0) continue;
    const vnorm = Math.sqrt(vnormSq);
    for (let i = k + 1; i < n; i++) v[i] /= vnorm;

    // Left multiply: H[k+1:, :] -= 2 v (v^T H[k+1:, :]).
    for (let j = 0; j < n; j++) {
      let dot = 0;
      for (let i = k + 1; i < n; i++) dot += v[i] * H.getUnchecked(i, j);
      dot *= 2;
      if (dot === 0) continue;
      for (let i = k + 1; i < n; i++) H.setUnchecked(i, j, H.getUnchecked(i, j) - dot * v[i]);
    }
    // Right multiply (completes the similarity transform):
    // H[:, k+1:] -= 2 (H[:, k+1:] v) v^T.
    for (let i = 0; i < n; i++) {
      let dot = 0;
      for (let j = k + 1; j < n; j++) dot += H.getUnchecked(i, j) * v[j];
      dot *= 2;
      if (dot === 0) continue;
      for (let j = k + 1; j < n; j++) H.setUnchecked(i, j, H.getUnchecked(i, j) - dot * v[j]);
    }
    // Accumulate: Q := Q * Hk (same reflector, right-applied).
    if (Q) {
      for (let i = 0; i < n; i++) {
        let dot = 0;
        for (let j = k + 1; j < n; j++) dot += Q.getUnchecked(i, j) * v[j];
        dot *= 2;
        if (dot === 0) continue;
        for (let j = k + 1; j < n; j++) Q.setUnchecked(i, j, Q.getUnchecked(i, j) - dot * v[j]);
      }
    }
  }

  // Explicit cleanup: force exact zeros below the subdiagonal.
  for (let i = 2; i < n; i++) {
    for (let j = 0; j < i - 1; j++) H.setUnchecked(i, j, 0);
  }
  return { H, Q };
}

/**
 * Solves the characteristic equation of a 2x2 block `[[a, b], [c, d]]`
 * directly, in closed form. Used by `schurForm()` to finish off a
 * trailing 2x2 block once the active submatrix has shrunk that far —
 * shifted QR alone never fully deflates a block whose eigenvalues are a
 * complex-conjugate pair, so those are extracted this way instead of by
 * further iteration.
 * @returns The two eigenvalues. If the discriminant is negative, a
 * complex-conjugate pair with the positive-imaginary-part root first;
 * otherwise two reals, larger root first.
 */
function solve2x2Eigs(a: number, b: number, c: number, d: number): [Eigenvalue, Eigenvalue] {
  const tr = a + d;
  const det = a * d - b * c;
  const disc = tr * tr - 4 * det;
  if (disc >= 0) {
    const s = Math.sqrt(disc);
    return [
      { re: (tr + s) / 2, im: 0 },
      { re: (tr - s) / 2, im: 0 }
    ];
  }
  const s = Math.sqrt(-disc);
  return [
    { re: tr / 2, im: s / 2 },
    { re: tr / 2, im: -s / 2 }
  ];
}

/** Complex multiplication, as a `[re, im]` pair. */
function cmul(aRe: number, aIm: number, bRe: number, bIm: number): [number, number] {
  return [aRe * bRe - aIm * bIm, aRe * bIm + aIm * bRe];
}

/**
 * Complex division `a / b`, as a `[re, im]` pair. If `|b|` is smaller
 * than `floor`, `b` is treated as `floor` (real) instead of dividing by
 * (near-)zero — guards the eigenvector back-substitution below against
 * (near-)repeated eigenvalues, the same role LAPACK's dtrevc
 * safe-minimum plays.
 */
function cdiv(aRe: number, aIm: number, bRe: number, bIm: number, floor: number): [number, number] {
  let dRe = bRe,
    dIm = bIm;
  if (dRe * dRe + dIm * dIm < floor * floor) {
    dRe = floor;
    dIm = 0;
  }
  const dMagSq = dRe * dRe + dIm * dIm;
  return [(aRe * dRe + aIm * dIm) / dMagSq, (aIm * dRe - aRe * dIm) / dMagSq];
}

/**
 * Back-substitutes for the rows *above* an already-seeded eigenvector
 * block, mutating `yRe`/`yIm` in place. `T` is only *quasi*-upper
 * triangular (a 2x2 complex-conjugate block has a nonzero subdiagonal
 * entry within itself), so this can't just solve one row at a time for
 * every row above the target block: whenever it reaches an earlier block
 * that is itself a 2x2 (i.e. some *other* eigenvalue of `T` also happens
 * to be complex), that block's two rows are coupled and have to be
 * solved as one 2x2 complex linear system rather than two independent
 * rows. Every other row is an ordinary 1x1 solve.
 * @param blocks The full, `lo`-ascending block list from `schurForm()`.
 * @param blockIdx Index of the target (already-seeded) block within
 * `blocks`; only earlier entries (smaller index, smaller `lo`) are
 * processed.
 * @param hiTarget The target block's `hi` — the upper bound (inclusive)
 * of every summation below, since `y` is zero past it by construction.
 */
function backSubstitute(
  T: Matrix,
  blocks: [number, number][],
  blockIdx: number,
  hiTarget: number,
  lambdaRe: number,
  lambdaIm: number,
  yRe: Float64Array,
  yIm: Float64Array,
  floor: number,
  detFloor: number
): void {
  for (let bi = blockIdx - 1; bi >= 0; bi--) {
    const [p, q] = blocks[bi];

    if (p === q) {
      let sumRe = 0,
        sumIm = 0;
      for (let j = p + 1; j <= hiTarget; j++) {
        sumRe += T.getUnchecked(p, j) * yRe[j];
        sumIm += T.getUnchecked(p, j) * yIm[j];
      }
      const dRe = T.getUnchecked(p, p) - lambdaRe,
        dIm = -lambdaIm;
      const [yr, yi] = cdiv(-sumRe, -sumIm, dRe, dIm, floor);
      yRe[p] = yr;
      yIm[p] = yi;
      continue;
    }

    // Coupled 2x2 solve for rows p and q = p+1:
    //   [ (T[p,p]-lambda)   T[p,q]           ] [y_p]   [rhs_p]
    //   [ T[q,p]            (T[q,q]-lambda)  ] [y_q] = [rhs_q]
    let rpRe = 0,
      rpIm = 0,
      rqRe = 0,
      rqIm = 0;
    for (let j = q + 1; j <= hiTarget; j++) {
      rpRe -= T.getUnchecked(p, j) * yRe[j];
      rpIm -= T.getUnchecked(p, j) * yIm[j];
      rqRe -= T.getUnchecked(q, j) * yRe[j];
      rqIm -= T.getUnchecked(q, j) * yIm[j];
    }
    const m00Re = T.getUnchecked(p, p) - lambdaRe,
      m00Im = -lambdaIm;
    const m01Re = T.getUnchecked(p, q);
    const m10Re = T.getUnchecked(q, p);
    const m11Re = T.getUnchecked(q, q) - lambdaRe,
      m11Im = -lambdaIm;

    const [detARe, detAIm] = cmul(m00Re, m00Im, m11Re, m11Im);
    const [detBRe, detBIm] = cmul(m01Re, 0, m10Re, 0);
    const detRe = detARe - detBRe,
      detIm = detAIm - detBIm;

    const [numPARe, numPAIm] = cmul(rpRe, rpIm, m11Re, m11Im);
    const [numPBRe, numPBIm] = cmul(m01Re, 0, rqRe, rqIm);
    const [ypRe, ypIm] = cdiv(numPARe - numPBRe, numPAIm - numPBIm, detRe, detIm, detFloor);

    const [numQARe, numQAIm] = cmul(m00Re, m00Im, rqRe, rqIm);
    const [numQBRe, numQBIm] = cmul(m10Re, 0, rpRe, rpIm);
    const [yqRe, yqIm] = cdiv(numQARe - numQBRe, numQAIm - numQBIm, detRe, detIm, detFloor);

    yRe[p] = ypRe;
    yIm[p] = ypIm;
    yRe[q] = yqRe;
    yIm[q] = yqIm;
  }
}

/**
 * Core of both `eigenvalues()` and `eig()`: reduces `A` (square) to upper
 * Hessenberg form, then runs double-shift QR iteration with deflation
 * until every diagonal block has shrunk to size 1 (a real eigenvalue) or
 * size 2 (necessarily a complex-conjugate pair — see below). The result
 * is a genuine real Schur form: `A = Q * T * Q^T` with `Q` orthogonal and
 * `T` quasi-upper-triangular.
 *
 * Each QR iteration shifts by the trace `s` and determinant `t` of the
 * active block's trailing 2x2 submatrix — both always real, even when
 * that 2x2's own eigenvalues are complex — via `M = S^2 - s*S + t*I`, `M
 * = QR`, `S := Q^T * S * Q`. This is the *explicit* form of the real
 * double-shift ("Francis") QR step LAPACK (`dhseqr`/`dlahqr`) implements
 * *implicitly* via bulge-chasing: the same shift strategy and the same
 * fast (locally cubic) convergence on both real and complex-conjugate
 * eigenvalues, but computed by forming `S^2` explicitly each iteration
 * rather than the implicit bulge-chase, trading some performance for a
 * much simpler, easier-to-verify implementation. Every 10th iteration on
 * a block that hasn't deflated, an ad hoc "exceptional shift" (a real
 * value repeated twice, following EISPACK's/Numerical Recipes' `hqr`) is
 * used in place of the trace/determinant pair, to break the rare
 * stagnation cycles that can otherwise trap any fixed-shift strategy.
 *
 * When `accumulateQ` is true, an extra cleanup pass runs at the end: any
 * size-2 block whose eigenvalues turn out to be real (rather than a
 * complex-conjugate pair) gets one further 2x2 rotation applied,
 * splitting it into two independent size-1 blocks. This isn't needed for
 * eigenvalues alone (the 2x2 closed-form solve already handles real
 * roots correctly either way), but it means `eig()` never has to
 * special-case "a 2x2 block that happens to have real eigenvalues" —
 * every returned block is either a real 1x1 or a genuinely irreducible
 * complex 2x2.
 * @param A The matrix to decompose. Not mutated.
 * @param accumulateQ Whether to build and return `Q` (needed for
 * eigenvectors; skipped for eigenvalues alone to save the O(n^3) of
 * accumulation work, similarly to `hessenberg()`'s same-named option).
 * @returns `T` (the Schur form), `Q` (or `null`), and `blocks`: the final
 * list of `[lo, hi]` diagonal block ranges, sorted by `lo` ascending —
 * i.e. top-to-bottom position in `T`, *not* the order blocks happened to
 * finish deflating in.
 * @throws {Error} If the iteration budget is exhausted before every
 * block deflates (e.g. for a pathologically slow-converging matrix).
 */
function schurForm(
  A: Matrix,
  accumulateQ: boolean,
  rtol: number,
  maxIterations: number
): { T: Matrix; Q: Matrix | null; blocks: [number, number][] } {
  const n = A.rows;
  const { H, Q } = hessenberg(A, accumulateQ);
  if (n === 1) return { T: H, Q, blocks: [[0, 0]] };

  // Hessenberg-form norm (sum of magnitudes on/above the diagonal, plus
  // the subdiagonal): used as a floor for the deflation test when the
  // local diagonal entries are themselves ~0, matching EISPACK's
  // `anorm` fallback.
  let anorm = 0;
  for (let i = 0; i < n; i++) {
    for (let j = Math.max(0, i - 1); j < n; j++) anorm += Math.abs(H.getUnchecked(i, j));
  }

  // Stack of active [lo, hi] (inclusive) diagonal blocks still to
  // resolve. A block deflates either by splitting into two smaller
  // blocks (an interior subdiagonal entry vanishes) or, once it
  // shrinks to size 1 or 2, by direct read-off.
  const stack: [number, number][] = [[0, n - 1]];
  const blocks: [number, number][] = [];
  let budget = maxIterations;

  while (stack.length > 0) {
    const [lo, hi] = stack.pop()!;

    if (hi === lo) {
      blocks.push([lo, hi]);
      continue;
    }
    if (hi === lo + 1) {
      blocks.push([lo, hi]);
      continue;
    }

    // Look for an interior subdiagonal entry small enough to treat as
    // zero, splitting the block in two. If none is found, take one
    // shifted QR step on the whole active block and check again.
    // `its` counts iterations spent on *this* block since it was
    // last split off, purely to trigger the exceptional shift below —
    // it does not affect the shared `budget`.
    let its = 0;
    for (;;) {
      let splitAt = -1;
      for (let k = hi; k > lo; k--) {
        const s = Math.abs(H.getUnchecked(k - 1, k - 1)) + Math.abs(H.getUnchecked(k, k));
        const threshold = rtol * (s === 0 ? anorm : s);
        if (Math.abs(H.getUnchecked(k, k - 1)) <= threshold) {
          splitAt = k;
          break;
        }
      }
      if (splitAt !== -1) {
        stack.push([lo, splitAt - 1]);
        stack.push([splitAt, hi]);
        break;
      }

      if (budget-- <= 0) {
        throw new Error(
          `Matrix.eigenvalues: failed to converge within the iteration budget (${maxIterations}).`
        );
      }

      its++;
      const size = hi - lo + 1;
      let s: number, t: number;
      if (its % 10 === 0) {
        // Exceptional shift: an ad hoc real value used twice
        // (equivalent to `M = (S - sigma*I)^2`) in place of the
        // usual trace/determinant pair, to break rare stagnation
        // cycles a fixed shift strategy can otherwise get stuck
        // in.
        const sigma =
          0.75 * (Math.abs(H.getUnchecked(hi, hi - 1)) + Math.abs(H.getUnchecked(hi - 1, hi - 2)));
        s = 2 * sigma;
        t = sigma * sigma;
      } else {
        const a = H.getUnchecked(hi - 1, hi - 1),
          b = H.getUnchecked(hi - 1, hi);
        const c = H.getUnchecked(hi, hi - 1),
          d = H.getUnchecked(hi, hi);
        s = a + d;
        t = a * d - b * c;
      }

      const S = new Matrix(size, size);
      for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) S.setUnchecked(i, j, H.getUnchecked(lo + i, lo + j));
      }
      // M = S^2 - s*S + t*I: the real quadratic shift polynomial.
      const S2 = S.matmul(S);
      const M = new Matrix(size, size);
      for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) {
          let v = S2.getUnchecked(i, j) - s * S.getUnchecked(i, j);
          if (i === j) v += t;
          M.setUnchecked(i, j, v);
        }
      }
      const { Q: Qlocal } = householderQR(M);
      applySimilarity(H, Q, lo, hi, Qlocal);
    }
  }

  blocks.sort((x, y) => x[0] - y[0]);
  if (!accumulateQ) return { T: H, Q, blocks };

  // Cleanup pass: split any size-2 block with real eigenvalues into two
  // size-1 blocks (see the doc comment above).
  const finalBlocks: [number, number][] = [];
  for (const [lo, hi] of blocks) {
    if (hi === lo) {
      finalBlocks.push([lo, hi]);
      continue;
    }

    const a = H.getUnchecked(lo, lo),
      b = H.getUnchecked(lo, hi),
      c = H.getUnchecked(hi, lo),
      d = H.getUnchecked(hi, hi);
    const disc = (a - d) * (a - d) + 4 * b * c;
    if (disc < 0) {
      finalBlocks.push([lo, hi]);
      continue;
    } // genuine complex pair: leave as-is

    // Triangularize via the eigenvector for one root: solving (block -
    // lambda*I)x = 0 gives x = [b, lambda - a] (or the symmetric
    // [lambda - d, c] if b happens to be ~0); the rotation with x/|x|
    // as its first column then triangularizes the block by
    // construction.
    const lambda = (a + d + Math.sqrt(disc)) / 2;
    let x0 = b,
      x1 = lambda - a;
    if (Math.abs(x0) < 1e-300 && Math.abs(x1) < 1e-300) {
      x0 = lambda - d;
      x1 = c;
    }
    if (Math.abs(x0) < 1e-300 && Math.abs(x1) < 1e-300) {
      x0 = 1;
      x1 = 0;
    }
    const norm = Math.hypot(x0, x1);
    const q0 = x0 / norm,
      q1 = x1 / norm;
    const Qlocal = Matrix.from([
      [q0, -q1],
      [q1, q0]
    ]);

    applySimilarity(H, Q, lo, hi, Qlocal);
    H.setUnchecked(hi, lo, 0); // clean up floating-point noise below the diagonal
    finalBlocks.push([lo, lo]);
    finalBlocks.push([hi, hi]);
  }
  return { T: H, Q, blocks: finalBlocks };
}

/**
 * Power of two that brings the entries of a matrix of largest magnitude `extent` into a range where the
 * Hessenberg reduction and the shifted QR iteration are safe (their norms, deflation thresholds and
 * Wilkinson shifts square and multiply entries, so they misbehave far from 1). `1` (no scaling, and so
 * unchanged bits) while `extent` lies in `[2^-100, 2^100]`, and for a zero matrix.
 * @param extent Largest absolute entry of the matrix, finite.
 * @returns A power of two `sigma`, such that `A / sigma` has largest entry in `[1, 2)` when scaled.
 */
function eigenScale(extent: number): number {
  if (extent === 0 || (extent >= 2 ** -100 && extent <= 2 ** 100)) return 1;
  let e = Math.floor(Math.log2(extent));
  // Math.log2 may be off by one at the edges: make `2**e <= extent < 2**(e+1)` hold exactly.
  if (2 ** e > extent) e--;
  else if (e < 1023 && 2 ** (e + 1) <= extent) e++;
  return 2 ** e;
}

/**
 * Resolves and validates the options of `eigenvalues()` and `eig()`.
 * @param options The user's options.
 * @param n Matrix order, for the default iteration budget `30 * n`.
 * @param who Name of the public method, for the error message.
 * @throws {TypeError} If `options`, `rtol` or `maxIterations` has the wrong type.
 * @throws {RangeError} If `rtol` is negative or `NaN`, or `maxIterations` is not a positive integer.
 */
function eigenOptions(
  options: { maxIterations?: number; rtol?: number } | undefined,
  n: number,
  who: string
): { rtol: number; maxIterations: number } {
  checkOptions(options, who);
  const rtol = options?.rtol ?? Number.EPSILON;
  const maxIterations = options?.maxIterations ?? 30 * n;
  checkNonNegative(rtol, 'rtol', who);
  checkPositiveInteger(maxIterations, 'maxIterations', who);
  return { rtol, maxIterations };
}

/**
 * Computes the eigenvalues of `A` (square), via `schurForm()` (Hessenberg
 * reduction + double-shift QR iteration with deflation — see that
 * function's doc comment for the algorithm). If you also need
 * eigenvectors, use `eig()` instead: it computes both together from the
 * same Schur form, which is cheaper than computing eigenvalues and then
 * eigenvectors separately.
 * @param A The matrix to decompose. Must be square.
 * @param options Optional settings.
 * @param options.rtol Relative tolerance for the deflation test: a
 * subdiagonal entry `H[k, k-1]` is treated as converged once
 * `abs(H[k, k-1]) <= rtol * (abs(H[k-1,k-1]) + abs(H[k,k]))` (falling back
 * to `rtol * norm` when that sum is `0`). Defaults to `Number.EPSILON`,
 * i.e. one unit in the last place — the same machine-precision
 * convention LAPACK (`dlamch('P')`) and EISPACK use for this test.
 * @param options.maxIterations Total shifted-QR iteration budget across
 * the whole computation (shared across all deflations, not
 * per-eigenvalue). Defaults to `30 * A.rows`, matching EISPACK's `hqr`
 * (`itn = 30*n`) and LAPACK's similar per-eigenvalue allowance.
 * @returns The `A.rows` eigenvalues, in top-to-bottom diagonal position
 * within the underlying Schur form — *not* sorted by magnitude, and
 * *not* deflation order (an early-finishing block and a later-finishing
 * one can end up adjacent either way).
 * @throws {RangeError} If `A` is not square.
 * @throws {Error} If the iteration budget is exhausted before every
 * block deflates (e.g. for a pathologically slow-converging matrix).
 * @throws {RangeError} If `rtol` is negative or `NaN`, if `maxIterations` is
 *   not a positive integer, or if `A` has an infinite entry.
 * @throws {TypeError} If `options`, `rtol` or `maxIterations` has the wrong
 *   type.
 */
export function eigenvalues(
  A: Matrix,
  options?: { maxIterations?: number; rtol?: number }
): Eigenvalue[] {
  assertSquare(A, 'eigenvalues');
  const n = A.rows;
  const { rtol, maxIterations } = eigenOptions(options, n, 'eigenvalues');
  const extent = scanExtent(A, 'eigenvalues');
  if (extent !== extent) {
    return Array.from({ length: n }, () => ({ re: NaN, im: NaN }));
  }

  // Exact power-of-two scaling, as dgeev does: eigenvalues scale with the matrix.
  const sigma = eigenScale(extent);
  const { T, blocks } = schurForm(
    sigma === 1 ? A : scaledCopy(A, sigma),
    false,
    rtol,
    maxIterations
  );
  const result: Eigenvalue[] = new Array(n);
  for (const [lo, hi] of blocks) {
    if (hi === lo) {
      result[lo] = { re: T.getUnchecked(lo, lo) * sigma, im: 0 };
    } else {
      const [e1, e2] = solve2x2Eigs(
        T.getUnchecked(lo, lo),
        T.getUnchecked(lo, hi),
        T.getUnchecked(hi, lo),
        T.getUnchecked(hi, hi)
      );
      result[lo] = { re: e1.re * sigma, im: e1.im * sigma };
      result[hi] = { re: e2.re * sigma, im: e2.im * sigma };
    }
  }
  return result;
}

/**
 * Computes both the eigenvalues and eigenvectors of `A` (square): first
 * the real Schur form via `schurForm()`, then each eigenvector by
 * back-substitution on the (quasi-)upper-triangular `T` followed by
 * mapping back through `Q` (`A = Q * T * Q^T`, so a vector `y` with `T*y
 * = lambda*y` gives `Q*y` with `A*(Q*y) = lambda*(Q*y)`).
 *
 * A real matrix's eigenvector for a genuinely complex eigenvalue is
 * itself genuinely complex — that's unavoidable, not a limitation of
 * this implementation — so each pair carries `vectorRe`/`vectorIm`
 * rather than a single real `Vector`; `vectorIm` is all-zero whenever
 * `value.im` is `0`. For a complex-conjugate pair of eigenvalues, the two
 * eigenvectors are exact complex conjugates of one another, so only one
 * is computed directly and the other is derived by negating `vectorIm`
 * (and `value.im`).
 *
 * Normalization follows LAPACK's convention (`dgeev`): each eigenvector
 * is scaled to Euclidean norm 1, with its largest-magnitude component
 * rotated to be real and positive (a real eigenvector is already real,
 * so only the norm applies; its sign is otherwise whatever the
 * computation happens to produce).
 * @param A The matrix to decompose. Must be square.
 * @param options See `eigenvalues()` — same meaning and defaults.
 * @returns The `A.rows` eigenpairs, in the same order `eigenvalues()`
 * would return the values alone.
 * @throws {RangeError} If `A` is not square.
 * @throws {Error} If the iteration budget is exhausted before every
 * block deflates.
 * @throws {RangeError} If `rtol` is negative or `NaN`, if `maxIterations` is
 *   not a positive integer, or if `A` has an infinite entry.
 * @throws {TypeError} If `options`, `rtol` or `maxIterations` has the wrong
 *   type.
 */
export function eig(A: Matrix, options?: { maxIterations?: number; rtol?: number }): Eigenpair[] {
  assertSquare(A, 'eig');
  const n = A.rows;
  const { rtol, maxIterations } = eigenOptions(options, n, 'eig');
  const extent = scanExtent(A, 'eig');
  if (extent !== extent) {
    return Array.from({ length: n }, () => ({
      value: { re: NaN, im: NaN },
      vectorRe: new Vector(n).fill(NaN),
      vectorIm: new Vector(n).fill(NaN)
    }));
  }

  if (n === 1) {
    return [
      {
        value: { re: A.getUnchecked(0, 0), im: 0 },
        vectorRe: new Vector([1]),
        vectorIm: new Vector([0])
      }
    ];
  }

  // Exact power-of-two scaling, as dgeev does: the eigenvectors are unaffected, the eigenvalues are
  // scaled back on output.
  const sigma = eigenScale(extent);
  const { T, Q, blocks } = schurForm(
    sigma === 1 ? A : scaledCopy(A, sigma),
    true,
    rtol,
    maxIterations
  );
  const Qt = Q!; // accumulateQ was true, so Q is always populated here.

  // Floor for the back-substitution denominator, guarding against
  // (near-)repeated eigenvalues landing on the diagonal — the same role
  // LAPACK's dtrevc safe-minimum plays.
  let tnorm = 0;
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) tnorm += Math.abs(T.getUnchecked(i, j));
  // Relative to the (scaled) matrix, so that small matrices get small floors; the lower bound only
  // keeps `floor * floor` representable for a zero matrix.
  const floor = Number.EPSILON * Math.max(tnorm, 2 ** -400);
  // The determinant of a shifted 2x2 block is quadratic in the entries of `T`: its floor is smaller
  // than `floor` by the same factor when `T` is small (and equal to it when `tnorm >= 1`).
  const detFloor = floor * Math.min(1, Math.max(tnorm, 2 ** -100));

  const result: Eigenpair[] = new Array(n);

  for (let blockIdx = 0; blockIdx < blocks.length; blockIdx++) {
    const [lo, hi] = blocks[blockIdx];
    if (hi === lo) {
      // Real eigenvalue: back-substitute for a real eigenvector of
      // T, supported only on indices [0, lo] (T is upper
      // triangular, so the invariant subspace for the k-th
      // diagonal eigenvalue is spanned by the first k+1 Schur
      // basis vectors).
      const lambda = T.getUnchecked(lo, lo);
      const yRe = new Float64Array(n),
        yIm = new Float64Array(n);
      yRe[lo] = 1;
      backSubstitute(T, blocks, blockIdx, lo, lambda, 0, yRe, yIm, floor, detFloor);

      const vRe = new Array<number>(n).fill(0);
      for (let i = 0; i < n; i++) {
        let sum = 0;
        for (let k = 0; k <= lo; k++) sum += Qt.getUnchecked(i, k) * yRe[k];
        vRe[i] = sum;
      }
      let norm = 0;
      for (let i = 0; i < n; i++) norm += vRe[i] * vRe[i];
      norm = Math.sqrt(norm);
      if (norm > 0) for (let i = 0; i < n; i++) vRe[i] /= norm;

      result[lo] = {
        value: { re: lambda * sigma, im: 0 },
        vectorRe: new Vector(vRe),
        vectorIm: new Vector(new Array<number>(n).fill(0))
      };
    } else {
      // Complex-conjugate pair: same idea, but the local 2-entry
      // "seed" of the eigenvector and every step of the
      // back-substitution are complex.
      const a = T.getUnchecked(lo, lo),
        b = T.getUnchecked(lo, hi),
        c = T.getUnchecked(hi, lo),
        d = T.getUnchecked(hi, hi);
      const [e1] = solve2x2Eigs(a, b, c, d); // e1.im > 0 by construction
      const lamRe = e1.re,
        lamIm = e1.im;

      // Local eigenvector of the 2x2 block: [b, lambda - a] solves
      // (block - lambda*I)v = 0 directly (or the symmetric form if
      // b happens to be ~0).
      let v0re = b,
        v0im = 0;
      let v1re = lamRe - a,
        v1im = lamIm;
      if (Math.abs(b) < floor) {
        v0re = lamRe - d;
        v0im = lamIm;
        v1re = c;
        v1im = 0;
      }

      const yRe = new Float64Array(n),
        yIm = new Float64Array(n);
      yRe[lo] = v0re;
      yIm[lo] = v0im;
      yRe[hi] = v1re;
      yIm[hi] = v1im;
      backSubstitute(T, blocks, blockIdx, hi, lamRe, lamIm, yRe, yIm, floor, detFloor);

      const vRe = new Array<number>(n).fill(0),
        vIm = new Array<number>(n).fill(0);
      for (let i = 0; i < n; i++) {
        let sRe = 0,
          sIm = 0;
        for (let k = 0; k <= hi; k++) {
          const q = Qt.getUnchecked(i, k);
          sRe += q * yRe[k];
          sIm += q * yIm[k];
        }
        vRe[i] = sRe;
        vIm[i] = sIm;
      }

      // LAPACK normalization: rotate phase so the largest-magnitude
      // component is real and positive, then scale to unit
      // Euclidean norm.
      let maxMagSq = -1,
        maxIdx = 0;
      for (let i = 0; i < n; i++) {
        const m = vRe[i] * vRe[i] + vIm[i] * vIm[i];
        if (m > maxMagSq) {
          maxMagSq = m;
          maxIdx = i;
        }
      }
      if (maxMagSq > 0) {
        const mag = Math.sqrt(maxMagSq);
        const cosT = vRe[maxIdx] / mag,
          sinT = vIm[maxIdx] / mag;
        for (let i = 0; i < n; i++) {
          const re = vRe[i],
            im = vIm[i];
          vRe[i] = re * cosT + im * sinT;
          vIm[i] = im * cosT - re * sinT;
        }
      }
      let norm = 0;
      for (let i = 0; i < n; i++) norm += vRe[i] * vRe[i] + vIm[i] * vIm[i];
      norm = Math.sqrt(norm);
      if (norm > 0)
        for (let i = 0; i < n; i++) {
          vRe[i] /= norm;
          vIm[i] /= norm;
        }

      const vImConj = vIm.map((x) => -x);
      result[lo] = {
        value: { re: lamRe * sigma, im: lamIm * sigma },
        vectorRe: new Vector(vRe),
        vectorIm: new Vector(vIm)
      };
      result[hi] = {
        value: { re: lamRe * sigma, im: -lamIm * sigma },
        vectorRe: new Vector(vRe),
        vectorIm: new Vector(vImConj)
      };
    }
  }

  return result;
}
