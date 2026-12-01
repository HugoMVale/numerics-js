/**
 * Vectors, matrices and linear solvers.
 *
 * - {@link Vector} is the numeric vector shared by all modules, and {@link Matrix} the dense
 *   matrix, with solvers, factorizations (LU, QR, Cholesky, SVD), least squares, the
 *   pseudoinverse and eigenvalue methods. {@link Vec3} is a small value type for 3D geometry.
 * - Use {@link BandedMatrix} for a square matrix whose nonzero entries lie within `kl`
 *   subdiagonals and `ku` superdiagonals of the diagonal, such as the matrices of finite
 *   differences on a grid. Its LAPACK band storage needs `O(n (kl + ku + 1))` memory and its LU
 *   `O(n (kl + 1) (kl + ku + 1))` time instead of `O(n^2)` and `O(n^3)`, so banded storage pays off
 *   when the band is much narrower than `n`; for a band comparable to `n`, use {@link Matrix}.
 * - Use {@link tridiagonalLU} and {@link solveTridiagonalLU}, or {@link solveTridiagonal} for
 *   a single system, when the band is `kl = ku = 1` and the three diagonals are available as
 *   vectors: no matrix object is needed.
 *
 * @module linalg
 */
export { Vector } from './linalg/Vector.js';
export type { VectorLike } from './linalg/Vector.js';
export { Matrix } from './linalg/Matrix.js';
export { Vec3 } from './linalg/Vec3.js';
export type {
  LUDecomposition,
  QRDecomposition,
  QRPivotDecomposition,
  RankOptions,
  Eigenvalue,
  Eigenpair,
  SVDDecomposition,
  SVDOptions,
  SVDCutoffOptions,
  LstsqResult
} from './linalg/Matrix.js';
export { BandedMatrix } from './linalg/BandedMatrix.js';
export type { BandedLUDecomposition } from './linalg/BandedMatrix.js';
export { tridiagonalLU, solveTridiagonalLU, solveTridiagonal } from './linalg/tridiagonal.js';
export type { TridiagonalLU } from './linalg/tridiagonal.js';
