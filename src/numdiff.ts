/**
 * Numerical differentiation methods using finite differences.
 *
 * Choose a method based on what is differentiated:
 *
 * - Use {@link derivativeCentered} for the derivative of a scalar function of one variable.
 * - Use {@link gradientForward} for the gradient of a scalar function of several variables.
 * - Use {@link jacobianForward} for the Jacobian of a vector function, and
 *   {@link hessianForward} for the Hessian of a scalar function.
 * - Use {@link jacobianForwardBanded} instead of {@link jacobianForward} when component `k` of the
 *   function depends only on `x[k - kl]` to `x[k + ku]`, as in a method-of-lines system: it
 *   returns a `BandedMatrix` and needs about `kl + ku + 1` evaluations of the function instead of
 *   one per variable.
 *
 * For values sampled on a grid, rather than a function:
 *
 * - Use {@link derivativeGrid} to differentiate values on a uniform or non-uniform 1D grid, to any
 *   order and with a chosen accuracy.
 * - Use {@link derivativeGridBanded} for the same operator as a `BandedMatrix`, to apply it
 *   repeatedly or to build the Jacobian of a linear method-of-lines system for
 *   `ode.trBdf2AdaptiveBanded`. Boundary conditions are imposed by the caller; see its
 *   examples for the Dirichlet and Neumann cases.
 * - Use {@link weightsFornberg} for the raw stencil weights of a derivative of any order at any
 *   point on arbitrary distinct nodes, when the grid operators do not fit.
 *
 * @module numdiff
 */

import { Vector, type VectorLike } from './linalg/Vector.js';
import { Matrix } from './linalg/Matrix.js';
import { BandedMatrix } from './linalg/BandedMatrix.js';
import { checkBandwidth, typeName } from './linalg/checks.js';

const EPS = Number.EPSILON;
/** Smallest positive normal double; below it, numbers lose significant digits. */
const MIN_NORMAL = 2 ** -1022;

/** Options shared by the forward-difference routines. */
export interface ForwardDifferenceOptions {
  /**
   * Scaling factors for `x`. Ideally, `x[i] * sclx[i]` is close to `1`. Only the magnitudes
   * are used, i.e. `abs(sclx)`, and only the first `x.size` components are read, which must
   * be finite and nonzero. By default,
   * the factors are set internally based on the magnitudes of `x`, see {@link scaleVector}.
   */
  sclx?: Vector;
  /**
   * Machine precision of the function values. If the number of reliable base-10 digits in the
   * results returned by the function is `n`, then `epsf` is approximately `10^(-n)`. Must be
   * finite; values below the machine precision of the 64-bit floating-point type are replaced
   * by it.
   * @default Number.EPSILON
   */
  epsf?: number;
}

/** Options for {@link jacobianForward}. */
export interface JacobianForwardOptions extends ForwardDifferenceOptions {
  /**
   * Function values at `x`, if available. If given, `f(x)` is not evaluated, which saves a
   * function evaluation. It must be consistent with `f`.
   */
  fx?: Vector;
}

/** Options for {@link jacobianForwardBanded}. */
export interface JacobianForwardBandedOptions extends JacobianForwardOptions {
  /**
   * Number of subdiagonals of the Jacobian: the function component `k` must not depend on
   * `x[j]` for `j < k - kl`. A non-negative integer; a value of `x.size` or more is clamped to
   * `x.size - 1`.
   */
  kl: number;
  /**
   * Number of superdiagonals of the Jacobian: the function component `k` must not depend on
   * `x[j]` for `j > k + ku`. A non-negative integer; a value of `x.size` or more is clamped to
   * `x.size - 1`.
   */
  ku: number;
}

/** Options for {@link gradientForward}. */
export interface GradientForwardOptions extends ForwardDifferenceOptions {
  /**
   * Function value at `x`, if available. If given, `f(x)` is not evaluated, which saves a
   * function evaluation. It must be consistent with `f`.
   */
  fx?: number;
}

/** Options for {@link hessianForward}. */
export interface HessianForwardOptions extends ForwardDifferenceOptions {
  /**
   * Function value at `x`, if available. If given, `f(x)` is not evaluated, which saves a
   * function evaluation. It must be consistent with `f`.
   */
  fx?: number;
}

/** Options for {@link derivativeCentered}. */
export interface DerivativeCenteredOptions {
  /**
   * Machine precision of the function values. Must be finite; values below the machine
   * precision of the 64-bit floating-point type are replaced by it. Ignored if `h` is given.
   * @default Number.EPSILON
   */
  epsf?: number;
  /**
   * Relative finite-difference step. The actual step is `h * max(1, |x|)`, so `h` is a
   * relative step for `|x| > 1` and an absolute one otherwise. Must be finite and nonzero; its sign is
   * irrelevant. If omitted, the theoretical optimum `(3*epsf)^(1/3)` is used.
   */
  h?: number;
}

/**
 * Returns the effective machine precision of the function values, i.e. `epsf` bounded
 * below by the machine precision of the 64-bit floating-point type.
 *
 * @param who Name of the calling routine, used as prefix of error messages.
 * @param epsf User-supplied machine precision of the function values, if any.
 * @throws {RangeError} If `epsf` is not finite.
 */
function effectiveEpsf(who: string, epsf: number | undefined): number {
  if (epsf === undefined) {
    return EPS;
  }
  if (!Number.isFinite(epsf)) {
    throw new RangeError(`${who}: epsf must be finite, got ${epsf}.`);
  }
  return Math.max(epsf, EPS);
}

/**
 * Returns the magnitudes of the user-supplied scaling factors, or the default scaling
 * factors of `x` if none are supplied.
 *
 * @param who Name of the calling routine, used as prefix of error messages.
 * @param x Differentiation point.
 * @param sclx User-supplied scaling factors, if any.
 * @throws {RangeError} If `sclx` has fewer components than `x`, or if any of its first
 * `x.size` components is zero or not finite.
 */
function resolveScaling(who: string, x: Vector, sclx: Vector | undefined): Vector {
  if (sclx === undefined) {
    return scaleVector(x);
  }
  if (sclx.size < x.size) {
    throw new RangeError(`${who}: sclx must have ${x.size} components, got ${sclx.size}.`);
  }
  const magnitudes = sclx.abs();
  for (let i = 0; i < x.size; i++) {
    const s = magnitudes.get(i);
    if (!(s > 0 && s < Infinity)) {
      throw new RangeError(
        `${who}: sclx must be finite and nonzero, got ${sclx.get(i)} at index ${i}.`
      );
    }
  }
  return magnitudes;
}

/**
 * Computes scaling factors for a vector.
 *
 * The scaling factors are computed according to the heuristic procedure implemented in
 * ODRPACK95. The goal is to obtain factors `sclx` such that the magnitude of `sclx[i] * x[i]`
 * is close to `1`:
 *
 * - If all components of `x` are zero, all factors are `1`.
 * - If the largest and smallest nonzero magnitudes of `x` differ by at least one order of
 *   magnitude, then `sclx[i] = 1/|x[i]|`.
 * - Otherwise, all nonzero components share the factor `1/max|x|`.
 * - A zero component gets the factor `10/min|x|`, where the minimum is taken over the nonzero
 *   components.
 *
 * @param x Vector `x` to be scaled. All components must be finite.
 * @returns A new Vector containing the computed scaling factors.
 * @throws {RangeError} If `x` contains a non-finite component.
 *
 * @example
 * ```ts
 * import { Vector } from 'numerics-js/linalg';
 * import { scaleVector } from 'numerics-js/numdiff';
 *
 * const x = Vector.from([1e-2, 0.0, 1.0, 1e3]);
 * const sclx = scaleVector(x);
 * console.log('sclx  :', sclx.toString());
 * console.log('sclx*x:', sclx.mult(x).toString());
 * ```
 *
 * Output:
 * ```text
 * sclx  : Vector(100, 1000, 1, 0.001)
 * sclx*x: Vector(1, 0, 1, 1)
 * ```
 */
export function scaleVector(x: Vector): Vector {
  const sclx = Vector.ones(x.size);

  let xmax = 0;
  let xmin = Infinity;
  let hasNonZero = false;

  // Single pass to find both xmax (max absolute value) and xmin (min non-zero absolute value)
  for (let i = 0; i < x.size; i++) {
    const val = Math.abs(x.get(i));

    if (!Number.isFinite(val)) {
      throw new RangeError(`scaleVector: x must be finite, got ${x.get(i)} at index ${i}.`);
    }

    if (val > xmax) {
      xmax = val;
    }

    if (val > 0) {
      hasNonZero = true;
      if (val < xmin) {
        xmin = val;
      }
    }
  }

  // If there are no non-zero elements, return the vector of ones
  if (!hasNonZero) {
    return sclx;
  }

  const logRatio = Math.log10(xmax / xmin);

  // Second pass to assign the appropriate scaling factors
  for (let i = 0; i < x.size; i++) {
    const val = x.get(i);

    if (val === 0.0) {
      sclx.set(i, 1e1 / xmin);
    } else {
      if (logRatio >= 1.0) {
        sclx.set(i, 1.0 / Math.abs(val));
      } else {
        sclx.set(i, 1.0 / xmax);
      }
    }
  }

  return sclx;
}

/**
 * Computes the Jacobian matrix of a vector function `f(x)` using the forward
 * finite-difference scheme.
 *
 * For a function `f: ℝⁿ → ℝᵐ`, the result is the `m × n` matrix with entries
 * `J[k][i] = ∂f_k/∂x_i`. The step size for the `i`-th component is
 * `sqrt(epsf) * max(|x_i|, 1/|sclx_i|)`, which is optimal with respect to the machine
 * precision of the function values. Typically, the Jacobian is accurate to about half the
 * number of reliable digits returned by the function.
 *
 * If the function value at `x` is provided, `N` function evaluations are
 * required to compute the Jacobian, where `N` is the dimension of `x`.
 *
 * The vector passed to `f` is either `x` itself or an internal work buffer that is reused
 * between calls. Therefore, `f` must neither modify it nor keep a reference to it (copy it
 * if needed). The argument `x` is never modified.
 *
 * **References**
 *
 * - J.E. Dennis Jr., R.B. Schnabel, "Numerical Methods for Unconstrained
 *   Optimization and Nonlinear Equations", SIAM, 1996, p. 314.
 *
 * @param f Function `f` to be differentiated.
 * @param x Differentiation point `x`.
 * @param options Optional settings; see {@link JacobianForwardOptions}.
 * @returns Jacobian matrix, with as many rows as `f` has components and as many columns as
 * `x` has components.
 * @throws {RangeError} If provided `fx` has a different size from perturbed
 * function values, if `f` returns vectors of inconsistent sizes, if `sclx` has fewer
 * components than `x` or contains a zero or non-finite value, or if `epsf` is not finite.
 *
 * @example
 * ```ts
 * import { Vector } from 'numerics-js/linalg';
 * import { jacobianForward } from 'numerics-js/numdiff';
 *
 * // Evaluate the numerical Jacobian of `f(x, y) = [x**2 + y**2, x * y]` at `(1, 2)`.
 * const f = (x: Vector) => {
 *     const x0 = x.get(0);
 *     const x1 = x.get(1);
 *     return Vector.from([x0 ** 2 + x1 ** 2, x0 * x1]);
 * };
 * const x = Vector.from([1.0, 2.0]);
 * const jacobian = jacobianForward(f, x);
 * console.log(jacobian.toString());
 * ```
 *
 * Output:
 * ```text
 * Matrix[[2.0000000298023224, 4.000000029802322], [2, 1]]
 * ```
 */
export function jacobianForward(
  f: (x: Vector) => Vector,
  x: Vector,
  options: JacobianForwardOptions = {}
): Matrix {
  const sclx = resolveScaling('jacobianForward', x, options.sclx);
  const h0 = Math.sqrt(effectiveEpsf('jacobianForward', options.epsf));
  const fx = options.fx ?? f(x);

  const jacobian = new Matrix(fx.size, x.size);
  const xh = x.copy();

  for (let i = 0; i < x.size; i++) {
    const xi = xh.get(i);
    let h = h0 * Math.max(Math.abs(xi), 1.0 / sclx.get(i));

    xh.set(i, xi + h);

    // Recompute step size to minimize floating-point error
    h = xh.get(i) - xi;

    const fxh = f(xh);
    if (fxh.size !== fx.size) {
      throw new RangeError(
        `jacobianForward: f returned ${fxh.size} components at a perturbed point, expected ${fx.size}.`
      );
    }
    for (let k = 0; k < fx.size; k++) {
      jacobian.set(k, i, (fxh.get(k) - fx.get(k)) / h);
    }

    // Restore the modified component
    xh.set(i, xi);
  }

  return jacobian;
}

/**
 * Computes the Jacobian matrix of a vector function `f(x)` with a banded sparsity pattern
 * using the forward finite-difference scheme, as a {@link BandedMatrix}.
 *
 * The Jacobian of `f: ℝⁿ → ℝⁿ` is assumed to have `kl` subdiagonals and `ku` superdiagonals,
 * that is, `∂f_k/∂x_i = 0` unless `-ku <= k - i <= kl`, as in a method-of-lines discretization
 * of a PDE. Columns that are at least `kl + ku + 1` apart do not touch the same rows, so they
 * are perturbed together (Curtis, Powell and Reid, 1974): `min(kl + ku + 1, n)` evaluations of
 * `f` give the whole Jacobian, instead of the `n` of {@link jacobianForward}. The step of
 * each column is the one of {@link jacobianForward}, `sqrt(epsf) * max(|x_i|, 1/|sclx_i|)`,
 * and every entry inside the band is computed from the same expression, so that for a function
 * that honors the band the result equals the band of `jacobianForward`.
 *
 * **The band is a promise.** It is not verified: if a component of `f` depends on a variable
 * outside its band, the perturbations of the columns of a group overlap and the entries of the
 * result are silently wrong, not merely missing. Periodic boundary conditions, for instance,
 * add entries in the corners of the Jacobian and are not banded.
 *
 * If the function value at `x` is provided, `min(kl + 1 + ku, n)` function evaluations are
 * required, otherwise one more.
 *
 * The vector passed to `f` is either `x` itself or an internal work buffer that is reused
 * between calls. Therefore, `f` must neither modify it nor keep a reference to it (copy it
 * if needed). The vector returned by `f` is read before the next call, so `f` may return the
 * same buffer every time, but not the vector given as `fx`. The argument `x` is never modified.
 *
 * **References**
 *
 * - A.R. Curtis, M.J.D. Powell, J.K. Reid, "On the estimation of sparse Jacobian matrices",
 *   J. Inst. Maths Applics 13 (1974), 117-119.
 * - J.E. Dennis Jr., R.B. Schnabel, "Numerical Methods for Unconstrained
 *   Optimization and Nonlinear Equations", SIAM, 1996, p. 314.
 *
 * @param f Function `f` to be differentiated. It must return as many components as `x` has.
 * @param x Differentiation point `x`.
 * @param options Bandwidth `kl` and `ku` and optional settings; see
 * {@link JacobianForwardBandedOptions}.
 * @returns The `n x n` Jacobian as a new `BandedMatrix` with the given bandwidths (clamped to
 * `n - 1`), where `n` is the number of components of `x`.
 * @throws {TypeError} If `kl` or `ku` is not a number.
 * @throws {RangeError} If `kl` or `ku` is not a non-negative integer, if `f` or the provided
 * `fx` does not have as many components as `x`, if `sclx` has fewer components than `x` or
 * contains a zero or non-finite value, or if `epsf` is not finite.
 *
 * @example
 * ```ts
 * import { Vector } from 'numerics-js/linalg';
 * import { jacobianForwardBanded } from 'numerics-js/numdiff';
 *
 * // Nonlinear diffusion on 5 points: f_i = x_{i-1} - 2 x_i + x_{i+1} + x_i^2 (zero outside).
 * // The Jacobian is tridiagonal, so 3 evaluations of f (plus the one at x) are enough.
 * let calls = 0;
 * const f = (x: Vector) => {
 *     calls++;
 *     const n = x.size;
 *     const out = new Vector(n);
 *     for (let i = 0; i < n; i++) {
 *         const left = i > 0 ? x.get(i - 1) : 0;
 *         const right = i < n - 1 ? x.get(i + 1) : 0;
 *         out.set(i, left - 2 * x.get(i) + right + x.get(i) ** 2);
 *     }
 *     return out;
 * };
 * const jacobian = jacobianForwardBanded(f, Vector.from([1, 2, 3, 4, 5]), { kl: 1, ku: 1 });
 * for (const row of jacobian.toMatrix().toArray()) {
 *     console.log(row.map((v) => v.toFixed(3)).join(' '));
 * }
 * console.log(`evaluations: ${calls}`);
 * ```
 *
 * Output:
 * ```text
 * 0.000 1.000 0.000 0.000 0.000
 * 1.000 2.000 1.000 0.000 0.000
 * 0.000 1.000 4.000 1.000 0.000
 * 0.000 0.000 1.000 6.000 1.000
 * 0.000 0.000 0.000 1.000 8.000
 * evaluations: 4
 * ```
 */
export function jacobianForwardBanded(
  f: (x: Vector) => Vector,
  x: Vector,
  options: JacobianForwardBandedOptions
): BandedMatrix {
  if (typeof options !== 'object' || options === null) {
    throw new TypeError(
      `jacobianForwardBanded: options with kl and ku are required, got ${typeName(options)}.`
    );
  }
  const { kl, ku } = options;
  checkBandwidth(kl, 'kl', 'jacobianForwardBanded');
  checkBandwidth(ku, 'ku', 'jacobianForwardBanded');
  const n = x.size;
  // `BandedMatrix` clamps both bandwidths to `n - 1`.
  const jacobian = new BandedMatrix(n, kl, ku);
  const sclx = resolveScaling('jacobianForwardBanded', x, options.sclx);
  const h0 = Math.sqrt(effectiveEpsf('jacobianForwardBanded', options.epsf));
  // A copy when computed here: `f` may return the same buffer at every call.
  const fx = options.fx ?? f(x).copy();
  if (fx.size !== n) {
    throw new RangeError(
      `jacobianForwardBanded: f must return as many components as x (${n}), got ${fx.size}.`
    );
  }

  const lower = jacobian.kl;
  const upper = jacobian.ku;
  const ldab = jacobian.ldab;
  const band = jacobian.data;
  const fxd = fx.data;
  // Columns i, i + groups, i + 2 * groups, ... are perturbed together.
  const groups = Math.min(lower + upper + 1, n);
  const xh = x.copy();
  const xhd = xh.data;
  const xd = x.data;
  const steps = new Float64Array(n);

  for (let g = 0; g < groups; g++) {
    for (let i = g; i < n; i += groups) {
      const xi = xd[i];
      let h = h0 * Math.max(Math.abs(xi), 1.0 / sclx.get(i));
      xhd[i] = xi + h;
      // Recompute step size to minimize floating-point error
      h = xhd[i] - xi;
      steps[i] = h;
    }

    const fxh = f(xh);
    if (fxh.size !== n) {
      throw new RangeError(
        `jacobianForwardBanded: f returned ${fxh.size} components at a perturbed point, expected ${n}.`
      );
    }
    const fxhd = fxh.data;

    for (let i = g; i < n; i += groups) {
      const h = steps[i];
      const k0 = i > upper ? i - upper : 0;
      const k1 = i + lower < n ? i + lower : n - 1;
      // Element (k, i) of the band is at `upper + k - i + i * ldab`.
      const base = upper - i + i * ldab;
      for (let k = k0; k <= k1; k++) {
        band[base + k] = (fxhd[k] - fxd[k]) / h;
      }
      // Restore the modified component
      xhd[i] = xd[i];
    }
  }

  return jacobian;
}

/**
 * Computes the gradient of a scalar function `f(x)` using the forward
 * finite-difference scheme.
 *
 * The step size for the `i`-th component is `sqrt(epsf) * max(|x_i|, 1/|sclx_i|)`, which is
 * optimal with respect to the machine precision of the function values. Typically, the
 * gradient is accurate to about half the number of reliable digits returned by the function.
 *
 * If the function value at `x` is provided, `N` function evaluations are
 * required to compute the gradient, where `N` is the dimension of `x`.
 *
 * The vector passed to `f` is either `x` itself or an internal work buffer that is reused
 * between calls. Therefore, `f` must neither modify it nor keep a reference to it (copy it
 * if needed). The argument `x` is never modified.
 *
 * **References**
 *
 * - J.E. Dennis Jr., R.B. Schnabel, "Numerical Methods for Unconstrained
 *   Optimization and Nonlinear Equations", SIAM, 1996, p. 322.
 *
 * @param f Function `f` to be differentiated.
 * @param x Differentiation point `x`.
 * @param options Optional settings; see {@link GradientForwardOptions}.
 * @returns Gradient vector.
 * @throws {RangeError} If `sclx` has fewer components than `x` or contains a zero or
 * non-finite value, or if `epsf` is not finite.
 *
 * @example
 * ```ts
 * import { Vector } from 'numerics-js/linalg';
 * import { gradientForward } from 'numerics-js/numdiff';
 *
 * // Evaluate the numerical gradient of `f(x, y) = x**2 * y**3` at `(2, -2)`.
 * const f = (x: Vector) => x.get(0) ** 2 * x.get(1) ** 3;
 * const gradient = gradientForward(f, Vector.from([2.0, -2.0]));
 * console.log(gradient.toString());
 * ```
 *
 * Output:
 * ```text
 * Vector(-32.00000023841858, 47.99999928474426)
 * ```
 */
export function gradientForward(
  f: (x: Vector) => number,
  x: Vector,
  options: GradientForwardOptions = {}
): Vector {
  const sclx = resolveScaling('gradientForward', x, options.sclx);
  const h0 = Math.sqrt(effectiveEpsf('gradientForward', options.epsf));
  const fx = options.fx ?? f(x);

  const gradient = new Vector(x.size);
  const xh = x.copy();

  for (let i = 0; i < x.size; i++) {
    const xi = xh.get(i);
    let h = h0 * Math.max(Math.abs(xi), 1.0 / sclx.get(i));

    xh.set(i, xi + h);

    // Recompute step size to minimize floating-point error
    h = xh.get(i) - xi;

    gradient.set(i, (f(xh) - fx) / h);

    // Restore the modified component
    xh.set(i, xi);
  }

  return gradient;
}

/**
 * Computes the Hessian of a scalar function `f(x)` using the forward
 * finite-difference scheme.
 *
 * The step size for the `i`-th component is `cbrt(epsf) * max(|x_i|, 1/|sclx_i|)`, which is
 * optimal with respect to the machine precision of the function values. Typically, the
 * Hessian is accurate to about a third of the number of reliable digits returned by the
 * function. The returned matrix is exactly symmetric.
 *
 * If the function value at `x` is provided, `N*(N+3)/2` function evaluations are
 * required to compute the Hessian, where `N` is the dimension of `x`.
 *
 * The vector passed to `f` is either `x` itself or an internal work buffer that is reused
 * between calls. Therefore, `f` must neither modify it nor keep a reference to it (copy it
 * if needed). The argument `x` is never modified.
 *
 * **References**
 *
 * - J.E. Dennis Jr., R.B. Schnabel, "Numerical Methods for Unconstrained
 *   Optimization and Nonlinear Equations", SIAM, 1996, p. 321.
 *
 * @param f Function `f` to be differentiated.
 * @param x Differentiation point `x`.
 * @param options Optional settings; see {@link HessianForwardOptions}.
 * @returns Hessian matrix.
 * @throws {RangeError} If `sclx` has fewer components than `x` or contains a zero or
 * non-finite value, or if `epsf` is not finite.
 *
 * @example
 * ```ts
 * import { Vector } from 'numerics-js/linalg';
 * import { hessianForward } from 'numerics-js/numdiff';
 *
 * // Evaluate the numerical Hessian of `f(x, y) = x**2 * y**3` at `(2, -2)`.
 * const f = (x: Vector) => x.get(0) ** 2 * x.get(1) ** 3;
 * const hessian = hessianForward(f, Vector.from([2.0, -2.0]));
 * console.log(hessian.toString());
 * ```
 *
 * Output:
 * ```text
 * Matrix[[-16.00001241634706, 47.99984347361866], [47.99984347361866, -47.999722363649575]]
 * ```
 */
export function hessianForward(
  f: (x: Vector) => number,
  x: Vector,
  options: HessianForwardOptions = {}
): Matrix {
  const sclx = resolveScaling('hessianForward', x, options.sclx);
  const h0 = Math.cbrt(effectiveEpsf('hessianForward', options.epsf));
  const fx = options.fx ?? f(x);

  const n = x.size;
  const hessian = new Matrix(n, n);
  const fh = new Float64Array(n);
  const h = new Float64Array(n);
  const xh = x.copy();

  // Function values at the single-perturbed points x + h_i*e_i
  for (let i = 0; i < n; i++) {
    const xi = xh.get(i);
    xh.set(i, xi + h0 * Math.max(Math.abs(xi), 1.0 / sclx.get(i)));

    // Recompute step size to minimize floating-point error
    h[i] = xh.get(i) - xi;

    fh[i] = f(xh);
    xh.set(i, xi);
  }

  for (let i = 0; i < n; i++) {
    const xi = xh.get(i);

    // Diagonal: uses x + 2*h_i*e_i
    xh.set(i, xi + 2 * h[i]);
    hessian.set(i, i, (fx - fh[i] + (f(xh) - fh[i])) / (h[i] * h[i]));

    // Off-diagonal: x_i stays perturbed by h_i while x_j is perturbed by h_j
    xh.set(i, xi + h[i]);
    for (let j = i + 1; j < n; j++) {
      const xj = xh.get(j);
      xh.set(j, xj + h[j]);
      const hij = (fx - fh[i] + (f(xh) - fh[j])) / (h[i] * h[j]);
      hessian.set(i, j, hij);
      hessian.set(j, i, hij);
      xh.set(j, xj);
    }
    xh.set(i, xi);
  }

  return hessian;
}

/**
 * Computes the derivative of a scalar function `f(x)` using the centered
 * finite-difference scheme.
 *
 * The derivative is `(f(x + h) - f(x - h)) / (2h)`, where the actual step is
 * `h * max(1, |x|)` and `h` defaults to `(3*epsf)^(1/3)`, which is optimal with respect to the
 * machine precision of the function values. The method requires two function evaluations.
 *
 * Since `f(x)` itself is not evaluated, the mean of the two perturbed values,
 * `(f(x + h) + f(x - h)) / 2`, is returned as an estimate of it. It differs from `f(x)` by a
 * term of order `h²`.
 *
 * @param f Function `f` to be differentiated.
 * @param x Differentiation point `x`.
 * @param options Optional settings; see {@link DerivativeCenteredOptions}.
 * @returns Tuple containing the derivative and the mean function value, `(f'(x), f(x))`.
 * @throws {RangeError} If `options.h` is zero or not finite, or if `options.epsf` is not finite.
 *
 * @example
 * ```ts
 * import { derivativeCentered } from 'numerics-js/numdiff';
 *
 * // Evaluate the numerical derivative of `f(x) = x**3` at `x = 1`.
 * const f = (x: number) => x ** 3;
 * const [df, fx] = derivativeCentered(f, 1.0);
 * console.log('df:', df);
 * console.log('fx:', fx);
 * ```
 *
 * Output:
 * ```text
 * df: 3.0000000000699174
 * fx: 1.0000000002288205
 * ```
 */
export function derivativeCentered(
  f: (x: number) => number,
  x: number,
  options: DerivativeCenteredOptions = {}
): [number, number] {
  let h: number;

  if (options.h === undefined) {
    h = Math.cbrt(3 * effectiveEpsf('derivativeCentered', options.epsf));
  } else {
    if (!Number.isFinite(options.h) || options.h === 0) {
      throw new RangeError(`derivativeCentered: h must be finite and nonzero, got ${options.h}.`);
    }
    h = options.h;
  }
  h *= Math.max(1.0, Math.abs(x));

  const xp = x + h;
  const xm = x - h;
  const fp = f(xp);
  const fm = f(xm);
  const df = (fp - fm) / (xp - xm);
  const fx = (fp + fm) / 2.0;

  return [df, fx];
}

/**
 * Fornberg's recurrence for the weights of the derivatives `0..m` at `x0` on the nodes
 * `nodes[offset .. offset + count - 1]`. The weight of node `j` for the derivative of order `k`
 * is left in `c[j * (m + 1) + k]`. Internal; not part of the public API.
 *
 * @param x0 Evaluation point.
 * @param nodes Array that holds the nodes (distinct; not checked here).
 * @param offset Index of the first node in `nodes`.
 * @param count Number of nodes.
 * @param m Highest derivative order.
 * @param c Work and result array of length at least `count * (m + 1)`. It is filled with `NaN` if
 * a product of node differences leaves the range of normal doubles, since the weights would then
 * be silently wrong.
 */
function fornberg(
  x0: number,
  nodes: ArrayLike<number>,
  offset: number,
  count: number,
  m: number,
  c: Float64Array
): void {
  const s = m + 1;
  c.fill(0, 0, count * s);
  c[0] = 1;
  let c1 = 1;
  let c4 = nodes[offset] - x0;
  for (let i = 1; i < count; i++) {
    const mn = i < m ? i : m;
    const xi = nodes[offset + i];
    let c2 = 1;
    const c5 = c4;
    c4 = xi - x0;
    for (let j = 0; j < i; j++) {
      const c3 = xi - nodes[offset + j];
      c2 *= c3;
      if (j === i - 1) {
        const prev = (i - 1) * s;
        for (let k = mn; k >= 1; k--) {
          c[i * s + k] = (c1 * (k * c[prev + k - 1] - c5 * c[prev + k])) / c2;
        }
        c[i * s] = (-c1 * c5 * c[prev]) / c2;
      }
      const row = j * s;
      for (let k = mn; k >= 1; k--) {
        c[row + k] = (c4 * c[row + k] - k * c[row + k - 1]) / c3;
      }
      c[row] = (c4 * c[row]) / c3;
    }
    const size = Math.abs(c2);
    if (!(size >= MIN_NORMAL && size < Infinity)) {
      c.fill(NaN, 0, count * s);
      return;
    }
    c1 = c2;
  }
}

/**
 * Computes finite-difference weights for the derivative of a given order at an arbitrary point,
 * on arbitrary distinct nodes, with Fornberg's algorithm.
 *
 * The returned weights `w` satisfy `f^(order)(x0) ≈ Σ w[j] f(nodes[j])`, and the approximation is
 * exact for every polynomial of degree at most `nodes.size - 1`. The nodes need not be sorted or
 * equispaced, and `x0` need not be a node (with `order = 0` the weights are those of Lagrange
 * interpolation at `x0`). The weights depend only on the differences between the nodes and `x0`,
 * and the cost is `O(nodes.size² * (order + 1))`.
 *
 * **Accuracy.** Fornberg's recurrence only uses differences of nodes (no Vandermonde system is
 * solved) and is numerically stable. Against exact rational weights, on centered stencils of up
 * to 41 nodes and one-sided stencils of up to 31 equispaced nodes (derivative orders 1 and 2),
 * every weight is within `8 * eps` of the largest weight of its stencil (`eps` is the machine
 * epsilon). Textbook weights that are exactly representable, such as `[1, -2, 1]`, come out
 * exactly, and so do the other three-node cases of the benchmark. A weight whose exact value is
 * zero or is mirrored by another one is not forced to be (the center weight of the 9-node centered
 * first-derivative stencil comes out as `-3e-16`), and the relative error of a small
 * weight can be larger: up to about `125 * eps` for the outer weights of the 41-node centered
 * second-derivative stencil. This is the accuracy of the weights themselves. The accuracy of the
 * derivative of noisy data is limited by the size of the weights instead, about `eps * Σ|w[j]|`
 * times the size of the data (divided by the grid spacing to the power `order`), and `Σ|w[j]|`
 * stays small for centered stencils (8.3 for the second derivative on 41 nodes) but grows by
 * about a factor of two per node for one-sided stencils (`10.7` on 5 nodes, `7.7e2` on 13 and
 * `7.4e7` on 31 for the first derivative at the end of an equispaced grid). Wide one-sided
 * stencils therefore amplify the rounding errors of the data, whatever the algorithm; prefer
 * compact stencils (a low accuracy order) to a wide one.
 *
 * **References**
 *
 * - B. Fornberg, "Generation of finite difference formulas on arbitrarily spaced grids",
 *   Mathematics of Computation 51 (1988), 699-706.
 *
 * @param x0 Point at which the derivative is approximated. Must be finite.
 * @param nodes Positions of the nodes where the function is sampled: at least `order + 1`
 * finite and pairwise distinct numbers, in any order.
 * @param order Order of the derivative: a non-negative integer.
 * @returns A new Vector with one weight per node, in the order of `nodes`.
 * @throws {TypeError} If `x0` or `order` is not a number, or if `nodes` is not a `VectorLike`.
 * @throws {RangeError} If `x0` is not finite, if `order` is not a non-negative integer, if there
 * are fewer than `order + 1` nodes, if a node is not finite or two nodes are equal, or if the
 * weights cannot be computed in double precision because the nodes are too widely or too closely
 * spaced.
 *
 * @example
 * ```ts
 * import { weightsFornberg } from 'numerics-js/numdiff';
 *
 * // Second derivative on three equispaced nodes: the classical [1, -2, 1].
 * console.log(weightsFornberg(0, [-1, 0, 1], 2).toString());
 * // First derivative at x0 = 0.5 on the non-uniform nodes 0, 1 and 3.
 * const w = weightsFornberg(0.5, [0, 1, 3], 1);
 * console.log(w.toString());
 * // Exact for polynomials up to degree 2: the derivative of x^2 at 0.5 is 1.
 * console.log([0, 1, 3].reduce((sum, xj, j) => sum + w.get(j) * xj ** 2, 0));
 * ```
 *
 * Output:
 * ```text
 * Vector(1, -2, 1)
 * Vector(-1, 1, 0)
 * 1
 * ```
 */
export function weightsFornberg(x0: number, nodes: VectorLike, order: number): Vector {
  const who = 'weightsFornberg';
  if (typeof x0 !== 'number') {
    throw new TypeError(`${who}: x0 must be a number, got ${typeName(x0)}.`);
  }
  if (typeof order !== 'number') {
    throw new TypeError(`${who}: order must be a number, got ${typeName(order)}.`);
  }
  const x = Vector.asVector(nodes);
  if (!Number.isFinite(x0)) {
    throw new RangeError(`${who}: x0 must be finite, got ${x0}.`);
  }
  if (!Number.isInteger(order) || order < 0) {
    throw new RangeError(`${who}: order must be a non-negative integer, got ${order}.`);
  }
  const n = x.size;
  if (n < order + 1) {
    throw new RangeError(
      `${who}: ${n} nodes are too few for derivative order ${order}, at least ${order + 1} are required.`
    );
  }
  const xd = x.data;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xd[i])) {
      throw new RangeError(`${who}: nodes must be finite, got ${xd[i]} at index ${i}.`);
    }
    for (let j = 0; j < i; j++) {
      if (xd[i] === xd[j]) {
        throw new RangeError(
          `${who}: nodes must be distinct, got ${xd[i]} at indices ${j} and ${i}.`
        );
      }
    }
  }
  const s = order + 1;
  const c = new Float64Array(n * s);
  fornberg(x0, xd, 0, n, order, c);
  const w = new Vector(n);
  for (let j = 0; j < n; j++) {
    const v = c[j * s + order];
    if (!Number.isFinite(v)) {
      throw new RangeError(
        `${who}: the weights are not finite, the nodes are too widely or too closely spaced.`
      );
    }
    w.data[j] = v;
  }
  return w;
}

/** Options shared by {@link derivativeGrid} and {@link derivativeGridBanded}. */
export interface GridStencilOptions {
  /** Order `d` of the derivative: a positive integer. */
  order: number;
  /**
   * Formal order of accuracy `p` of the stencils: an even positive integer, so that the interior
   * stencils are centered. See {@link derivativeGrid} for the stencil widths.
   * @default 2
   */
  accuracy?: number;
  /**
   * Spacing of a uniform grid `x[i] = x[0] + i * h`: a positive finite number. Exactly one of `h`
   * and `x` must be given.
   */
  h?: number;
  /**
   * Positions of the grid nodes: finite and strictly increasing, as many as the data values.
   * Exactly one of `h` and `x` must be given.
   */
  x?: VectorLike;
}

/** Options for {@link derivativeGrid}. */
export interface DerivativeGridOptions extends GridStencilOptions {
  /**
   * Vector of the same size as the data that receives the result, which avoids an allocation. It
   * must be an actual `Vector` and must not be the data vector itself.
   */
  out?: Vector;
}

/**
 * Checks the options shared by the grid operators and returns the validated values.
 *
 * @param who Name of the calling routine, used as prefix of error messages.
 * @param n Number of grid points.
 * @param options Options to validate.
 * @returns Derivative order, accuracy order, spacing (`NaN` for an explicit grid) and nodes.
 */
function resolveGridOptions(
  who: string,
  n: number,
  options: GridStencilOptions
): { order: number; accuracy: number; h: number; x: Float64Array | undefined } {
  if (typeof options !== 'object' || options === null) {
    throw new TypeError(
      `${who}: options with order and h or x are required, got ${typeName(options)}.`
    );
  }
  const { order, h } = options;
  const accuracy = options.accuracy ?? 2;
  if (typeof order !== 'number') {
    throw new TypeError(`${who}: order must be a number, got ${typeName(order)}.`);
  }
  if (typeof accuracy !== 'number') {
    throw new TypeError(`${who}: accuracy must be a number, got ${typeName(accuracy)}.`);
  }
  if (h !== undefined && typeof h !== 'number') {
    throw new TypeError(`${who}: h must be a number, got ${typeName(h)}.`);
  }
  const grid = options.x === undefined ? undefined : Vector.asVector(options.x);
  if (!Number.isInteger(order) || order < 1) {
    throw new RangeError(`${who}: order must be a positive integer, got ${order}.`);
  }
  if (!Number.isInteger(accuracy) || accuracy < 2 || accuracy % 2 !== 0) {
    throw new RangeError(`${who}: accuracy must be an even positive integer, got ${accuracy}.`);
  }
  if ((h === undefined) === (grid === undefined)) {
    throw new RangeError(`${who}: exactly one of h and x must be given.`);
  }
  if (n < order + accuracy) {
    throw new RangeError(
      `${who}: ${n} grid points are too few for order ${order} and accuracy ${accuracy}, at least ${order + accuracy} are required.`
    );
  }
  if (h !== undefined) {
    if (!(h > 0 && h < Infinity)) {
      throw new RangeError(`${who}: h must be positive and finite, got ${h}.`);
    }
    return { order, accuracy, h, x: undefined };
  }
  const x = (grid as Vector).data;
  if (x.length !== n) {
    throw new RangeError(`${who}: x has ${x.length} nodes, expected ${n}.`);
  }
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(x[i])) {
      throw new RangeError(`${who}: x must be finite, got ${x[i]} at index ${i}.`);
    }
    if (i > 0 && !(x[i] > x[i - 1])) {
      throw new RangeError(
        `${who}: x must be strictly increasing, got ${x[i - 1]} and ${x[i]} at indices ${i - 1} and ${i}.`
      );
    }
  }
  return { order, accuracy, h: NaN, x };
}

/**
 * Source of the stencil of each row of a grid derivative operator. Both public grid routines read
 * their weights from here, so that the matrix and the applied operator hold the same numbers.
 * `locate(i)` leaves the stencil of row `i` in `src[off .. off + count - 1]`, for the nodes
 * `start .. start + count - 1`. Internal; not part of the public API.
 */
class GridStencils {
  /** Number of nodes of a boundary stencil, `order + accuracy`. */
  readonly nb: number;
  /** Number of nodes of an interior stencil. */
  readonly wi: number;
  /** Number of rows on each side that use a boundary stencil. */
  readonly r: number;
  start = 0;
  count = 0;
  off = 0;
  src: Float64Array;
  private readonly n: number;
  private readonly order: number;
  private readonly x: Float64Array | undefined;
  private readonly left: Float64Array;
  private readonly mid: Float64Array;
  private readonly right: Float64Array;
  private readonly work: Float64Array;
  private readonly who: string;

  constructor(
    who: string,
    n: number,
    order: number,
    accuracy: number,
    h: number,
    x: Float64Array | undefined
  ) {
    this.who = who;
    this.n = n;
    this.order = order;
    this.x = x;
    const nb = order + accuracy;
    const wi = 2 * Math.floor((order + 1) / 2) - 1 + accuracy;
    const r = (wi - 1) / 2;
    this.nb = nb;
    this.wi = wi;
    this.r = r;
    this.work = new Float64Array(nb * (order + 1));
    this.left = new Float64Array(0);
    this.mid = new Float64Array(0);
    this.right = new Float64Array(0);
    if (x === undefined) {
      // Uniform grid: weights for integer node offsets, scaled by h^order.
      const scale = h ** order;
      const nodes = Float64Array.from({ length: nb }, (_, j) => j);
      const centered = Float64Array.from({ length: wi }, (_, j) => j - r);
      this.left = new Float64Array(r * nb);
      this.right = new Float64Array(r * nb);
      this.mid = new Float64Array(wi);
      // Reflecting the grid (x -> -x) multiplies a derivative of order d by (-1)^d: even-order
      // stencils are mirror images of each other, odd-order ones mirror images with a sign flip.
      const sign = order % 2 === 0 ? 1 : -1;
      for (let q = 0; q < r; q++) {
        this.fill(this.left, q * nb, q, nodes, 0, nb, scale);
      }
      // Row n - r + q has its stencil on the last nb nodes, and is the mirror image of row
      // r - 1 - q at the start. Mirroring, instead of computing it again, makes the whole operator
      // exactly (anti)symmetric under reversal of the grid, which the recurrence only gives up to
      // rounding.
      for (let q = 0; q < r; q++) {
        for (let j = 0; j < nb; j++) {
          this.right[q * nb + j] = sign * this.left[(r - 1 - q) * nb + (nb - 1 - j)];
        }
      }
      this.fill(this.mid, 0, 0, centered, 0, wi, scale);
      // The exact centered stencil is symmetric (even order) or antisymmetric (odd order, with a
      // zero center weight); enforce it for the same reason.
      if (sign < 0) this.mid[r] = 0;
      for (let k = 1; k <= r; k++) this.mid[r + k] = sign * this.mid[r - k];
    }
    this.src = this.mid;
  }

  /** Weights of the derivative at `x0` on `nodes[offset .. offset + count - 1]`, into `dst`. */
  private fill(
    dst: Float64Array,
    at: number,
    x0: number,
    nodes: Float64Array,
    offset: number,
    count: number,
    scale: number
  ): void {
    const m = this.order;
    const s = m + 1;
    fornberg(x0, nodes, offset, count, m, this.work);
    // An `h^m` that overflowed or is subnormal would give zero or inaccurate weights.
    const usable = scale >= MIN_NORMAL && scale < Infinity;
    for (let j = 0; j < count; j++) {
      const v = usable ? this.work[j * s + m] / scale : NaN;
      if (!Number.isFinite(v)) {
        throw new RangeError(
          `${this.who}: the stencil weights are not finite, the grid spacing is too small or too large for derivative order ${m}.`
        );
      }
      dst[at + j] = v;
    }
  }

  /** Sets `start` and `count` of row `i`: rows within `r` of an end use `nb` nodes at that end, the others `wi`. */
  range(i: number): void {
    const { n, r, nb, wi } = this;
    if (i < r) {
      this.start = 0;
      this.count = nb;
    } else if (i >= n - r) {
      this.start = n - nb;
      this.count = nb;
    } else {
      this.start = i - r;
      this.count = wi;
    }
  }

  /** Selects row `i`: sets its range and leaves its weights at `src[off ...]`. */
  locate(i: number): void {
    this.range(i);
    const { n, r, nb } = this;
    if (this.x === undefined) {
      if (i < r) {
        this.src = this.left;
        this.off = i * nb;
      } else if (i >= n - r) {
        this.src = this.right;
        this.off = (i - (n - r)) * nb;
      } else {
        this.src = this.mid;
        this.off = 0;
      }
    } else {
      this.src = this.work;
      this.off = 0;
      const m = this.order;
      const s = m + 1;
      fornberg(this.x[i], this.x, this.start, this.count, m, this.work);
      // Keep only the column of the requested order, at the front of the work array.
      for (let j = 0; j < this.count; j++) {
        const v = this.work[j * s + m];
        if (!Number.isFinite(v)) {
          throw new RangeError(
            `${this.who}: the stencil weights are not finite, the grid spacing is too small or too large for derivative order ${m}.`
          );
        }
        this.work[j] = v;
      }
    }
  }
}

/**
 * Approximates a derivative of function values sampled on a 1D grid with finite differences, and
 * returns it at every grid point, as a Vector.
 *
 * The grid is uniform (`options.h`) or given by its nodes (`options.x`, which need not be
 * equispaced). The derivative of order `d = options.order` has formal accuracy
 * `p = options.accuracy` (an even number, default `2`):
 *
 * - **Interior rows** use a centered stencil of `2⌊(d + 1)/2⌋ - 1 + p` nodes, that is `d + p - 1`
 *   nodes for an even `d` and `d + p` for an odd one (3 nodes for `d = 1` or `d = 2` and `p = 2`,
 *   5 nodes for `d = 2` and `p = 4`). On a uniform grid the error is `O(h^p)` by symmetry.
 *   On a non-uniform grid, an even `d` has the formal accuracy `p - 1` of the stencil, which
 *   still gives `O(h^p)` for a smoothly stretched grid, but only `O(h^(p-1))` at a sudden change
 *   of the spacing (the usual three-point second derivative is an example).
 * - **Rows near the ends** (the first and last `(w - 1)/2` rows, where `w` is the interior
 *   width) use a one-sided stencil on the `d + p` nodes at that end of the grid, evaluated at the
 *   row's own node, so that they have the formal accuracy `p` as well. These stencils are
 *   one node wider than the interior ones for an even `d`, and the extreme ones (rows `0` and
 *   `n - 1`) reach `d + p - 1` nodes away.
 *
 * All stencils are exact for polynomials of degree at most `d + p - 1` on a uniform grid, and of
 * degree at most `w - 1` in the interior of a non-uniform one. The weights are those of
 * {@link weightsFornberg}; on a uniform grid they are computed once for integer offsets and
 * divided by `h^d`, and the interior stencil is made exactly symmetric (even `d`) or
 * antisymmetric with a zero center weight (odd `d`), which the recurrence alone gives only up to
 * rounding. At least `d + p` grid points are required.
 *
 * The result equals `D u` for the matrix `D` of {@link derivativeGridBanded} to the last bit, as
 * long as `u` is finite: the matrix product accumulates the same terms in the same order. (If
 * `u` has a `NaN`, the product also spreads it to the rows whose band, but not whose stencil,
 * contains that entry.)
 *
 * **Boundary conditions** are not part of the operator: it differentiates the data it is given,
 * with the one-sided stencils above at the ends. Dirichlet, Neumann or periodic conditions are the
 * caller's job; see the examples of {@link derivativeGridBanded}. Periodic conditions couple the
 * first and last points, which adds entries in the corners of the matrix and makes it not banded.
 *
 * On a non-uniform grid the stencils are recomputed at every call, `O(n * (d + p)² * d)`. To
 * apply the same operator many times (a right-hand side in a method of lines, say), build the
 * matrix once with {@link derivativeGridBanded} and use `BandedMatrix.mulVec`, which gives the
 * same numbers.
 *
 * @param u Function values at the grid nodes. `NaN` entries propagate to the rows whose stencil
 * contains them; an infinite entry is rejected.
 * @param options Derivative order, accuracy and grid; see {@link DerivativeGridOptions}.
 * @returns The derivative at the grid nodes: `options.out` if given, otherwise a new Vector.
 * @throws {TypeError} If `options` is not an object, if `order`, `accuracy` or `h` is not a
 * number, if `u` or `x` is not a `VectorLike`, or if `out` is given but is not a `Vector`.
 * @throws {RangeError} If `order` is not a positive integer, if `accuracy` is not an even
 * positive integer, if not exactly one of `h` and `x` is given, if `h` is not positive and
 * finite, if `x` is not finite, strictly increasing and of the size of `u`, if `u` has fewer than
 * `order + accuracy` entries or an infinite entry, if `out` has another size than `u` or is `u`,
 * or if the weights are not finite because the spacing is extremely small or large.
 *
 * @example
 * ```ts
 * import { Vector } from 'numerics-js/linalg';
 * import { derivativeGrid } from 'numerics-js/numdiff';
 *
 * // First and second derivative of sin on 21 uniform points of [0, pi], with accuracy order 4.
 * const n = 21;
 * const h = Math.PI / (n - 1);
 * const u = Vector.from(Array.from({ length: n }, (_, i) => Math.sin(i * h)));
 * const du = derivativeGrid(u, { order: 1, accuracy: 4, h });
 * const d2u = derivativeGrid(u, { order: 2, accuracy: 4, h });
 * let e1 = 0;
 * let e2 = 0;
 * for (let i = 0; i < n; i++) {
 *     e1 = Math.max(e1, Math.abs(du.get(i) - Math.cos(i * h)));
 *     e2 = Math.max(e2, Math.abs(d2u.get(i) + Math.sin(i * h)));
 * }
 * console.log(`max error of u':  ${e1.toExponential(2)}`);
 * console.log(`max error of u'': ${e2.toExponential(2)}`);
 * ```
 *
 * Output:
 * ```text
 * max error of u':  1.17e-4
 * max error of u'': 1.48e-4
 * ```
 */
export function derivativeGrid(u: VectorLike, options: DerivativeGridOptions): Vector {
  const who = 'derivativeGrid';
  const data = Vector.asVector(u);
  const n = data.size;
  const { order, accuracy, h, x } = resolveGridOptions(who, n, options);
  const { out } = options;
  if (out !== undefined) {
    if (!(out instanceof Vector)) {
      throw new TypeError(`${who}: out must be a Vector, got ${typeName(out)}.`);
    }
    if (out.size !== n) {
      throw new RangeError(`${who}: out has size ${out.size}, expected ${n}.`);
    }
    if (out === data) {
      throw new RangeError(`${who}: out must not be u.`);
    }
  }
  const ud = data.data;
  for (let i = 0; i < n; i++) {
    const v = ud[i];
    // `v - v` is 0 for every finite v and NaN for NaN and ±Infinity.
    if (v - v !== 0 && v === v) {
      throw new RangeError(`${who}: u contains an infinite entry at index ${i}, got ${v}.`);
    }
  }
  const result = out ?? new Vector(n);
  const rd = result.data;
  const stencils = new GridStencils(who, n, order, accuracy, h, x);
  for (let i = 0; i < n; i++) {
    stencils.locate(i);
    const { src, off, start, count } = stencils;
    let sum = 0;
    for (let k = 0; k < count; k++) sum += src[off + k] * ud[start + k];
    rd[i] = sum;
  }
  return result;
}

/**
 * Builds the matrix `D` of the grid derivative operator of {@link derivativeGrid}, so that
 * `d = D u`, as a {@link BandedMatrix}.
 *
 * The stencils are those of {@link derivativeGrid}: `D.mulVec(u)` equals
 * `derivativeGrid(u, options)` to the last bit for finite `u` (see there for the width of the
 * stencils, the accuracy and the grid, and for the treatment of `NaN`). The grid has `n` points,
 * given by `options.x` (which must then have `n` nodes) or by `n` and the spacing `options.h`.
 *
 * **Bandwidth.** The matrix has `kl = ku = d + p - 1` (clamped to `n - 1`), where `d` is the
 * derivative order and `p` the accuracy, and this is the smallest band that holds all its nonzero
 * entries: the first and last rows are one-sided stencils on `d + p` nodes, which reach `d + p - 1`
 * columns away from the diagonal, further than the interior stencils (`(d + p - 2) / 2` or
 * `(d + p - 1) / 2` columns). The interior rows alone would fit in a narrower band, so the two
 * ends determine it: `kl = ku = 3` for the second derivative with `p = 2`, for example, although
 * its interior is tridiagonal. A caller that replaces the end rows by boundary conditions can
 * work with a narrower band, but only as far as the rows it keeps allow: with `r = (w - 1)/2` the
 * number of one-sided rows per end, dropping the first and last row leaves the band `r` if
 * `r = 1` (the 3-point second derivative: `kl = ku = 1`) and `d + p - 2` if `r >= 2`
 * (`p = 4`: `kl = ku = 4` for the second derivative, against 5 for the whole matrix), because
 * row 1 is still a wide one-sided row. To get the interior band throughout, drop all `r` rows at
 * each end. The matrix is not symmetric in general, not even for the second derivative on a
 * uniform grid, because of the end rows.
 *
 * For the system `dy/dt = D y`, the result is the Jacobian that `ode.trBdf2AdaptiveBanded` needs:
 * pass `kl: D.kl`, `ku: D.ku` and a `jac` that copies it into the matrix `J` that the solver
 * provides, `(t, y, J) => { J.data.set(D.data); return J; }`. Do not return `D` itself, as in
 * `jac: () => D`: the solver reads `J`, which would stay zero. For a dense matrix, use
 * `D.toMatrix()`.
 *
 * **Boundary conditions** are the caller's job. The second example imposes Dirichlet values by
 * dropping the end rows; the third imposes zero flux (Neumann, `u_x = 0`) by replacing them with
 * the ghost-point form, which stays within the band returned here. That recipe is for the
 * second-order operator (`order: 2`, `accuracy: 2`), whose interior rows are 3-point stencils;
 * for a higher `accuracy` the boundary rows must be wider too, to keep the order of the
 * interior, and the recipe does not provide them.
 *
 * **Periodic boundaries** are not supported: they add entries in the corners of the matrix, which
 * is then not banded. **2D grids** are not covered either; a Laplacian on an `nx` by `ny` grid
 * is assembled from the 1D matrices in the last example.
 *
 * @param n Number of grid points: an integer of at least `order + accuracy`.
 * @param options Derivative order, accuracy and grid; see {@link GridStencilOptions}.
 * @returns A new `n x n` `BandedMatrix`.
 * @throws {TypeError} If `n`, `order`, `accuracy` or `h` is not a number, if `options` is not an
 * object, or if `x` is not a `VectorLike`.
 * @throws {RangeError} If `n` is not an integer of at least `order + accuracy`, if `order` is not
 * a positive integer, if `accuracy` is not an even positive integer, if not exactly one of `h`
 * and `x` is given, if `h` is not positive and finite, if `x` is not finite, strictly increasing
 * and of length `n`, or if the weights are not finite because the spacing is extremely small or
 * large.
 *
 * @example
 * ```ts
 * import { derivativeGridBanded } from 'numerics-js/numdiff';
 *
 * // Second-derivative matrix on 6 uniform points (h = 1) with accuracy 2.
 * const D = derivativeGridBanded(6, { order: 2, h: 1 });
 * console.log(`kl = ${D.kl}, ku = ${D.ku}`);
 * for (const row of D.toMatrix().toArray()) console.log(row.join(' '));
 * ```
 *
 * Output:
 * ```text
 * kl = 3, ku = 3
 * 2 -5 4 -1 0 0
 * 1 -2 1 0 0 0
 * 0 1 -2 1 0 0
 * 0 0 1 -2 1 0
 * 0 0 0 1 -2 1
 * 0 0 -1 4 -5 2
 * ```
 *
 * @example
 * ```ts
 * import { Vector } from 'numerics-js/linalg';
 * import { derivativeGridBanded } from 'numerics-js/numdiff';
 * import {
 *     trBdf2AdaptiveBanded,
 *     type BandedJacobianFunction,
 *     type DerivativeFunction,
 * } from 'numerics-js/ode';
 *
 * // Method of lines for the heat equation u_t = nu u_xx on (0, 1), u(0) = u(1) = 0,
 * // u(x, 0) = sin(pi x), on n = 101 points. The unknowns are the n - 2 interior values.
 * const n = 101;
 * const m = n - 2;
 * const nu = 0.01;
 * const h = 1 / (n - 1);
 * const D = derivativeGridBanded(n, { order: 2, h });
 * console.log(`operator band: kl = ${D.kl}, ku = ${D.ku}`);
 *
 * // Dirichlet conditions: the end rows of D (the only ones wider than the interior stencil)
 * // are not used, and the interior rows are tridiagonal, so the Jacobian band is kl = ku = 1.
 * const full = new Vector(n); // values on the whole grid, the end values stay 0
 * const du = new Vector(n);
 * const f: DerivativeFunction = (_t, y, out) => {
 *     full.data.set(y.data, 1);
 *     D.mulVec(full, du);
 *     for (let i = 0; i < m; i++) out.data[i] = nu * du.data[i + 1];
 *     return out;
 * };
 * const jac: BandedJacobianFunction = (_t, _y, J) => {
 *     for (let i = 0; i < m; i++) {
 *         for (let j = Math.max(0, i - 1); j <= Math.min(m - 1, i + 1); j++) {
 *             J.set(i, j, nu * D.get(i + 1, j + 1));
 *         }
 *     }
 *     return J;
 * };
 * const y0 = Array.from({ length: m }, (_, i) => Math.sin(Math.PI * (i + 1) * h));
 * const result = trBdf2AdaptiveBanded(f, 0, 1, y0, { atol: 1e-8, rtol: 1e-6, kl: 1, ku: 1, jac });
 *
 * const decay = Math.exp(-nu * Math.PI ** 2);
 * let maxError = 0;
 * y0.forEach((y, i) => {
 *     maxError = Math.max(maxError, Math.abs(result.y.get(result.y.rows - 1, i) - decay * y));
 * });
 * console.log({ success: result.success, steps: result.t.size - 1, maxError });
 * ```
 *
 * Output:
 * ```text
 * operator band: kl = 3, ku = 3
 * { success: true, steps: 6, maxError: 0.000005198328542510566 }
 * ```
 *
 * @example
 * ```ts
 * import { BandedMatrix } from 'numerics-js/linalg';
 * import { derivativeGridBanded } from 'numerics-js/numdiff';
 * import {
 *     trBdf2AdaptiveBanded,
 *     type BandedJacobianFunction,
 *     type DerivativeFunction
 * } from 'numerics-js/ode';
 *
 * // Heat equation u_t = nu u_xx on (0, 1) with zero flux, u_x(0) = u_x(1) = 0, and
 * // u(x, 0) = cos(pi x), on n = 101 points. All n values are unknowns.
 * const n = 101;
 * const nu = 0.1;
 * const h = 1 / (n - 1);
 * const D = derivativeGridBanded(n, { order: 2, h });
 *
 * // L = nu * D with the two end rows replaced by the ghost-point form u_xx ~ 2 (u_1 - u_0) / h^2
 * // at x = 0 and 2 (u_{n-2} - u_{n-1}) / h^2 at x = 1. L has the band of D, so BandedMatrix.set
 * // would throw a RangeError for an entry outside it.
 * const L = new BandedMatrix(n, D.kl, D.ku);
 * for (let i = 1; i < n - 1; i++) {
 *     for (let j = i - 1; j <= i + 1; j++) L.set(i, j, nu * D.get(i, j));
 * }
 * const c = (2 * nu) / h ** 2;
 * L.set(0, 0, -c).set(0, 1, c);
 * L.set(n - 1, n - 2, c).set(n - 1, n - 1, -c);
 *
 * // The rows that were replaced are tighter than the ones they replace: the band that is
 * // actually used is tridiagonal, and that is the band to hand to the solver.
 * let kl = 0;
 * let ku = 0;
 * for (let i = 0; i < n; i++) {
 *     for (let j = 0; j < n; j++) {
 *         if (L.get(i, j) !== 0) {
 *             kl = Math.max(kl, i - j);
 *             ku = Math.max(ku, j - i);
 *         }
 *     }
 * }
 * console.log(`operator band: kl = ${D.kl}, ku = ${D.ku}; band in use: kl = ${kl}, ku = ${ku}`);
 *
 * const f: DerivativeFunction = (_t, y, out) => L.mulVec(y, out);
 * const jac: BandedJacobianFunction = (_t, _y, J) => {
 *     for (let i = 0; i < n; i++) {
 *         for (let j = Math.max(0, i - kl); j <= Math.min(n - 1, i + ku); j++) J.set(i, j, L.get(i, j));
 *     }
 *     return J;
 * };
 * const y0 = Array.from({ length: n }, (_, i) => Math.cos(Math.PI * i * h));
 * const result = trBdf2AdaptiveBanded(f, 0, 1, y0, { atol: 1e-8, rtol: 1e-6, kl, ku, jac });
 *
 * const decay = Math.exp(-nu * Math.PI ** 2);
 * let maxError = 0;
 * y0.forEach((y, i) => {
 *     maxError = Math.max(maxError, Math.abs(result.y.get(result.y.rows - 1, i) - decay * y));
 * });
 * console.log(`success: ${result.success}, steps: ${result.t.size - 1}`);
 * console.log(`max error vs exp(-nu pi^2 t) cos(pi x): ${maxError.toExponential(2)}`);
 * ```
 *
 * Output:
 * ```text
 * operator band: kl = 3, ku = 3; band in use: kl = 1, ku = 1
 * success: true, steps: 39
 * max error vs exp(-nu pi^2 t) cos(pi x): 1.98e-5
 * ```
 *
 * @example
 * ```ts
 * import { BandedMatrix } from 'numerics-js/linalg';
 * import { derivativeGridBanded } from 'numerics-js/numdiff';
 *
 * // Five-point Laplacian on the interior of a (mx + 2) x (my + 2) grid of the unit square, with
 * // zero Dirichlet values on the boundary. The unknowns are numbered row by row,
 * // k = i + mx * j for the node (i + 1, j + 1), so the neighbours in y are mx places away.
 * const mx = 20;
 * const my = 15;
 * const hx = 1 / (mx + 1);
 * const hy = 1 / (my + 1);
 * const Dx = derivativeGridBanded(mx + 2, { order: 2, h: hx });
 * const Dy = derivativeGridBanded(my + 2, { order: 2, h: hy });
 * // The interior rows of the 3-point operators are tridiagonal; the wider end rows are replaced
 * // by the boundary condition, so they are never read. The band is mx.
 * const L = new BandedMatrix(mx * my, mx, mx);
 * for (let j = 0; j < my; j++) {
 *     for (let i = 0; i < mx; i++) {
 *         const k = i + mx * j;
 *         for (let di = -1; di <= 1; di++) {
 *             if (i + di >= 0 && i + di < mx) {
 *                 L.set(k, k + di, L.get(k, k + di) + Dx.get(i + 1, i + 1 + di));
 *             }
 *         }
 *         for (let dj = -1; dj <= 1; dj++) {
 *             if (j + dj >= 0 && j + dj < my) {
 *                 L.set(k, k + dj * mx, L.get(k, k + dj * mx) + Dy.get(j + 1, j + 1 + dj));
 *             }
 *         }
 *     }
 * }
 * // The discrete sine mode u = sin(pi x) sin(2 pi y) is an exact eigenvector of L, with the
 * // eigenvalue -(2 - 2 cos(pi hx)) / hx^2 - (2 - 2 cos(2 pi hy)) / hy^2.
 * const lambda =
 *     -(2 - 2 * Math.cos(Math.PI * hx)) / hx ** 2 - (2 - 2 * Math.cos(2 * Math.PI * hy)) / hy ** 2;
 * const u = new Float64Array(mx * my);
 * for (let j = 0; j < my; j++) {
 *     for (let i = 0; i < mx; i++) {
 *         u[i + mx * j] = Math.sin(Math.PI * (i + 1) * hx) * Math.sin(2 * Math.PI * (j + 1) * hy);
 *     }
 * }
 * const Lu = L.mulVec(u);
 * let maxError = 0;
 * u.forEach((v, k) => {
 *     maxError = Math.max(maxError, Math.abs(Lu.get(k) - lambda * v));
 * });
 * // The continuous eigenvalue is -5 pi^2 = -49.35; the difference is the O(h^2) truncation error.
 * console.log(`unknowns: ${mx * my}, kl = ${L.kl}, ku = ${L.ku}`);
 * console.log(`eigenvalue: ${lambda.toFixed(2)} (exact -5 pi^2 = ${(-5 * Math.PI ** 2).toFixed(2)})`);
 * console.log(`max |L u - lambda u|: ${maxError.toExponential(1)}`);
 * ```
 *
 * Output:
 * ```text
 * unknowns: 300, kl = 20, ku = 20
 * eigenvalue: -48.82 (exact -5 pi^2 = -49.35)
 * max |L u - lambda u|: 4.1e-13
 * ```
 */
export function derivativeGridBanded(n: number, options: GridStencilOptions): BandedMatrix {
  const who = 'derivativeGridBanded';
  if (typeof n !== 'number') {
    throw new TypeError(`${who}: n must be a number, got ${typeName(n)}.`);
  }
  if (!Number.isInteger(n) || n < 1) {
    throw new RangeError(`${who}: n must be a positive integer, got ${n}.`);
  }
  const { order, accuracy, h, x } = resolveGridOptions(who, n, options);
  const stencils = new GridStencils(who, n, order, accuracy, h, x);
  const nb = stencils.nb;
  // First pass: the stencils and the smallest band that holds their nonzero entries.
  const rows = new Float64Array(n * nb);
  let kl = 0;
  let ku = 0;
  for (let i = 0; i < n; i++) {
    stencils.locate(i);
    const { src, off, start, count } = stencils;
    for (let k = 0; k < count; k++) {
      const v = src[off + k];
      rows[i * nb + k] = v;
      if (v !== 0) {
        const j = start + k;
        if (i - j > kl) kl = i - j;
        if (j - i > ku) ku = j - i;
      }
    }
  }
  const D = new BandedMatrix(n, kl, ku);
  const band = D.data;
  const ldab = D.ldab;
  for (let i = 0; i < n; i++) {
    stencils.range(i);
    const { start, count } = stencils;
    for (let k = 0; k < count; k++) {
      const j = start + k;
      const v = rows[i * nb + k];
      // Entries outside the band are exactly zero by construction of the band.
      if (v !== 0) band[D.ku + i - j + j * ldab] = v;
    }
  }
  return D;
}
