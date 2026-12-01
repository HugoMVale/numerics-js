import { describe, expect, it } from 'vitest';
import { BandedMatrix } from '../src/linalg/BandedMatrix.js';
import { Vector } from '../src/linalg/Vector.js';
import { derivativeGridBanded } from '../src/numdiff.js';
import { trBdf2Adaptive, trBdf2AdaptiveBanded } from '../src/ode/trBdf2Adaptive.js';
import type {
  BandedJacobianFunction,
  DerivativeFunction,
  JacobianFunction
} from '../src/ode/types.js';

/** True band of the block of `D` made of the rows and columns `1 .. n - 2` (Dirichlet ends). */
function interiorBand(D: ReturnType<typeof derivativeGridBanded>) {
  const n = D.n;
  let kl = 0;
  let ku = 0;
  for (let i = 1; i < n - 1; i++) {
    for (let j = 1; j < n - 1; j++) {
      if (D.get(i, j) !== 0) {
        kl = Math.max(kl, i - j);
        ku = Math.max(ku, j - i);
      }
    }
  }
  return { kl, ku };
}

/** Fisher-KPP u_t = nu u_xx + u (1 - u) on (0, 1), u(0) = 1, u(1) = 0, as a method-of-lines problem. */
function fisherKpp(n: number, accuracy: number) {
  const nu = 1e-4;
  const h = 1 / (n - 1);
  const m = n - 2;
  const D = derivativeGridBanded(n, { order: 2, accuracy, h });
  const { kl, ku } = interiorBand(D);
  const full = new Vector(n);
  const du = new Vector(n);
  const f: DerivativeFunction = (_t, y, out) => {
    full.data.set(y.data, 1);
    full.data[0] = 1;
    full.data[n - 1] = 0;
    D.mulVec(full, du);
    for (let i = 0; i < m; i++) out.data[i] = nu * du.data[i + 1] + y.data[i] * (1 - y.data[i]);
    return out;
  };
  const jac: BandedJacobianFunction = (_t, y, J) => {
    for (let i = 0; i < m; i++) {
      for (let j = Math.max(0, i - kl); j <= Math.min(m - 1, i + ku); j++) {
        J.set(i, j, nu * D.get(i + 1, j + 1));
      }
      J.set(i, i, J.get(i, i) + 1 - 2 * y.data[i]);
    }
    return J;
  };
  const dense = D.toMatrix();
  const jacDense: JacobianFunction = (_t, y, J) => {
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) {
        const v = dense.get(i + 1, j + 1);
        if (v !== 0) J.set(i, j, nu * v);
      }
      J.set(i, i, J.get(i, i) + 1 - 2 * y.data[i]);
    }
    return J;
  };
  const y0 = Array.from({ length: m }, (_, i) => 1 / (1 + Math.exp(((i + 1) * h - 0.1) / 0.02)));
  return { D, f, jac, jacDense, y0, kl, ku, m };
}

const lastRow = (r: { y: { data: Float64Array; rows: number; cols: number } }) =>
  r.y.data.slice((r.y.rows - 1) * r.y.cols);

describe('method of lines with derivativeGridBanded and trBdf2Adaptive', () => {
  it('heat equation: the exact decay of the sine mode, with the operator as banded Jacobian', () => {
    const n = 101;
    const m = n - 2;
    const nu = 0.01;
    const h = 1 / (n - 1);
    const D = derivativeGridBanded(n, { order: 2, h });
    expect([D.kl, D.ku]).toEqual([3, 3]);
    expect(interiorBand(D)).toEqual({ kl: 1, ku: 1 });
    const full = new Vector(n);
    const du = new Vector(n);
    const f: DerivativeFunction = (_t, y, out) => {
      full.data.set(y.data, 1);
      D.mulVec(full, du);
      for (let i = 0; i < m; i++) out.data[i] = nu * du.data[i + 1];
      return out;
    };
    const jac: BandedJacobianFunction = (_t, _y, J) => {
      for (let i = 0; i < m; i++) {
        for (let j = Math.max(0, i - 1); j <= Math.min(m - 1, i + 1); j++) {
          J.set(i, j, nu * D.get(i + 1, j + 1));
        }
      }
      return J;
    };
    const y0 = Array.from({ length: m }, (_, i) => Math.sin(Math.PI * (i + 1) * h));
    const r = trBdf2AdaptiveBanded(f, 0, 1, y0, { atol: 1e-8, rtol: 1e-6, kl: 1, ku: 1, jac });
    expect(r.success).toBe(true);
    const decay = Math.exp(-nu * Math.PI ** 2);
    const y = lastRow(r);
    let err = 0;
    for (let i = 0; i < m; i++) err = Math.max(err, Math.abs(y[i] - decay * y0[i]));
    expect(err).toBeLessThan(1e-5);
  });

  for (const accuracy of [2, 4]) {
    describe(`Fisher-KPP, n = 201, accuracy ${accuracy}`, () => {
      const prob = fisherKpp(201, accuracy);
      const opts = { atol: 1e-6, rtol: 1e-4 };

      it('needs a band no wider than the operator, and the true band of the interior block', () => {
        // Dirichlet ends drop rows 0 and n - 1. For accuracy 2 the remaining rows are the 3-point
        // interior stencils (band 1); for accuracy >= 4 rows 1 and n - 2 are still one-sided rows
        // on 2 + accuracy nodes, which reach 2 + accuracy - 2 = accuracy places from the diagonal.
        const expected = accuracy === 2 ? 1 : accuracy;
        expect([prob.kl, prob.ku]).toEqual([expected, expected]);
        expect([prob.D.kl, prob.D.ku]).toEqual([accuracy + 1, accuracy + 1]);
      });

      const analytic = trBdf2AdaptiveBanded(prob.f, 0, 30, prob.y0, {
        ...opts,
        kl: prob.kl,
        ku: prob.ku,
        jac: prob.jac
      });

      it('runs banded with the analytic Jacobian and reaches the end', () => {
        expect(analytic.success).toBe(true);
        const y = lastRow(analytic);
        // The front has moved right from x = 0.1: u is near 1 on the left and 0 on the right.
        expect(y[0]).toBeGreaterThan(0.99);
        expect(y[y.length - 1]).toBeLessThan(1e-3);
      });

      it('gives the same solution as the dense Jacobian built from toMatrix(), to rounding', () => {
        const dense = trBdf2Adaptive(prob.f, 0, 30, prob.y0, { ...opts, jac: prob.jacDense });
        const a = lastRow(analytic);
        const b = lastRow(dense);
        for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(1e-10);
      });

      it('agrees with the finite-difference banded Jacobian of the same band', () => {
        const fd = trBdf2AdaptiveBanded(prob.f, 0, 30, prob.y0, {
          ...opts,
          kl: prob.kl,
          ku: prob.ku
        });
        const a = lastRow(analytic);
        const b = lastRow(fd);
        for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(1e-8);
        // The analytic Jacobian costs no evaluations of f; the differenced one does.
        expect(fd.evaluations).toBeGreaterThan(analytic.evaluations);
      });

      it('a declared band that is too narrow is caught by BandedMatrix.set', () => {
        const narrow = Math.max(prob.kl - 1, 0);
        expect(() =>
          trBdf2AdaptiveBanded(prob.f, 0, 1, prob.y0, {
            ...opts,
            kl: narrow,
            ku: narrow,
            jac: prob.jac
          })
        ).toThrow(RangeError);
      });
    });
  }
});

describe('Neumann boundary conditions for the 1D heat equation (recipe of derivativeGridBanded)', () => {
  const n = 101;
  const nu = 0.1;
  const h = 1 / (n - 1);
  const D = derivativeGridBanded(n, { order: 2, h });

  // L = nu * D with the end rows replaced by the ghost-point form.
  const L = new BandedMatrix(n, D.kl, D.ku);
  for (let i = 1; i < n - 1; i++) {
    for (let j = i - 1; j <= i + 1; j++) L.set(i, j, nu * D.get(i, j));
  }
  const c = (2 * nu) / h ** 2;
  L.set(0, 0, -c).set(0, 1, c);
  L.set(n - 1, n - 2, c).set(n - 1, n - 1, -c);

  it('the modified rows stay inside the band of the operator, and the band in use is tridiagonal', () => {
    // BandedMatrix.set throws a RangeError outside the band, so building L above already checks
    // the first claim; the second is the band that is handed to the solver.
    let kl = 0;
    let ku = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (L.get(i, j) !== 0) {
          kl = Math.max(kl, i - j);
          ku = Math.max(ku, j - i);
        }
      }
    }
    expect([D.kl, D.ku]).toEqual([3, 3]);
    expect([kl, ku]).toEqual([1, 1]);
  });

  it('the solution matches exp(-nu pi^2 t) cos(pi x) and the solver succeeds', () => {
    const f: DerivativeFunction = (_t, y, out) => L.mulVec(y, out);
    const jac: BandedJacobianFunction = (_t, _y, J) => {
      for (let i = 0; i < n; i++) {
        for (let j = Math.max(0, i - 1); j <= Math.min(n - 1, i + 1); j++) J.set(i, j, L.get(i, j));
      }
      return J;
    };
    const y0 = Array.from({ length: n }, (_, i) => Math.cos(Math.PI * i * h));
    const r = trBdf2AdaptiveBanded(f, 0, 1, y0, { atol: 1e-8, rtol: 1e-6, kl: 1, ku: 1, jac });
    expect(r.success).toBe(true);
    const decay = Math.exp(-nu * Math.PI ** 2);
    const y = lastRow(r);
    let err = 0;
    for (let i = 0; i < n; i++) err = Math.max(err, Math.abs(y[i] - decay * y0[i]));
    expect(err).toBeLessThan(5e-5);
    expect(err).toBeGreaterThan(1e-6); // the O(h^2) error is really there, not a vacuous bound
    // Zero flux conserves the mean (trapezoid rule): the decay of the cos mode keeps it at 0.
    let mean = 0;
    for (let i = 0; i < n; i++) mean += (i === 0 || i === n - 1 ? 0.5 : 1) * y[i] * h;
    expect(Math.abs(mean)).toBeLessThan(1e-6);
  });
});
