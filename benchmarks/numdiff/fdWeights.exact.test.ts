import { describe, expect, it } from 'vitest';
import { Vector } from '../../src/linalg/Vector.js';
import { derivativeGrid, derivativeGridBanded, weightsFornberg } from '../../src/numdiff.js';
import fixtures from './fdWeights.exact.json' with { type: 'json' };

const EPS = Number.EPSILON;

/** Largest `|a[j] - b[j]|` relative to `max|b|`. */
function normwise(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let diff = 0;
  let ref = 0;
  for (let j = 0; j < b.length; j++) {
    diff = Math.max(diff, Math.abs(a[j] - b[j]));
    ref = Math.max(ref, Math.abs(b[j]));
  }
  return diff / ref;
}

/** Largest `|a[j] - b[j]| / |b[j]|` over the nonzero entries of `b`. */
function entrywise(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let worst = 0;
  for (let j = 0; j < b.length; j++) {
    if (b[j] !== 0) worst = Math.max(worst, Math.abs(a[j] - b[j]) / Math.abs(b[j]));
  }
  return worst;
}

describe('weightsFornberg vs exact rational weights (fractions, Vandermonde, sympy)', () => {
  for (const c of fixtures.weights) {
    it(`${c.id}: derivative order ${c.order} at ${c.x0} on ${c.nodes.length} nodes`, () => {
      const w = weightsFornberg(c.x0, c.nodes, c.order);
      // Every weight is within a few eps of the largest weight; the exactly representable
      // ones of the three-node cases are reproduced to the last bit (tested below).
      expect(normwise(w.data, c.weights)).toBeLessThanOrEqual(4 * EPS);
      expect(entrywise(w.data, c.weights)).toBeLessThanOrEqual(8 * EPS);
    });
  }

  it('returns the exactly representable textbook weights to the last bit', () => {
    const exact = fixtures.weights.filter((c) => c.representable && c.nodes.length <= 5);
    expect(exact.length).toBeGreaterThanOrEqual(10);
    for (const c of exact) {
      const w = weightsFornberg(c.x0, c.nodes, c.order);
      expect(Array.from(w.data), c.id).toEqual(c.weights);
    }
  });
});

describe('weightsFornberg accuracy for wide stencils', () => {
  for (const kind of ['central', 'forward'] as const) {
    it(`${kind} stencils: error within 8 eps of the largest weight`, () => {
      const cases = fixtures.large.filter((c) => c.kind === kind);
      expect(cases.length).toBeGreaterThanOrEqual(40);
      let worstNorm = 0;
      let worstEntry = 0;
      for (const c of cases) {
        const nodes = Array.from({ length: c.nodes }, (_, j) =>
          kind === 'central' ? j - (c.nodes - 1) / 2 : j
        );
        const w = weightsFornberg(0, nodes, c.order);
        worstNorm = Math.max(worstNorm, normwise(w.data, c.weights) / EPS);
        worstEntry = Math.max(worstEntry, entrywise(w.data, c.weights) / EPS);
      }
      // Documented in the docstring of weightsFornberg (measured: 7.6 and 124 for the centered
      // stencils up to 41 nodes, 1.9 and 3.0 for the one-sided ones up to 31 nodes).
      expect(worstNorm).toBeLessThanOrEqual(8);
      expect(worstEntry).toBeLessThanOrEqual(kind === 'central' ? 200 : 8);
    });
  }

  it('the sum of the absolute weights grows fast for one-sided and slowly for centered stencils', () => {
    const sumAbs = (id: string) =>
      fixtures.large.find((c) => c.id === id)!.weights.reduce((s, v) => s + Math.abs(v), 0);
    expect(sumAbs('central_d2_n41')).toBeLessThan(9);
    expect(sumAbs('forward_d1_n13')).toBeGreaterThan(700);
    expect(sumAbs('forward_d1_n31')).toBeGreaterThan(7e7);
  });
});

describe('derivativeGridBanded and derivativeGrid vs exact operators', () => {
  for (const c of fixtures.operators) {
    const options = {
      order: c.order,
      accuracy: c.accuracy,
      ...('h' in c ? { h: c.h as number } : { x: (c as { x: number[] }).x })
    };
    describe(`${c.id} (n = ${c.n}, d = ${c.order}, p = ${c.accuracy})`, () => {
      const D = derivativeGridBanded(c.n, options);

      it('has the exact entries of the operator', () => {
        const dense = D.toMatrix();
        let worst = 0;
        for (let i = 0; i < c.n; i++) {
          // The relative error is measured against the largest entry of the row.
          const row = c.matrix[i];
          const scale = Math.max(...row.map(Math.abs));
          for (let j = 0; j < c.n; j++) {
            worst = Math.max(worst, Math.abs(dense.get(i, j) - row[j]) / scale);
            if (row[j] === 0) expect(dense.get(i, j)).toBe(0);
          }
        }
        expect(worst).toBeLessThanOrEqual(16 * EPS);
      });

      it('has the true bandwidth of the exact operator', () => {
        expect(D.kl).toBe(Math.min(c.kl, c.n - 1));
        expect(D.ku).toBe(Math.min(c.ku, c.n - 1));
        // Smallest band: the exact operator has nonzero entries on the last sub- and superdiagonal.
        expect(c.kl).toBe(c.order + c.accuracy - 1);
        expect(c.ku).toBe(c.order + c.accuracy - 1);
      });

      it('applies like the exact operator', () => {
        const du = derivativeGrid(c.u, options);
        expect(normwise(du.data, c.du)).toBeLessThanOrEqual(64 * EPS);
        // The applied and the matrix forms are the same numbers to the last bit.
        expect(Array.from(D.mulVec(Vector.from(c.u)).data)).toEqual(Array.from(du.data));
      });
    });
  }
});
