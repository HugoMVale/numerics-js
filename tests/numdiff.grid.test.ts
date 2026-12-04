import { describe, expect, it } from 'vitest';
import { Vector } from '../src/linalg/Vector.js';
import { BandedMatrix } from '../src/linalg/BandedMatrix.js';
import { derivativeGrid, derivativeGridBanded, weightsFornberg } from '../src/numdiff.js';
import { vectorLikeForms } from './vectorLikeForms.js';

const EPS = Number.EPSILON;

/** Rows `i < r` and `i >= n - r` use end stencils of `d + p` nodes, the others `w` nodes. */
function stencilInfo(d: number, p: number) {
  const nb = d + p;
  const w = 2 * Math.floor((d + 1) / 2) - 1 + p;
  return { nb, w, r: (w - 1) / 2 };
}

/** Derivative of order `d` of `f(x) = exp(x/2) sin(2x + 0.3)`, from the complex form. */
function fExact(x: number, d: number): number {
  const a = 0.5;
  const b = 2;
  const mod = Math.hypot(a, b);
  return Math.exp(a * x) * mod ** d * Math.sin(b * x + 0.3 + d * Math.atan2(b, a));
}

const uniformGrid = (m: number) => Array.from({ length: m }, (_, i) => i / (m - 1));
const stretchedGrid = (m: number) =>
  uniformGrid(m).map((s) => (Math.exp(2 * s) - 1) / (Math.exp(2) - 1));
/** Spacing `1 / (2k)` on [0, 1/2] and `1 / (16k)` on [1/2, 1]: a sudden refinement by a factor 8. */
function suddenGrid(k: number): number[] {
  const x: number[] = [];
  for (let i = 0; i < k; i++) x.push(i / (2 * k));
  for (let i = 0; i <= 4 * k; i++) x.push(0.5 + i / (16 * k));
  return x;
}

/** Errors of `derivativeGrid` against the exact derivative of `fExact`, by group of rows. */
function gridErrors(x: number[], d: number, p: number, useH: boolean) {
  const n = x.length;
  const u = x.map((xi) => fExact(xi, 0));
  const options = useH ? { order: d, accuracy: p, h: x[1] - x[0] } : { order: d, accuracy: p, x };
  const du = derivativeGrid(u, options);
  const { r } = stencilInfo(d, p);
  let interior = 0;
  let left = 0;
  let right = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.abs(du.get(i) - fExact(x[i], d));
    if (i < r) left = Math.max(left, e);
    else if (i >= n - r) right = Math.max(right, e);
    else interior = Math.max(interior, e);
  }
  return { interior, left, right, all: Math.max(interior, left, right) };
}

/** Observed order from the last two grids of a refinement sequence. */
function observedOrder(
  make: (m: number) => number[],
  sizes: number[],
  d: number,
  p: number,
  useH: boolean,
  key: 'interior' | 'left' | 'right' | 'all'
): number {
  const coarse = gridErrors(make(sizes[sizes.length - 2]), d, p, useH)[key];
  const fine = gridErrors(make(sizes[sizes.length - 1]), d, p, useH)[key];
  return Math.log2(coarse / fine);
}

describe('weightsFornberg', () => {
  it('returns the textbook weights that are exactly representable', () => {
    expect(Array.from(weightsFornberg(0, [-1, 0, 1], 2).data)).toEqual([1, -2, 1]);
    expect(Array.from(weightsFornberg(0, [-1, 0, 1], 1).data)).toEqual([-0.5, 0, 0.5]);
    // First derivative, forward and backward, second order.
    expect(Array.from(weightsFornberg(0, [0, 1, 2], 1).data)).toEqual([-1.5, 2, -0.5]);
    expect(Array.from(weightsFornberg(0, [-2, -1, 0], 1).data)).toEqual([0.5, -2, 1.5]);
    // First-order forward and backward differences.
    expect(Array.from(weightsFornberg(0, [0, 1], 1).data)).toEqual([-1, 1]);
    expect(Array.from(weightsFornberg(0, [-1, 0], 1).data)).toEqual([-1, 1]);
    // Second derivative, one-sided, first order... and the forward one of order 2.
    expect(Array.from(weightsFornberg(0, [0, 1, 2, 3], 2).data)).toEqual([2, -5, 4, -1]);
  });

  it('returns the fourth-order weights to rounding', () => {
    const w2 = weightsFornberg(0, [-2, -1, 0, 1, 2], 2);
    const ref2 = [-1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12];
    ref2.forEach((v, j) => expect(Math.abs(w2.get(j) - v)).toBeLessThanOrEqual(2 * EPS * 2.5));
    const w1 = weightsFornberg(0, [-2, -1, 0, 1, 2], 1);
    const ref1 = [1 / 12, -2 / 3, 0, 2 / 3, -1 / 12];
    ref1.forEach((v, j) => expect(Math.abs(w1.get(j) - v)).toBeLessThanOrEqual(2 * EPS));
  });

  it('with order 0 gives the weights of Lagrange interpolation', () => {
    const w = weightsFornberg(0.5, [0, 1], 0);
    expect(Array.from(w.data)).toEqual([0.5, 0.5]);
    // At a node, the weight vector is the unit vector.
    expect(Array.from(weightsFornberg(1, [0, 1, 3], 0).data, (v) => v + 0)).toEqual([0, 1, 0]);
  });

  it('does not depend on the order of the nodes, and is translation invariant', () => {
    const a = weightsFornberg(0.3, [0, 0.5, 1.25, 3], 2);
    const b = weightsFornberg(0.3, [1.25, 3, 0, 0.5], 2);
    const order = [2, 3, 0, 1]; // b[j] belongs to nodes[order[j]] of a
    order.forEach((src, j) => expect(b.get(j)).toBeCloseTo(a.get(src), 12));
    const shifted = weightsFornberg(1000.3, [1000, 1000.5, 1001.25, 1003], 2);
    shifted.data.forEach((v, j) => expect(v).toBeCloseTo(a.get(j), 6));
  });

  it('is exact for polynomials up to degree nodes.size - 1, at a point that is not a node', () => {
    const nodes = [-0.7, 0.1, 0.4, 1.3, 2.2];
    for (let order = 0; order <= 4; order++) {
      const w = weightsFornberg(0.55, nodes, order);
      for (let k = 0; k <= 4; k++) {
        // d^order/dx^order of x^k at 0.55
        let exact = 0;
        if (k >= order) {
          let c = 1;
          for (let m = 0; m < order; m++) c *= k - m;
          exact = c * 0.55 ** (k - order);
        }
        const approx = nodes.reduce((s, xj, j) => s + w.get(j) * xj ** k, 0);
        expect(Math.abs(approx - exact)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(exact)));
      }
    }
  });

  it('accepts every VectorLike form for the nodes, and does not modify them', () => {
    for (const [name, make] of vectorLikeForms) {
      const nodes = make([-1, 0, 1]);
      expect(Array.from(weightsFornberg(0, nodes, 2).data), name).toEqual([1, -2, 1]);
      expect(Array.from(nodes as ArrayLike<number>), name).toEqual([-1, 0, 1]);
    }
  });

  it('throws for invalid input, with the error types of the library', () => {
    const msg = /^weightsFornberg: .*\.$/;
    expect(() => weightsFornberg('0' as unknown as number, [0, 1], 1)).toThrow(TypeError);
    expect(() => weightsFornberg(0, [0, 1], '1' as unknown as number)).toThrow(TypeError);
    expect(() => weightsFornberg(0, null as unknown as number[], 1)).toThrow(TypeError);
    expect(() => weightsFornberg(NaN, [0, 1], 1)).toThrow(RangeError);
    expect(() => weightsFornberg(Infinity, [0, 1], 1)).toThrow(msg);
    expect(() => weightsFornberg(0, [0, 1], -1)).toThrow(RangeError);
    expect(() => weightsFornberg(0, [0, 1], 0.5)).toThrow(RangeError);
    expect(() => weightsFornberg(0, [0, 1], NaN)).toThrow(RangeError);
    // Too few nodes: order + 1 are needed.
    expect(() => weightsFornberg(0, [0, 1], 2)).toThrow(RangeError);
    expect(() => weightsFornberg(0, [0, 1], 2)).toThrow(msg);
    expect(() => weightsFornberg(0, [], 0)).toThrow(RangeError);
    // Non-finite and duplicate nodes.
    expect(() => weightsFornberg(0, [0, NaN, 1], 1)).toThrow(RangeError);
    expect(() => weightsFornberg(0, [0, Infinity, 1], 1)).toThrow(RangeError);
    expect(() => weightsFornberg(0, [0, 1, 0], 1)).toThrow(RangeError);
    expect(() => weightsFornberg(0, [0, 1, 0], 1)).toThrow(msg);
    // Nodes so far apart that the weights overflow.
    expect(() => weightsFornberg(0, [0, 1e-200, 2e-200], 2)).toThrow(RangeError);
    expect(() => weightsFornberg(0, [0, 1e-200, 2e-200], 2)).toThrow(msg);
  });
});

describe('derivativeGrid: stencils and polynomials', () => {
  const configs: [number, number][] = [
    [1, 2],
    [1, 4],
    [1, 6],
    [2, 2],
    [2, 4],
    [2, 6],
    [3, 2],
    [3, 4],
    [4, 2],
    [4, 4],
    [5, 2]
  ];

  it('differentiates polynomials of degree up to d + p - 1 exactly on a uniform grid, in every row', () => {
    const n = 13;
    const h = 1 / (n - 1);
    const x = Array.from({ length: n }, (_, i) => i * h);
    for (const [d, p] of configs) {
      for (let k = 0; k <= d + p - 1; k++) {
        const u = x.map((xi) => (xi - 0.3) ** k);
        let falling = 1;
        for (let m = 0; m < d; m++) falling *= k - m;
        const du = derivativeGrid(u, { order: d, accuracy: p, h });
        x.forEach((xi, i) => {
          const exact = k >= d ? falling * (xi - 0.3) ** (k - d) : 0;
          expect(
            Math.abs(du.get(i) - exact),
            `d=${d} p=${p} degree ${k} row ${i}`
          ).toBeLessThanOrEqual(1e-8 * Math.max(1, Math.abs(exact)));
        });
      }
    }
  });

  it('is not exact for the next degree at the first row (the stated degree is sharp)', () => {
    const n = 13;
    const h = 1 / (n - 1);
    for (const [d, p] of configs) {
      const k = d + p;
      const x0 = 0;
      const u = Array.from({ length: n }, (_, i) => (i * h - 0.3) ** k);
      let falling = 1;
      for (let m = 0; m < d; m++) falling *= k - m;
      const du = derivativeGrid(u, { order: d, accuracy: p, h });
      expect(Math.abs(du.get(0) - falling * (x0 - 0.3) ** (k - d))).toBeGreaterThan(1e-7);
    }
  });

  it('is exact to the degree of the stencil in every row of non-uniform grids', () => {
    const grids: [string, number[]][] = [
      ['stretched', stretchedGrid(17)],
      ['sudden refinement', suddenGrid(4)]
    ];
    for (const [name, x] of grids) {
      const n = x.length;
      for (const [d, p] of configs) {
        const { nb, w, r } = stencilInfo(d, p);
        if (n < nb) continue;
        const D = derivativeGridBanded(n, { order: d, accuracy: p, x }).toMatrix();
        for (let k = 0; k <= nb - 1; k++) {
          let falling = 1;
          for (let m = 0; m < d; m++) falling *= k - m;
          const poly = x.map((xi) => (xi - 0.3) ** k);
          const res = derivativeGrid(poly, { order: d, accuracy: p, x });
          for (let i = 0; i < n; i++) {
            const degree = i < r || i >= n - r ? nb - 1 : w - 1;
            if (k > degree) continue;
            const exact = k >= d ? falling * (x[i] - 0.3) ** (k - d) : 0;
            // Rounding bound of the row: a few eps times the sum of the absolute terms.
            let terms = 0;
            for (let j = 0; j < n; j++) terms += Math.abs(D.get(i, j) * poly[j]);
            expect(
              Math.abs(res.get(i) - exact),
              `${name} d=${d} p=${p} degree ${k} row ${i}`
            ).toBeLessThanOrEqual(100 * EPS * terms + 1e-12 * Math.abs(exact));
          }
        }
      }
    }
  });

  it('agrees on an equispaced explicit grid with the uniform-spacing form, to rounding', () => {
    const n = 21;
    const x = uniformGrid(n);
    const u = x.map((xi) => fExact(xi, 0));
    for (const [d, p] of configs) {
      if (n < d + p) continue;
      const a = derivativeGrid(u, { order: d, accuracy: p, h: 1 / (n - 1) });
      const b = derivativeGrid(u, { order: d, accuracy: p, x });
      const scale = Math.max(1, a.normInf());
      expect(a.sub(b).normInf()).toBeLessThanOrEqual(1e-8 * scale);
    }
  });

  it('has symmetric second-derivative and antisymmetric first-derivative interior stencils, exactly', () => {
    const n = 20;
    for (const [d, p] of configs) {
      const { r, w } = stencilInfo(d, p);
      const D = derivativeGridBanded(n, { order: d, accuracy: p, h: 0.1 });
      const i = Math.floor(n / 2);
      const sign = d % 2 === 0 ? 1 : -1;
      for (let k = 1; k <= r; k++) {
        expect(D.get(i, i + k), `d=${d} p=${p} k=${k}`).toBe(sign * D.get(i, i - k));
      }
      if (d % 2 === 1) expect(D.get(i, i)).toBe(0);
      // The interior stencil has w nodes and no more.
      expect(D.get(i, i - r - 1)).toBe(0);
      expect(D.get(i, i + r + 1)).toBe(0);
      expect(w).toBe(2 * r + 1);
    }
  });

  it('uses the documented stencil widths', () => {
    const rows = (d: number, p: number, n: number) =>
      derivativeGridBanded(n, { order: d, accuracy: p, h: 1 }).toMatrix();
    const count = (A: ReturnType<typeof rows>, i: number) =>
      Array.from({ length: A.cols }, (_, j) => A.get(i, j)).filter((v) => v !== 0).length;
    // d = 2, p = 2: three interior nodes, four on the ends.
    const A = rows(2, 2, 10);
    expect(count(A, 5)).toBe(3);
    expect(count(A, 0)).toBe(4);
    expect(count(A, 9)).toBe(4);
    // d = 2, p = 4: five interior nodes, six on the ends (rows 0 and 1 and the last two).
    const B = rows(2, 4, 14);
    expect(count(B, 6)).toBe(5);
    for (const i of [0, 1, 12, 13]) expect(count(B, i)).toBe(6);
    // d = 1, p = 2: three nodes everywhere.
    const C = rows(1, 2, 10);
    expect(count(C, 5)).toBe(2); // the center weight is zero
    expect(count(C, 0)).toBe(3);
    // d = 3, p = 2: five nodes (with a zero center weight would be 4 nonzeros).
    const E = rows(3, 2, 12);
    expect(count(E, 6)).toBe(4);
    expect(count(E, 0)).toBe(5);
  });
});

describe('derivativeGrid: observed order of convergence', () => {
  const uniformCases: [number, number, number[]][] = [
    [1, 2, [21, 41, 81, 161]],
    [1, 4, [11, 21, 41, 81]],
    [1, 6, [11, 21, 41, 81]],
    [2, 2, [21, 41, 81, 161]],
    [2, 4, [11, 21, 41, 81]],
    [3, 2, [11, 21, 41, 81]],
    [3, 4, [11, 21, 41, 81]],
    [4, 2, [11, 21, 41, 81]]
  ];
  // Sizes of the form 1 + 10 * 2^k are nested, so every refinement halves the spacing.

  for (const useH of [true, false]) {
    for (const [d, p, sizes] of uniformCases) {
      it(`uniform grid (${useH ? 'h' : 'x'}), derivative ${d}, accuracy ${p}: observed order ${p}`, () => {
        for (const key of ['interior', 'left', 'right', 'all'] as const) {
          const order = observedOrder(uniformGrid, sizes, d, p, useH, key);
          expect(order, key).toBeGreaterThanOrEqual(p - 0.3);
          expect(order, key).toBeLessThanOrEqual(p + 1);
        }
      });
    }
  }

  const stretchedCases: [number, number][] = [
    [1, 2],
    [1, 4],
    [2, 2],
    [2, 4],
    [3, 2],
    [4, 2]
  ];
  for (const [d, p] of stretchedCases) {
    it(`smoothly stretched grid, derivative ${d}, accuracy ${p}: observed order ${p}`, () => {
      const sizes = d >= 3 || p >= 4 ? [11, 21, 41, 81] : [21, 41, 81, 161];
      expect(observedOrder(stretchedGrid, sizes, d, p, false, 'interior')).toBeGreaterThanOrEqual(
        p - 0.3
      );
      expect(observedOrder(stretchedGrid, sizes, d, p, false, 'all')).toBeGreaterThanOrEqual(
        p - 0.5
      );
    });
  }

  it('grid with a sudden refinement by a factor 8: order p for odd d, p - 1 at the jump for even d', () => {
    const sizes = [10, 20, 40];
    const order = (d: number, p: number, key: 'interior' | 'all') =>
      observedOrder(suddenGrid, sizes, d, p, false, key);
    // The odd-order stencils of d + p nodes keep the order p everywhere.
    expect(order(1, 2, 'all')).toBeGreaterThanOrEqual(1.7);
    expect(order(1, 4, 'all')).toBeGreaterThanOrEqual(3.7);
    expect(order(3, 2, 'all')).toBeGreaterThanOrEqual(1.7);
    // The three-point second derivative is only first-order accurate at the jump, as documented.
    expect(order(2, 2, 'interior')).toBeGreaterThanOrEqual(0.7);
    expect(order(2, 2, 'interior')).toBeLessThanOrEqual(1.4);
    expect(order(2, 4, 'interior')).toBeGreaterThanOrEqual(p4minus(1.3));
    function p4minus(delta: number) {
      return 4 - delta;
    }
  });

  it('the error at a sudden refinement stays bounded by the formal order p - 1', () => {
    // Absolute error of the 3-point second derivative at the jump, for h and h/2.
    const e1 = gridErrors(suddenGrid(20), 2, 2, false).all;
    const e2 = gridErrors(suddenGrid(40), 2, 2, false).all;
    expect(e2).toBeLessThan(e1);
    expect(e1 / e2).toBeGreaterThan(1.6);
  });
});

describe('derivativeGridBanded', () => {
  const cases: [string, number, { order: number; accuracy?: number; h?: number; x?: number[] }][] =
    [
      ['uniform d=1', 12, { order: 1, h: 0.1 }],
      ['uniform d=2', 12, { order: 2, h: 0.1 }],
      ['uniform d=2 p=4', 15, { order: 2, accuracy: 4, h: 0.05 }],
      ['uniform d=3 p=4', 15, { order: 3, accuracy: 4, h: 0.05 }],
      ['uniform d=4', 12, { order: 4, h: 0.2 }],
      ['stretched d=1', 14, { order: 1, x: stretchedGrid(14) }],
      ['stretched d=2 p=4', 16, { order: 2, accuracy: 4, x: stretchedGrid(16) }],
      ['sudden d=2', 0, { order: 2, x: suddenGrid(3) }],
      ['sudden d=3', 0, { order: 3, x: suddenGrid(3) }]
    ];

  for (const [name, n0, options] of cases) {
    const n = options.x ? options.x.length : n0;
    const p = options.accuracy ?? 2;
    const d = options.order;

    describe(name, () => {
      const D = derivativeGridBanded(n, options);
      const u = Array.from({ length: n }, (_, i) => Math.sin(1.3 * i) + 0.25 * i);

      it('gives the same numbers as derivativeGrid, to the last bit', () => {
        const applied = derivativeGrid(u, options);
        const product = D.mulVec(Vector.from(u));
        expect(Array.from(product.data)).toEqual(Array.from(applied.data));
        // ... and the same as the dense matrix, up to the order of the sum.
        const dense = D.toMatrix().mulVec(Vector.from(u));
        expect(dense.sub(applied).normInf()).toBeLessThanOrEqual(
          1e-9 * Math.max(1, applied.normInf())
        );
      });

      it('has kl = ku = d + p - 1, the smallest band that holds every nonzero entry', () => {
        expect(D.kl).toBe(d + p - 1);
        expect(D.ku).toBe(d + p - 1);
        const A = D.toMatrix();
        let kl = 0;
        let ku = 0;
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) {
            if (A.get(i, j) !== 0) {
              kl = Math.max(kl, i - j);
              ku = Math.max(ku, j - i);
            }
          }
        }
        expect(kl).toBe(D.kl);
        expect(ku).toBe(D.ku);
      });

      it('has rows that annihilate constants, up to rounding', () => {
        const ones = D.mulVec(new Vector(n).fill(1));
        const scale = D.toMatrix().normInf();
        expect(ones.normInf()).toBeLessThanOrEqual(50 * EPS * scale);
      });
    });
  }

  it('has the bandwidth d + p - 1 for derivative orders and accuracies up to 6', () => {
    for (let d = 1; d <= 6; d++) {
      for (const p of [2, 4, 6]) {
        const n = d + p + 5;
        const D = derivativeGridBanded(n, { order: d, accuracy: p, h: 1 });
        expect([d, p, D.kl, D.ku]).toEqual([d, p, d + p - 1, d + p - 1]);
      }
    }
  });

  it('has the interior bandwidth of its stencil: the end rows alone set the band', () => {
    // 3-point second derivative: the interior is tridiagonal, the band is 3.
    const D = derivativeGridBanded(30, { order: 2, h: 1 });
    expect([D.kl, D.ku]).toEqual([3, 3]);
    for (let i = 1; i < 29; i++) {
      for (let j = 0; j < 30; j++) {
        if (Math.abs(i - j) > 1) expect(D.get(i, j)).toBe(0);
      }
    }
  });

  it('clamps the band to n - 1 on the smallest grid, where every row is an end row', () => {
    const D = derivativeGridBanded(4, { order: 2, h: 1 });
    expect([D.kl, D.ku]).toEqual([3, 3]);
    expect(D.toMatrix().toArray()).toEqual([
      [2, -5, 4, -1],
      [1, -2, 1, 0],
      [0, 1, -2, 1],
      [-1, 4, -5, 2]
    ]);
    const E = derivativeGridBanded(5, { order: 1, accuracy: 4, h: 1 });
    expect([E.kl, E.ku]).toEqual([4, 4]);
  });

  it('scales with the spacing as h^-d', () => {
    const A = derivativeGridBanded(9, { order: 2, h: 1 }).toMatrix();
    const B = derivativeGridBanded(9, { order: 2, h: 0.25 }).toMatrix();
    for (let i = 0; i < 9; i++) {
      for (let j = 0; j < 9; j++) expect(B.get(i, j)).toBe(A.get(i, j) * 16);
    }
  });

  it('returns a new BandedMatrix at each call', () => {
    const a = derivativeGridBanded(8, { order: 1, h: 1 });
    const b = derivativeGridBanded(8, { order: 1, h: 1 });
    expect(a).toBeInstanceOf(BandedMatrix);
    expect(a).not.toBe(b);
    expect(a.data).not.toBe(b.data);
  });
});

describe('derivativeGrid: inputs and outputs', () => {
  const x = uniformGrid(9);
  const u = x.map((xi) => xi * xi);

  it('accepts every VectorLike form for u and x, and leaves them unchanged', () => {
    const reference = derivativeGrid(u, { order: 1, x });
    for (const [name, make] of vectorLikeForms) {
      const uu = make(u);
      const xx = make(x);
      const du = derivativeGrid(uu, { order: 1, x: xx });
      expect(Array.from(du.data), name).toEqual(Array.from(reference.data));
      expect(Array.from(uu as ArrayLike<number>), name).toEqual(u);
      expect(Array.from(xx as ArrayLike<number>), name).toEqual(x);
    }
  });

  it('writes into out, overwriting it completely, and returns it', () => {
    const out = new Vector(u.length).fill(NaN);
    const res = derivativeGrid(u, { order: 2, h: 0.125, out });
    expect(res).toBe(out);
    expect(Array.from(out.data)).toEqual(
      Array.from(derivativeGrid(u, { order: 2, h: 0.125 }).data)
    );
    expect(out.allFinite()).toBe(true);
  });

  it('does not modify the options object', () => {
    const options = Object.freeze({ order: 1, accuracy: 4, x: Object.freeze(x.slice()) });
    expect(() => derivativeGrid(u, options)).not.toThrow();
  });

  it('propagates NaN to the rows whose stencil contains it, and only those', () => {
    const v = Array.from({ length: 10 }, (_, i) => i * 0.5);
    v[5] = NaN;
    const du = derivativeGrid(v, { order: 2, h: 1 });
    // d = 2, p = 2: interior rows use 3 nodes, so rows 4, 5 and 6 contain node 5.
    expect(Array.from(du.data, Number.isNaN)).toEqual(v.map((_, i) => i >= 4 && i <= 6));
    // The end rows use 4 nodes: a NaN in node 0 is seen by rows 0 and 1 only.
    const w = Array.from({ length: 10 }, (_, i) => i * 0.5);
    w[0] = NaN;
    expect(Array.from(derivativeGrid(w, { order: 2, h: 1 }).data, Number.isNaN)).toEqual(
      w.map((_, i) => i <= 1)
    );
  });

  it('the matrix product can spread a NaN to a row where the stencil has no weight, as documented', () => {
    const w = Array.from({ length: 10 }, (_, i) => i * 0.5);
    w[0] = NaN;
    const D = derivativeGridBanded(10, { order: 2, h: 1 });
    const applied = derivativeGrid(w, { order: 2, h: 1 });
    const product = D.mulVec(Vector.from(w));
    // Row 2 has a zero entry for column 0 inside its band (kl = 3), and 0 * NaN is NaN.
    expect(Number.isFinite(applied.get(2))).toBe(true);
    expect(product.get(2)).toBeNaN();
  });

  it('rejects an infinite entry, even next to a NaN', () => {
    const msg = /^derivativeGrid: .*\.$/;
    const a = u.slice();
    a[3] = Infinity;
    expect(() => derivativeGrid(a, { order: 1, h: 0.125 })).toThrow(RangeError);
    expect(() => derivativeGrid(a, { order: 1, h: 0.125 })).toThrow(msg);
    a[3] = -Infinity;
    a[0] = NaN;
    expect(() => derivativeGrid(a, { order: 1, h: 0.125 })).toThrow(RangeError);
  });

  it('throws for invalid options, with the error types of the library', () => {
    const msg = /^derivativeGrid: .*\.$/;
    const bad = (o: unknown) => () => derivativeGrid(u, o as never);
    // Types.
    expect(bad(undefined)).toThrow(TypeError);
    expect(bad(null)).toThrow(TypeError);
    expect(bad({ order: '1', h: 1 })).toThrow(TypeError);
    expect(bad({ h: 1 })).toThrow(TypeError);
    expect(bad({ order: 1, accuracy: '2', h: 1 })).toThrow(TypeError);
    expect(bad({ order: 1, h: '1' })).toThrow(TypeError);
    expect(bad({ order: 1, x: 'abc' })).toThrow(TypeError);
    // Orders.
    for (const order of [0, -1, 1.5, NaN, Infinity]) {
      expect(bad({ order, h: 1 })).toThrow(RangeError);
      expect(bad({ order, h: 1 })).toThrow(msg);
    }
    for (const accuracy of [0, 1, 3, -2, 2.5, NaN, Infinity]) {
      expect(bad({ order: 1, accuracy, h: 1 })).toThrow(RangeError);
      expect(bad({ order: 1, accuracy, h: 1 })).toThrow(msg);
    }
    // Grid specification: exactly one of h and x.
    expect(bad({ order: 1 })).toThrow(RangeError);
    expect(bad({ order: 1, h: 1, x })).toThrow(RangeError);
    expect(bad({ order: 1 })).toThrow(msg);
    // Spacing.
    for (const h of [0, -1, NaN, Infinity, -Infinity]) {
      expect(bad({ order: 1, h })).toThrow(RangeError);
      expect(bad({ order: 1, h })).toThrow(msg);
    }
    // Spacings for which h^order underflows or overflows.
    for (const h of [1e-200, 1e160, 1e200]) {
      expect(bad({ order: 2, h })).toThrow(RangeError);
      expect(bad({ order: 2, h })).toThrow(msg);
    }
  });

  it('throws for a grid that is not valid', () => {
    const msg = /^derivativeGrid: .*\.$/;
    const bad = (xx: number[]) => () => derivativeGrid(u, { order: 1, x: xx });
    // Wrong length.
    expect(bad(x.slice(0, 8))).toThrow(RangeError);
    expect(bad(x.concat(2))).toThrow(msg);
    // Duplicate, decreasing, NaN and infinite nodes.
    const dup = x.slice();
    dup[4] = dup[3];
    expect(bad(dup)).toThrow(RangeError);
    expect(bad(dup)).toThrow(msg);
    expect(bad(x.slice().reverse())).toThrow(RangeError);
    const swapped = x.slice();
    [swapped[2], swapped[3]] = [swapped[3], swapped[2]];
    expect(bad(swapped)).toThrow(RangeError);
    for (const v of [NaN, Infinity, -Infinity]) {
      const g = x.slice();
      g[5] = v;
      expect(bad(g)).toThrow(RangeError);
      expect(bad(g)).toThrow(msg);
    }
  });

  it('throws for too few grid points', () => {
    const msg = /^derivativeGrid: .*\.$/;
    // d + p points are required.
    expect(() => derivativeGrid([1, 2, 3], { order: 2, h: 1 })).toThrow(RangeError);
    expect(() => derivativeGrid([1, 2, 3], { order: 2, h: 1 })).toThrow(msg);
    expect(() => derivativeGrid([1, 2, 3, 4], { order: 2, h: 1 })).not.toThrow();
    expect(() => derivativeGrid([1, 2, 3, 4], { order: 1, accuracy: 4, h: 1 })).toThrow(RangeError);
    expect(() => derivativeGrid([], { order: 1, h: 1 })).toThrow(RangeError);
  });

  it('throws for an invalid out', () => {
    const v = Vector.from(u);
    expect(() => derivativeGrid(u, { order: 1, h: 1, out: new Vector(3) })).toThrow(RangeError);
    expect(() => derivativeGrid(u, { order: 1, h: 1, out: new Float64Array(9) as never })).toThrow(
      TypeError
    );
    expect(() => derivativeGrid(u, { order: 1, h: 1, out: [] as never })).toThrow(TypeError);
    expect(() => derivativeGrid(v, { order: 1, h: 1, out: v })).toThrow(RangeError);
    expect(() => derivativeGrid(v, { order: 1, h: 1, out: v })).toThrow(/^derivativeGrid: .*\.$/);
  });
});

describe('derivativeGridBanded: symmetry of the uniform operator', () => {
  it('is exactly (anti)symmetric under reversal of the grid', () => {
    // Reflecting the grid multiplies the derivative of order d by (-1)^d, so D[n-1-i][n-1-j] is
    // (-1)^d D[i][j] bit for bit, including the one-sided rows at the two ends.
    for (const order of [1, 2, 3, 4]) {
      for (const accuracy of [2, 4, 6]) {
        const n = order + accuracy + 7;
        const D = derivativeGridBanded(n, { order, accuracy, h: 0.037 });
        const sign = order % 2 === 0 ? 1 : -1;
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) {
            expect(D.get(n - 1 - i, n - 1 - j) + 0).toBe(sign * D.get(i, j) + 0);
          }
        }
      }
    }
  });

  it('keeps the symmetry when the grid is just wide enough for the end stencils', () => {
    const D = derivativeGridBanded(6, { order: 2, accuracy: 4, h: 0.5 });
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) expect(D.get(5 - i, 5 - j) + 0).toBe(D.get(i, j) + 0);
    }
  });
});

describe('derivativeGridBanded: invalid input', () => {
  const msg = /^derivativeGridBanded: .*\.$/;

  it('throws for an invalid n', () => {
    expect(() => derivativeGridBanded('8' as never, { order: 1, h: 1 })).toThrow(TypeError);
    for (const n of [0, -3, 2.5, NaN, Infinity]) {
      expect(() => derivativeGridBanded(n, { order: 1, h: 1 })).toThrow(RangeError);
      expect(() => derivativeGridBanded(n, { order: 1, h: 1 })).toThrow(msg);
    }
    // Fewer than order + accuracy points.
    expect(() => derivativeGridBanded(3, { order: 2, h: 1 })).toThrow(RangeError);
    expect(() => derivativeGridBanded(3, { order: 2, h: 1 })).toThrow(msg);
    expect(() => derivativeGridBanded(4, { order: 2, h: 1 })).not.toThrow();
  });

  it('throws for invalid options', () => {
    expect(() => derivativeGridBanded(8, undefined as never)).toThrow(TypeError);
    expect(() => derivativeGridBanded(8, { order: '1', h: 1 } as never)).toThrow(TypeError);
    expect(() => derivativeGridBanded(8, { order: 0, h: 1 })).toThrow(RangeError);
    expect(() => derivativeGridBanded(8, { order: 1, accuracy: 3, h: 1 })).toThrow(RangeError);
    expect(() => derivativeGridBanded(8, { order: 1 })).toThrow(RangeError);
    expect(() => derivativeGridBanded(8, { order: 1, h: 1, x: uniformGrid(8) })).toThrow(
      RangeError
    );
    expect(() => derivativeGridBanded(8, { order: 1, h: -1 })).toThrow(RangeError);
    expect(() => derivativeGridBanded(8, { order: 1, h: 1 })).not.toThrow();
  });

  it('throws if x does not have n nodes or is not strictly increasing', () => {
    expect(() => derivativeGridBanded(8, { order: 1, x: uniformGrid(9) })).toThrow(RangeError);
    expect(() => derivativeGridBanded(8, { order: 1, x: uniformGrid(9) })).toThrow(msg);
    const g = uniformGrid(8);
    g[4] = g[3];
    expect(() => derivativeGridBanded(8, { order: 1, x: g })).toThrow(RangeError);
    g[4] = NaN;
    expect(() => derivativeGridBanded(8, { order: 1, x: g })).toThrow(RangeError);
  });

  it('throws for spacings that give non-finite weights', () => {
    expect(() => derivativeGridBanded(8, { order: 2, h: 1e-200 })).toThrow(RangeError);
    expect(() => derivativeGridBanded(8, { order: 2, h: 1e-200 })).toThrow(msg);
  });
});

describe('node spacings beyond double precision', () => {
  const offsets = [-2, -1, 0, 1, 2];

  it('keeps the weights accurate for large and small representable spacings', () => {
    const exact = [-1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12];
    for (const s of [1e60, 1e-60]) {
      const w = weightsFornberg(
        0,
        offsets.map((v) => v * s),
        2
      );
      exact.forEach((e, j) => expect(w.get(j) * s * s).toBeCloseTo(e, 12));
    }
  });

  it('throws instead of returning wrong weights when node products leave the double range', () => {
    // At 1e77 the last weight used to come out as 0, with the others looking plausible.
    for (const s of [1e77, 1e100, 1e-78, 1e-90]) {
      const nodes = offsets.map((v) => v * s);
      expect(() => weightsFornberg(0, nodes, 2)).toThrow(RangeError);
    }
  });

  it('throws from the banded operator when h^order overflows', () => {
    expect(() => derivativeGridBanded(5, { order: 2, h: 1e160 })).toThrow(RangeError);
  });
});
