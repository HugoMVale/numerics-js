import { describe, expect, it } from 'vitest';
import { checkBandwidth } from '../../src/linalg/checks.js';
import { safeScale, unscaleSolution } from '../../src/linalg/Matrix.linalg.js';

describe('checkBandwidth', () => {
  it('returns a non-negative integer unchanged, including values beyond any matrix order', () => {
    expect(checkBandwidth(0, 'kl', 'who')).toBe(0);
    expect(checkBandwidth(7, 'ku', 'who')).toBe(7);
    expect(checkBandwidth(2 ** 40, 'kl', 'who')).toBe(2 ** 40);
  });

  it('throws a TypeError for a value that is not a number, naming the caller and the argument', () => {
    for (const [value, got] of [
      ['1', 'string'],
      [undefined, 'undefined'],
      [null, 'null'],
      [[1], 'Array'],
      [1n, 'bigint']
    ] as const) {
      expect(() => checkBandwidth(value, 'ku', 'BandedMatrix.fromBands')).toThrow(TypeError);
      expect(() => checkBandwidth(value, 'ku', 'BandedMatrix.fromBands')).toThrow(
        `BandedMatrix.fromBands: ku must be a number, got ${got}.`
      );
    }
  });

  it('throws a RangeError for a number that is not a non-negative integer', () => {
    for (const value of [-1, 1.5, NaN, Infinity, -Infinity, -0.5]) {
      expect(() => checkBandwidth(value, 'kl', 'trBdf2AdaptiveBanded')).toThrow(RangeError);
      expect(() => checkBandwidth(value, 'kl', 'trBdf2AdaptiveBanded')).toThrow(
        `trBdf2AdaptiveBanded: kl must be a non-negative integer, got ${value}.`
      );
    }
  });

  it('accepts negative zero', () => {
    expect(Object.is(checkBandwidth(-0, 'kl', 'who'), -0)).toBe(true);
  });
});

describe('unscaleSolution', () => {
  it('leaves the solution untouched when both scales are 1', () => {
    const x = Float64Array.of(1, -2, 0.1, NaN, Infinity);
    unscaleSolution(x, 1, 1);
    expect(Array.from(x)).toEqual([1, -2, 0.1, NaN, Infinity]);
  });

  it('multiplies by tau / sigma exactly, as a power-of-two shift', () => {
    const x = Float64Array.of(1, -3, 0.1);
    unscaleSolution(x, 2 ** 10, 2 ** 4);
    expect(Array.from(x)).toEqual([2 ** 6, -3 * 2 ** 6, 0.1 * 2 ** 6]);
    unscaleSolution(x, 2 ** 4, 2 ** 10);
    expect(Array.from(x)).toEqual([1, -3, 0.1]);
  });

  it('gives ±Infinity, never NaN, for a solution that is out of range', () => {
    const x = Float64Array.of(2 ** 900, -(2 ** 900), 0);
    unscaleSolution(x, 2 ** 900, 2 ** -900);
    expect(Array.from(x)).toEqual([Infinity, -Infinity, 0]);
  });

  it('underflows to zero for a solution below the range', () => {
    const x = Float64Array.of(2 ** -900, 1);
    unscaleSolution(x, 2 ** -900, 2 ** 900);
    expect(Array.from(x)).toEqual([0, 0]);
  });

  it('inverts the scaling chosen by safeScale', () => {
    const a = Float64Array.of(1e300, 2e300);
    const sigma = safeScale(a);
    expect(sigma).toBeGreaterThan(1);
    // x solves (A / sigma) x = b / tau; with A = 1e300 * I and b = 1e300 * c, x = c / 1 exactly.
    const b = Float64Array.of(3e300, -5e300);
    const tau = safeScale(b);
    const y = Float64Array.from(b, (v) => v / tau / (1e300 / sigma));
    unscaleSolution(y, tau, sigma);
    expect(y[0]).toBeCloseTo(3, 12);
    expect(y[1]).toBeCloseTo(-5, 12);
  });
});
