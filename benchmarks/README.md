# Benchmarks

These suites compare `numerics-js` algorithms with independent reference
implementations: SciPy for most modules, and mpmath for the error functions,
Bessel `J_n(x)`, `Y_n(x)`, `I_n(x)` and `K_n(x)`, and the gamma functions.
Each module directory contains the TypeScript comparison
tests, the generated JSON reference data, the standalone Python generator, and
the available Markdown results.

The comparison tests run as part of the normal test suite and can be run alone
with:

```bash
npm run test:benchmarks
```

SciPy and/or mpmath are only required when regenerating reference data. Run an
individual generator from the repository root with `uv`:

```bash
uv run benchmarks/integrate/generate_quad_fixtures.py
```

The Python generator and its TypeScript test intentionally duplicate the case
definitions. Keep their case ids, functions, bounds, and solver settings in
sync when changing a benchmark.

## Suites

| Module                           | Algorithm                                    | Reference                                                                                            |
| -------------------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| [`integrate/`](./integrate/)     | Adaptive quadrature                          | [`quad.scipy.benchmark.md`](./integrate/quad.scipy.benchmark.md)                                     |
| [`interpolate/`](./interpolate/) | Cubic splines                                | [`cubicSpline.scipy.benchmark.md`](./interpolate/cubicSpline.scipy.benchmark.md)                     |
| [`linalg/`](./linalg/)           | Eigenvalues and eigenvectors                 | [`Matrix.eig.scipy.benchmark.md`](./linalg/Matrix.eig.scipy.benchmark.md)                            |
| [`linalg/`](./linalg/)           | LU factorization                             | [`Matrix.lu.scipy.benchmark.md`](./linalg/Matrix.lu.scipy.benchmark.md)                              |
| [`linalg/`](./linalg/)           | Banded and tridiagonal LU                    | [`BandedMatrix.scipy.benchmark.md`](./linalg/BandedMatrix.scipy.benchmark.md)                        |
| [`linalg/`](./linalg/)           | QR factorization                             | [`Matrix.qr.scipy.benchmark.md`](./linalg/Matrix.qr.scipy.benchmark.md)                              |
| [`linalg/`](./linalg/)           | Pivoted QR (compact)                         | [`Matrix.qrPivot.scipy.benchmark.md`](./linalg/Matrix.qrPivot.scipy.benchmark.md)                    |
| [`linalg/`](./linalg/)           | SVD, least squares, pinv                     | [`Matrix.svd.scipy.benchmark.md`](./linalg/Matrix.svd.scipy.benchmark.md)                            |
| [`numdiff/`](./numdiff/)         | Finite-difference weights and grid operators | [`fdWeights.exact.benchmark.md`](./numdiff/fdWeights.exact.benchmark.md)                             |
| [`ode/`](./ode/)                 | Adaptive Runge-Kutta                         | [`rungeKuttaAdaptive.scipy.benchmark.md`](./ode/rungeKuttaAdaptive.scipy.benchmark.md)               |
| [`ode/`](./ode/)                 | Adaptive Runge-Kutta events                  | [`rungeKuttaAdaptive.events.scipy.benchmark.md`](./ode/rungeKuttaAdaptive.events.scipy.benchmark.md) |
| [`ode/`](./ode/)                 | Adaptive TR-BDF2 (stiff)                     | [`trBdf2Adaptive.scipy.benchmark.md`](./ode/trBdf2Adaptive.scipy.benchmark.md)                       |
| [`optimize/`](./optimize/)       | Brent minimization                           | [`brent.scipy.benchmark.md`](./optimize/brent.scipy.benchmark.md)                                    |
| [`optimize/`](./optimize/)       | Nelder-Mead minimization                     | [`nelderMead.scipy.benchmark.md`](./optimize/nelderMead.scipy.benchmark.md)                          |
| [`optimize/`](./optimize/)       | Quasi-Newton minimization                    | [`quasiNewton.scipy.benchmark.md`](./optimize/quasiNewton.scipy.benchmark.md)                        |
| [`optimize/`](./optimize/)       | Levenberg-Marquardt                          | [`levenbergMarquardt.scipy.benchmark.md`](./optimize/levenbergMarquardt.scipy.benchmark.md)          |
| [`optimize/`](./optimize/)       | Nonlinear curve fitting                      | [`curveFit.scipy.benchmark.md`](./optimize/curveFit.scipy.benchmark.md)                              |
| [`roots/`](./roots/)             | Quasi-Newton systems                         | [`quasiNewton.scipy.benchmark.md`](./roots/quasiNewton.scipy.benchmark.md)                           |
| [`special/`](./special/)         | Bessel function `J_n(x)`                     | [`besselJ.mpmath.benchmark.md`](./special/besselJ.mpmath.benchmark.md)                               |
| [`special/`](./special/)         | Bessel function `Y_n(x)`                     | [`besselY.mpmath.benchmark.md`](./special/besselY.mpmath.benchmark.md)                               |
| [`special/`](./special/)         | Modified Bessel `I_n(x)`                     | [`besselI.mpmath.benchmark.md`](./special/besselI.mpmath.benchmark.md)                               |
| [`special/`](./special/)         | Modified Bessel `K_n(x)`                     | [`besselK.mpmath.benchmark.md`](./special/besselK.mpmath.benchmark.md)                               |
| [`special/`](./special/)         | Bessel zeros `j_{n,m}`                       | [`besselJZero.scipy.benchmark.md`](./special/besselJZero.scipy.benchmark.md)                         |
| [`special/`](./special/)         | Bessel zeros `y_{n,m}`                       | [`besselYZero.scipy.benchmark.md`](./special/besselYZero.scipy.benchmark.md)                         |
| [`special/`](./special/)         | Error functions                              | [`erf.mpmath.benchmark.md`](./special/erf.mpmath.benchmark.md)                                       |
| [`special/`](./special/)         | Gamma functions                              | [`gamma.mpmath.benchmark.md`](./special/gamma.mpmath.benchmark.md)                                   |

## Timing

The suites above check accuracy, not speed. `linalg/perf.mjs` is a hand-run timing
microbenchmark of the common `Vector`/`Matrix` operations and of the LU family. It is not part of
the test suite, because timings depend on the machine. Build the library first, then compare any
number of builds (for example an older commit checked out in a worktree), interleaved and with
ratios:

```bash
npm run build
node benchmarks/linalg/perf.mjs                 # current build
node benchmarks/linalg/perf.mjs old/dist dist   # ratio of the second to the first
FILTER='lu|solve' ROUNDS=40 node benchmarks/linalg/perf.mjs dist
```

`linalg/banded.perf.mjs` checks the scaling of `BandedMatrix.lu()` and `solveLU()` with `n` and the
bandwidths (`O(n * (kl + 1) * (kl + ku + 1))` and `O(n * (kl + ku + 1))`) and compares the banded solve with the
dense `Matrix.solve` on method-of-lines matrices. `node benchmarks/linalg/banded.perf.mjs dist --check`
exits with status 1 if a fitted slope is out of range.

`ode/trBdf2Adaptive.banded.perf.mjs` times `ode.trBdf2Adaptive` and `ode.trBdf2AdaptiveBanded` on Fisher-KPP reaction-diffusion
problems (1D with `n = 800` and `n = 1600`, 2D on a 50 x 50 grid), in dense mode and in banded mode
with an analytic and a finite-difference Jacobian, and prints steps and counters, which agree between
the dense and the banded mode. `node benchmarks/ode/trBdf2Adaptive.banded.perf.mjs dist --skip-dense`
skips the dense runs, the slowest of which takes tens of seconds.
