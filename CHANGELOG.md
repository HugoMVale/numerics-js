# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the major version is `0`, minor releases may contain breaking changes.

## [Unreleased]

## [0.2.0] - 2026-12-04

### Added

- `linalg`: `BandedMatrix`, a square matrix with `kl` subdiagonals and `ku` superdiagonals in LAPACK band storage (`fromMatrix`, `fromBands`, `get`, `set`, `mulVec`, `toMatrix`). `lu()` is a partial-pivoted LU (`dgbtrf` semantics, `O(n * (kl + 1) * (kl + ku + 1))`) returning a `BandedLUDecomposition` that `BandedMatrix.solveLU()` reuses for any number of right-hand sides (`O(n * (kl + ku + 1))`, allocation-free with `out`); `solve()` does both. A zero pivot throws `Error`, a `NaN` entry gives an all-`NaN` result, an infinite entry throws `RangeError`, and entries near the limits of the double range are scaled by a power of two, as in the dense `Matrix.lu()`.
- `linalg`: `tridiagonalLU`, `solveTridiagonalLU` and `solveTridiagonal`, the pivoted tridiagonal LU (`dgttrf`) that the cubic splines use, now public with input validation and the same non-finite and scaling policy.
- Benchmarks: SciPy/LAPACK comparison of the banded and tridiagonal LU, and `benchmarks/linalg/banded.perf.mjs`, a timing check of the predicted scaling.
- `ode`: `trBdf2AdaptiveBanded`, the variant of `trBdf2Adaptive` for method-of-lines systems on 1D and 2D grids, takes the options `kl` and `ku` (numbers of sub- and superdiagonals of the Jacobian, both required) and works in band storage: the Jacobian, the iteration matrix `I - h D J` and its LU factors take `O(n (kl + ku + 1))` memory instead of `O(n^2)` (the returned solution is extra), and each Newton iteration `O(n (kl + ku + 1))` time instead of `O(n^2)`; no `n x n` array is allocated. A finite-difference Jacobian costs `min(kl + ku + 1, n) + 1` evaluations of `f` per refresh instead of `n + 1` (all counted in `evaluations`), and an analytic one is a new `BandedJacobianFunction` that fills a `BandedMatrix` (`BandedMatrix.set` throws a `RangeError` for any entry outside the band, even `0`). A band with `kl + ku >= n - 1` runs banded on the full band. The steps are those of `trBdf2Adaptive` up to rounding, and so are the other options and the result. The band is not verified, and periodic boundary conditions add corner entries to the Jacobian and are not banded. Fisher-KPP, rtol 1e-4, analytic Jacobian: 0.75 s to 0.044 s (1D, n = 800), 3.1 s to 0.054 s (1D, n = 1600) and 17.7 s to 0.62 s (2D, 50 x 50). `benchmarks/ode/trBdf2Adaptive.banded.perf.mjs` is the hand-run timing script.
- `numdiff`: `jacobianForwardBanded`, the forward-difference Jacobian of a function with a banded Jacobian, as a `BandedMatrix`. Columns `kl + ku + 1` apart are perturbed together (Curtis-Powell-Reid), so it needs `min(kl + ku + 1, n)` evaluations of `f` instead of `n`, with the step sizes of `jacobianForward`. The band is not verified.
- `numdiff`: finite-difference stencils and grid derivative operators, the building block of the right-hand side of a method-of-lines system. `weightsFornberg(x0, nodes, order)` returns the weights of the derivative of any order at any point on arbitrary distinct nodes (Fornberg's algorithm); against exact rational weights they are within `8 * eps` of the largest weight for centered stencils of up to 41 nodes and one-sided ones of up to 31, and the exactly representable textbook weights come out exactly. `derivativeGrid(u, { order, accuracy, h | x, out })` differentiates values on a uniform (`h`) or non-uniform (`x`) 1D grid with centered stencils of `2 * floor((order + 1) / 2) - 1 + accuracy` nodes in the interior and one-sided stencils on `order + accuracy` nodes near the ends, with the same formal accuracy (`accuracy` is an even integer, default 2), and returns a `Vector` or fills `out`. `derivativeGridBanded(n, options)` returns the same operator as a `BandedMatrix` with `kl = ku = order + accuracy - 1`, the smallest band that holds the wider end rows, so `D.mulVec(u)` equals `derivativeGrid(u, ...)` to the last bit and for `ode.trBdf2AdaptiveBanded` pass `kl`/`ku` with a `jac` that copies the operator into the solver's matrix. Boundary conditions are the caller's job (a Dirichlet recipe in the examples; periodic conditions add corner entries and are not banded), and 2D operators are not provided: the examples assemble a 2D Laplacian with bandwidth `nx` from the 1D matrices. Tests include exact rational reference weights and operators generated with Python `fractions`, cross-checked against a Vandermonde solve and `sympy` (`benchmarks/numdiff/`).

### Changed

- `ode`: `trBdf2Adaptive` and `trBdf2AdaptiveBanded` throw a `RangeError` if `jac` returns a matrix other than the `J` it was given. Such a return value was silently ignored, leaving `J` zero or incomplete.
- `ode`: `trBdf2Adaptive` now throws a `RangeError` if given `kl` or `ku`, which were ignored before; they are options of `trBdf2AdaptiveBanded`. Its steps and results are unchanged.
- `interpolate`: the tridiagonal solver moved from `src/interpolate/tridiagonal.ts` to `src/linalg/tridiagonal.ts`; the cubic splines are unchanged and use its in-place internal kernels.

### Documentation

- Module overviews for `numdiff` and `linalg` (new), and for `ode` (`trBdf2AdaptiveBanded`, pointer to the grid operators), in the "choose a method" style of `integrate` and `optimize`.
- README: a second example, "PDEs by the method of lines" (1D heat equation with `numdiff.derivativeGridBanded` and `ode.trBdf2AdaptiveBanded`), and the module list now mentions the banded and tridiagonal solvers, the grid operators and the banded Jacobians.
- `numdiff.derivativeGridBanded`: a Neumann (zero-flux) boundary recipe for the second-order operator, checked against the exact solution and covered by a unit test, next to the Dirichlet one.
- Playground: a 1D method-of-lines example.

## [0.1.0] - 2026-11-27

First public release.

### Added

- `linalg`: `Vector`, `Matrix` and `Vec3`, with solvers, factorizations (LU, QR, Cholesky, SVD), least squares, pseudoinverse and eigenvalue methods.
- `integrate`: sampled-data rules and adaptive quadrature, including infinite intervals.
- `interpolate`: linear, PCHIP and cubic spline interpolation for scalar and vector-valued data.
- `numdiff`: finite-difference derivatives, gradients, Jacobians and Hessians.
- `ode`: fixed-step and adaptive Runge-Kutta solvers, an adaptive implicit solver for stiff problems, event detection and velocity Verlet integration.
- `optimize`: derivative-free and quasi-Newton minimization, Levenberg-Marquardt nonlinear least squares and curve fitting with parameter uncertainties.
- `roots`: bisection, Brent and secant methods, plus quasi-Newton system solving.
- `special`: Bessel functions of integer order, the error function and its complement, and the gamma function and its logarithm.
- `math`: clipping, signed magnitude, approximate equality and seeded random numbers.
- Native ESM package with a package-root entry point and focused subpath exports, bundled type declarations and no runtime dependencies.

[Unreleased]: https://github.com/HugoMVale/numerics-js/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/HugoMVale/numerics-js/releases/tag/v0.2.0
[0.1.0]: https://github.com/HugoMVale/numerics-js/releases/tag/v0.1.0
