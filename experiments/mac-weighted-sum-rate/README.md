# mac-weighted-sum-rate (two-user MIMO MAC, weighted sum-rate)

Experiment of the conference version (IEEE ITW 2027, Section V-A); its driver
is also used by the journal version (`../access-mac`).

## Content

- Model: Y = H1 F1 S1 + H2 F2 S2 + N, d = 4, noise variance 1, sum power
  constraint ‖F1‖² + ‖F2‖² ≤ 8. The channel and the equal-power starting point
  are one realization, the same as in the originally submitted conference
  manuscript (`inputs/channel.npz`; this folder is self-contained).
- Objective: U_w = (w1 − w2) I1 + w2 I12, with I1 = I(S1;Y|S2) and
  I12 = I(S1,S2;Y), in nats.
  - `w21`: w = (2, 1), the problem shown in the paper: the weighted sum-rate
    at the corner point (R1, R2) = (I1, I12 − I1).
  - `w11`: w = (1, 1), the sum rate; its optimum is the sum capacity under the
    sum power constraint.
- Method: projected gradient method with a backtracking line search
  (`../common/pga.py`). The conditional MIs are computed with cmi-dag and the
  gradient by automatic differentiation.
- Starting points: 21. Start 0 is the equal-power point of the submitted
  manuscript; starts 1–20 have i.i.d. CN(0,1) entries scaled to total power 8
  (seeds in `config.yaml`). **The results of all starting points are stored;
  none is excluded.**
- Benchmark: the concave problem in the input covariances (Q1, Q2), solved
  with CVXPY (Clarabel) (`benchmark.py`).
- Optimality certificate: the upper bound that follows from the first-order
  condition of a concave function (Frank–Wolfe gap), computed with NumPy. It
  applies to any feasible point and is evaluated both at the solver's solution
  and at the end points Q_k = F_k F_k^H of the projected gradient method.

## Run

From the repository root:

```
uv run pytest experiments/mac-weighted-sum-rate -q      # tests (9 items)
uv run python experiments/mac-weighted-sum-rate/run.py  # experiment (about 6 s)
```

## Output

- `results/results.npz`: channel, all starting points, the trajectory of every
  start (`<name>_startNN_U`, `_pentagon` (I1, I2, I12), `_eta`), final values,
  final precoders, the benchmark solution and its certificate.
- `results/metadata.json`: copy of the configuration, execution environment
  (versions, cmi-dag commit, repository commit), run time, summary.

## Results (run on 2026-12-12; numbers from `results/`)

| Problem | Initial value (start 0) | Final value (start 0) | Iterations | Convex solver | Optimality gap of the end point (upper bound) | Spread of the final values over 21 starts |
|---|---|---|---|---|---|---|
| w = (2, 1) | 15.118738 | 18.786787302 | 46 | 18.786786998 | 2.9e-13 (worst 1.6e-12) | < 1e-12 |
| w = (1, 1) | 8.815313 | 10.425148878 | 115 | 10.425148652 | 5.3e-14 (worst 7.0e-14) | < 1e-12 |

- For all 21 starting points, the certificate guarantees that the end point of
  the projected gradient method is within 1e-11 nats of the global optimum.
- The value of the convex solver is 2–3e-7 below the final value. This is the
  accuracy of the solver (the certificate of the solver's own solution is
  about 1e-4; the gap is first order in the error of the solution, the error
  of the objective second order).
- End point for w = (2, 1): (I1, I2, I12) = (8.5240, 2.0340, 10.2628); corner
  point (R1, R2) = (8.5240, 1.7388); powers ‖F1‖² = 6.971, ‖F2‖² = 1.029.
- End point for w = (1, 1): (I1, I2, I12) = (8.1133, 2.6281, 10.4251); the sum
  capacity is 10.4251 nats.
- The stop reason is `step_underflow` for all starting points (the step size
  that still increases the objective fell below 1e-14: convergence in double
  precision).

## Reproducibility check

On 2026-12-12 the experiment was run twice in a row; all arrays of
`results.npz` agreed bit for bit. At start 0, (I1, I2, I12) agrees with the
initial value of the earlier experiment (6.3034, 4.9344, 8.8153).

## Tests (`test_mac.py`)

1. The conditional MIs of cmi-dag agree with the textbook log-det formulas to
   within 1e-12.
2. The AD gradient agrees with central differences.
3. The projection is feasible, idempotent, and leaves interior points
   unchanged.
4. The projected gradient method is monotone and feasible.
5. The benchmark agrees with the water-filling capacity when user 2 is absent.
6. The certificate of the benchmark and the certificate of the end point of
   the projected gradient method are consistent (three weight pairs).
7. The evaluations in terms of covariances and of precoders agree.

Note: several experiment folders contain a `model.py`. Run the tests folder by
folder; `pytest experiments` collects them together and fails on the name
clash.
