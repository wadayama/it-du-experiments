# wiretap-secrecy (MIMO wiretap channel, precoding with a leakage penalty)

Experiment of the conference version (IEEE ITW 2027, Section V-B); its driver
is also used by the journal version (`../access-wiretap`).

## Content

- Model: X = F S, Y = H_Y X + N_Y, Z = H_Z X + N_Z. Four antennas at the
  transmitter, the legitimate receiver, and the eavesdropper; noise variance
  1; ‖F‖² ≤ 8. The channel and the equal-power starting point are one
  realization, the same as in the originally submitted conference manuscript
  (`inputs/channel.npz`; this folder is self-contained).
- Objective: L_λ = I(S;Y) − λ I(S;Z), in nats. λ = 1 is an achievable secrecy
  rate under a Gaussian input with covariance F F^H. Being a difference
  (negative weight), it is not concave in F F^H, and the guarantee is limited
  to stationary points.
- Sweep of λ: {0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5}, 11 points.
- Method: projected gradient method with a backtracking line search
  (`../common/pga.py`). No early-stopping rule is used. Every run ended when
  no step increased the objective in double precision (`step_underflow`,
  39–628 iterations; the budget is 5000).
- Starting points: 21 (start 0 is the equal-power point, starts 1–20 are
  random, scaled to total power 8). **The results of all starting points are
  stored; none is excluded.**
- Comparison with closed forms:
  - λ = 0: water-filling capacity (capacity of H_Y under the total power
    constraint).
  - Legitimate receiver with a single antenna (a separate setting that uses
    the first row of H_Y, λ = 1): closed-form secrecy capacity
    (Khisti–Wornell Part I, Theorem 2; generalized eigenvalue).

## Run

From the repository root:

```
uv run pytest experiments/wiretap-secrecy -q         # tests (7 items)
uv run python experiments/wiretap-secrecy/run.py     # experiment (about 30 s)
```

## Results (run on 2026-12-12; numbers from `results/`)

| λ | L_λ (best) | I(S;Y) | I(S;Z) | Power used | Spread over 21 starts |
|---|---|---|---|---|---|
| 0 | 8.912476 | 8.9125 | 6.8713 | 8.000 | 7e-15 |
| 0.1 | 8.230850 | 8.9063 | 6.7541 | 8.000 | 9e-15 |
| 0.25 | 7.237240 | 8.8534 | 6.4645 | 8.000 | 1e-14 |
| 0.5 | 5.723085 | 8.5292 | 5.6122 | 8.000 | 6e-15 |
| 0.75 | 4.428516 | 7.9534 | 4.6998 | 8.000 | 1e-14 |
| 1 | 3.670755 | 5.7224 | 2.0516 | 8.000 | 2e-14 |
| 1.25 | 3.237677 | 5.0453 | 1.4461 | 8.000 | 9e-15 |
| 1.5 | 2.927542 | 4.5315 | 1.0693 | 8.000 | 8e-15 |
| 2 | 2.499051 | 3.8935 | 0.6972 | 8.000 | 5e-15 |
| 3 | 1.979955 | 3.1316 | 0.3839 | 6.208 | 9e-14 |
| 5 | 1.430664 | 2.4384 | 0.2016 | 2.962 | 5e-14 |

- **For every λ, the 21 starting points converged to the same value** (spread
  below 1e-13). Global optimality has not been verified, but no second
  stationary point was found.
- λ = 1 (equal-power start): the secrecy rate goes from 1.5109 to 3.6708 nats
  (125 iterations); I(S;Y) from 8.2300 to 5.7224, I(S;Z) from 6.7191 to
  2.0516.
- λ = 0: the final value 8.9124760868 agrees with the water-filling capacity
  8.9124760868.
- For λ ≥ 3 the power budget is not exhausted (2.96 at λ = 5): with a large
  leakage penalty, reducing the power pays off.
- Legitimate receiver with a single antenna: the final value 1.7850386065
  (all 21 starts) agrees with the closed-form secrecy capacity 1.7850386065.
- Difference from the originally submitted manuscript: its point at λ = 5
  (fixed step size, 200 iterations, (I(S;Y), I(S;Z)) = (2.73, 0.488)) had not
  converged. Here the run converges to (2.438, 0.202), and the curve of the
  sweep is monotone.

## Reproducibility check

On 2026-12-12 the experiment was run twice in a row; all arrays of
`results.npz` agreed bit for bit.

## Tests (`test_wiretap.py`)

1. The values of cmi-dag agree with the textbook log-det formulas.
2. The AD gradient agrees with central differences.
3. The water-filling capacity is reached at λ = 0.
4. With a single receive antenna, the final value does not exceed the
   closed-form secrecy capacity and agrees with it at the best start (three
   channels).
5. The closed-form value agrees with the secrecy rate of beamforming along the
   generalized eigenvector (check of the implementation of the closed form).

Note: several experiment folders contain a `model.py`. Run the tests folder by
folder; `pytest experiments` collects them together and fails on the name
clash.
