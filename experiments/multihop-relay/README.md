# multihop-relay (multi-hop MIMO relay network, weighted sum-rate)

Experiment of the conference version (IEEE ITW 2027, Section V-C); its driver
is also used by the journal version (`../access-multihop`,
`../access-multihop-ensemble`).

## Content

- Network: 12 nodes, namely 2 sources, 9 relays (3 layers × 3), and 1
  destination; 4 antennas per node. Edges are drawn independently between
  layers (probability 0.6 between adjacent layers, 0.6 × 0.5^(k−1) for an edge
  that spans k layers). Every edge carries a 4×4 channel with CN(0,1) entries.
  Noise variance 1.
  - The generation rule and the acceptance conditions (connectivity only; no
    rate is looked at) are fixed in `network.py`. The seed starts at 7 and is
    increased by 1 until the conditions hold. Seeds 7–16 are rejected (the
    reasons are recorded in `metadata.json`); **seed 17 is accepted**.
  - Accepted network: 22 edges (20 between adjacent layers, 2 that skip
    layers).
- Relays: a relay multiplies its received vector by a matrix F_r (relay
  precoding matrix) and retransmits it (matrix AF). The restriction
  F_r = g_r I is scalar AF. The sources are isotropic (covariance I, power 4).
- Constraint: radiated power of each relay, tr(F_r K_rr F_r^H) ≤ 4. With the
  whitening F̂_r = F_r L_r (K_rr = L_r L_r^H) it becomes a fixed ball, and
  F_r = F̂_r L_r^{-1} is recovered in topological order within the forward
  computation (`model.py`).
- Objective: U_w = (w1 − w2) I1 + w2 I12, with I1 = I(S1;V_t|S2) and
  I12 = I(S1,S2;V_t), in nats. `w21` (w = (2, 1), shown in the paper) and
  `w11` (sum rate).
- Schemes:
  - scalar AF, full power: g_r positive real, fixed at full power; no
    optimization.
  - scalar AF, optimized: the complex gains g_r are optimized.
  - matrix AF, optimized: the matrices F_r are optimized.
- Optimization: projected gradient method with a backtracking line search
  (`../common/pga.py`). **The iteration budget is fixed at 1000** (the
  convergence has a long tail; see "Iteration budget" below). No
  early-stopping rule is used. A run ends before the budget only when no step
  increases the objective in double precision (`step_underflow`); the figure
  marks such end points.
- Starting points: 21. Start 0 is scalar AF at full power (for matrix AF, the
  matrices that represent the same design). Starts 1–20 are random (the
  variable of each relay scaled to full power). **The results of all starting
  points are stored; none is excluded.**

## Run

From the repository root:

```
uv run pytest experiments/multihop-relay -q         # tests (13 items)
uv run python experiments/multihop-relay/run.py     # experiment (about 14 min)
```

`--config` and `--results-dir` change the configuration and the output folder
(for trials).

## Results (run on 2026-12-12; numbers from `results/`)

| Problem | Scheme | Start 0 | Min / median / max over 21 starts |
|---|---|---|---|
| w = (2, 1) | scalar AF, full power | 4.5534 | — |
| | scalar AF, optimized | 7.5626 | 7.1747 / 7.5210 / 7.5626 |
| | matrix AF, optimized | 13.2592 | 13.1299 / 13.2375 / 13.2963 |
| w = (1, 1) | scalar AF, full power | 3.0973 | — |
| | scalar AF, optimized | 4.6171 | 4.4574 / 4.6171 / 4.6171 |
| | matrix AF, optimized | 8.0889 | 8.0889 / 8.1619 / 8.1944 |

- w = (2, 1), matrix AF, start 0: (I1, I2, I12) = (5.5446, 4.3621, 7.7146);
  corner point (R1, R2) = (5.5446, 2.1700).
- Radiated power: with matrix AF, 4.000000 (exactly the budget) for all
  starts and all relays. With scalar AF, optimized (w = (2, 1)), some relays
  do not exhaust the budget (one relay at 0.67 for start 0).
- The final values of scalar AF, optimized (w = (2, 1)) fall into 7.563 (9
  starts), about 7.52 (7 starts, still on the way to 7.563 within the
  iteration budget), and 7.175 (5 starts). In a preliminary run with 3000
  iterations, 16 starts ended at 7.563 and 5 at 7.175. There are at least two
  local solutions.
- Runs that ended before the budget: scalar AF, optimized, w = (2, 1): 7 of
  21 (724–979 iterations); w = (1, 1): all 21 (418–575 iterations). All
  matrix AF runs used the 1000 iterations.
- Whether the values are globally optimal is not known (no upper bound).

## Iteration budget

The objective rises strongly in the first 100 iterations and then keeps
increasing very slowly. For start 0, matrix AF, w = (2, 1): 12.816 after 100
iterations, 13.176 after 300, 13.259 after 1000, 13.316 after 20000
(`w21_matrix_long_U`). A budget 20 times larger increases the value by
0.43 %. The differences between the final values of the random starts contain
both differences between local solutions and unfinished convergence.

## Reproducibility check

Against a preliminary run with a budget of 3000 iterations and a preliminary
run with an early-stopping rule (both in separate processes), the common part
of all 252 trajectories (U, pentagon, step sizes) agreed bit for bit, as did
the channels, the network, all starting points, and the trajectory of the long
run.

## Tests (`test_multihop.py`)

1. The network is valid, contains layer-skipping edges, and its generation is
   deterministic.
2. The radiated power equals the squared norm of the whitened variable
   (matrix, scalar).
3. Rates and radiated powers agree to within 1e-10 with an independent
   computation that does not use the K-recursion (the linear system of the
   whole network solved by a matrix inverse).
4. The AD gradient agrees with central differences.
5. A scalar AF design can be reproduced with the matrix variables.
6. The projection is correct.
7. The projected gradient method is monotone and satisfies the power
   constraints.
8. Matrix AF started from a scalar AF design does not end below it.

Note: several experiment folders contain a `model.py`. Run the tests folder by
folder; `pytest experiments` collects them together and fails on the name
clash.
