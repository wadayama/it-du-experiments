# access-pga-toolbox-check

Check that the two public libraries alone reproduce results of the paper:

- `cmi-dag`: declaration of the DAG and the conditional MIs;
- `pga-toolbox`: projected gradient ascent with the Armijo rule along the
  projection arc (`pga_ascent_armijo`) and the projection onto the total power
  constraint.

The optimization loop of `experiments/common/pga.py`, with which all
experiments of the paper were run, is not used here.

## Problems

| Problem | Objective | Inputs and reference |
|---|---|---|
| single link | I(S;Y), Y = H F S + N, ‖F‖_F² ≤ P | `access-verification` (H, 21 starting points, water-filling capacity, final values) |
| two-user MAC | (w1 − w2) I(S1;Y\|S2) + w2 I(S1,S2;Y), w = (2, 1) | `access-mac` (H1, H2, 21 starting points, convex benchmark, final values) |

Channels and starting points are read from the result files of the reference
experiments; no random numbers are drawn here. Line-search parameters are
those of the paper (σ = 1e-4, backtracking factor 0.5, growth factor 1.2,
first trial step 0.01); see `config.yaml`.

## Run

    uv run python experiments/access-pga-toolbox-check/run.py

Writes `results/results.npz` (final values, iteration counts, trajectories,
final powers, reference values) and `results/metadata.json` (configuration,
summary, package versions, commits of cmi-dag and pga-toolbox).

## Differences from the reference implementation

- pga-toolbox opens every iteration with `min(e * grow, e_max)`, also the
  first one, so `e0 = first_trial_step / grow`.
- The MAC reference runs stop by a window rule (gain over 50 iterations below
  1e-12 |U|); pga-toolbox runs until no step is accepted. The iteration counts
  therefore differ; the final values are compared.
