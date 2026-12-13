# it-du-experiments

Code, configurations, and result files of the numerical experiments of

> T. Wadayama and S. Na, "Information-Theoretic Deep Unfolding: Mutual
> Information Optimization for Linear Gaussian Wireless Networks,"

and of its conference version (IEEE ITW 2027).

The experiments optimize mutual informations and conditional mutual
informations on linear Gaussian directed acyclic graphs by a projected
gradient method. They are built on two open-source libraries:

- [`cmi-dag`](https://github.com/wadayama/cmi-dag): declaration of the DAG,
  K-recursion, conditional mutual information;
- [`pga-toolbox`](https://github.com/wadayama/pga-toolbox): projected gradient
  methods (used in `access-pga-toolbox-check` only; the other experiments use
  the loop in `experiments/common/pga.py`, which implements the same Armijo
  rule along the projection arc).

All mutual informations are in nats. All computations use PyTorch in
`complex128` on a CPU.

## Using the framework for your own problem

The quickest start is the minimal example, a relay network with a direct
link, about 30 lines of code:

    uv sync
    uv run python examples/minimal.py

A design problem has three parts, and only these change from one problem to
the next:

1. **The DAG and the objective.** Declare the sources and, for each node, its
   parents with the edge matrices and its noise covariance
   (`cmi_dag.GaussianDAG`). Any conditional mutual information between groups
   of nodes is `dag.cmi(A=[...], B=[...], C=[...])`; an objective is any
   differentiable combination of such terms (a weighted sum-rate, a difference
   of two mutual informations, a Lagrangian). The gradient comes from
   automatic differentiation.
2. **The constraints.** Give the Euclidean projection onto the feasible set;
   `pga-toolbox` has the projections onto Frobenius balls and onto a total
   power constraint.
3. **The optimizer.** `pga_toolbox.pga_ascent_armijo` runs the projected
   gradient method with the Armijo rule. The same library has a spectral
   variant and a batched multi-start variant that also runs on a GPU.

Where to look next:

| If your problem has ... | start from |
|---|---|
| one objective, Frobenius or total power budgets | `examples/minimal.py`, `experiments/access-pga-toolbox-check` |
| several users, rate-region bounds | `experiments/mac-weighted-sum-rate` |
| a negative weight or a constraint on a mutual information | `experiments/wiretap-secrecy` |
| relays with constraints on the radiated power, many nodes | `experiments/multihop-relay` (`model.py` has the change of variables) |
| a known optimum to check against | `experiments/access-verification`, `experiments/access-basic-topologies` |

Tutorials and worked examples of the libraries:

- `cmi-dag`: [tutorials 1–5](https://github.com/wadayama/cmi-dag/tree/main/docs)
  (installation and a first conditional MI, several sources and conditional
  covariances, rate functions and projected gradient ascent, objectives with
  negative weights, a random multiple-access network),
  [examples](https://github.com/wadayama/cmi-dag/tree/main/examples), and
  [`MATH.md`](https://github.com/wadayama/cmi-dag/blob/main/MATH.md);
- `gaussian-dag` (single source, single sink):
  [tutorials 1–5](https://github.com/wadayama/gaussian-dag/tree/main/docs) and
  [examples](https://github.com/wadayama/gaussian-dag/tree/main/examples)
  (single-link MIMO, diamond network, amplify-and-forward relay, input
  covariance, multilayer network);
- `pga-toolbox`: the quick start in its
  [README](https://github.com/wadayama/pga-toolbox#readme),
  [`MATH.md`](https://github.com/wadayama/pga-toolbox/blob/main/MATH.md), and
  [examples](https://github.com/wadayama/pga-toolbox/tree/main/examples).

The code and its comments are in English and each experiment is one
self-contained folder, so an AI coding assistant can be pointed at the folder
closest to your problem and asked to adapt it.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

    uv sync

The versions of all packages, including the commits of `cmi-dag` and
`pga-toolbox`, are fixed in `uv.lock`.

## Experiments

Every folder under `experiments/` holds `config.yaml` (all parameters and
seeds), `run.py`, a `README.md`, and `results/` (`results.npz` with the
arrays, `metadata.json` with the configuration, a summary, and the software
versions). The stored results are those used in the papers; running an
experiment overwrites them.

Run from the repository root, e.g.

    uv run python experiments/access-mac/run.py

### Journal version

| Folder | Content | Time |
|---|---|---|
| `access-verification` | single-link MIMO against the water-filling capacity, AD gradient against the Palomar–Verdú closed form and finite differences, virtual-edge formulation, covariance of a diamond network against the closed form | seconds |
| `access-basic-topologies` | diamond network (against water-filling after noise whitening) and two-hop relay with a radiated-power constraint | about a minute |
| `access-mac` | two-user MIMO MAC, weighted sum-rate, against the global optimum of the equivalent convex problem | seconds |
| `access-wiretap` | MIMO wiretap channel, rate–leakage trade-off, and a single-antenna receiver against the closed-form secrecy capacity | under a minute |
| `access-multihop` | multi-hop relay network with nine relays and layer-skipping edges; matrix and scalar amplify-and-forward | about 15 minutes |
| `access-multihop-ensemble` | the same experiment on 10 networks drawn by the same rule (10 processes) | about 15 minutes |
| `access-pga-toolbox-check` | single link and MAC solved with `cmi-dag` and `pga-toolbox` alone | seconds |

`access-mac`, `access-wiretap`, and `access-multihop` run the drivers of the
conference-version folders below with their own `config.yaml`, which selects
the Armijo rule.

### Conference version

| Folder | Content |
|---|---|
| `mac-weighted-sum-rate` | two-user MIMO MAC, weighted sum-rate |
| `wiretap-secrecy` | MIMO wiretap channel |
| `multihop-relay` | multi-hop relay network |

### Reproducibility

All ten experiments were rerun in a fresh environment installed from
`uv.lock` and compared array by array with the stored results. Every array
was bit-identical, except the recorded run times. The check was made on the
machine and operating system that produced the stored results (macOS on
arm64, CPU, double precision); on another platform, differences at the level
of rounding errors are possible.

### Shared code

`experiments/common/pga.py` is the projected gradient method with a
backtracking line search along the projection arc; `experiments/common/meta.py`
records the execution environment.

## Tests

Run the tests folder by folder (several folders contain a module named
`model.py`, so collecting them together fails on the name clash):

    uv run pytest experiments/mac-weighted-sum-rate -q
    uv run pytest experiments/wiretap-secrecy -q
    uv run pytest experiments/multihop-relay -q

## Figures and table of the journal version

The scripts read the stored result files and write to `figures/` and
`tables/`:

    uv run python scripts/plot_basic.py
    uv run python scripts/plot_mac.py
    uv run python scripts/plot_wiretap.py
    uv run python scripts/plot_relay.py
    uv run python scripts/make_ensemble_table.py

## License

MIT; see `LICENSE`.
