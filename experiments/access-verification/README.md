# access-verification

Correctness checks of the pipeline against closed forms (IEEE Access version).

| Check | Reference |
|---|---|
| Single-link MIMO, projected gradient method from 21 starting points | water-filling capacity |
| AD gradient at the optimized precoder and at random precoders | Palomar-Verdu closed form |
| AD gradient | central finite differences |
| Virtual edge (precoder as an edge S -> X, fixed edge X -> Y) | water-filling capacity |
| Diamond network: covariance blocks and I(S;Y) from the K-recursion | closed form (I - A)^{-1} D (I - A)^{-H} |

- Run: `uv run python experiments/access-verification/run.py` (a few seconds).
- Inputs are generated from the seeds in `config.yaml` and stored in
  `results/results.npz` (channel, starting points, diamond edge matrices).
- All starting points are run and stored; nothing is discarded.
- The channel is a new realization (the realization used in the earlier
  journal draft was not stored), so the values differ from that draft.
