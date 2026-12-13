# access-multihop-ensemble

Repeats the multi-hop relay experiment of `experiments/access-multihop`
(weights (2,1); matrix AF and optimized scalar AF from 21 starting points
each; full-power scalar AF) on 10 networks drawn by the same generation rule.

- Network 1 is the network of `experiments/access-multihop`; network k + 1 is
  the first valid network at the seeds following the one used by network k.
  The rule and the number of networks were fixed before the runs.
- All networks and all starting points are stored in `results/results.npz`
  (keys `netKK_*`); nothing is selected or dropped.
- Run: `uv run python experiments/access-multihop-ensemble/run.py`
  (one process per network; results do not depend on the number of processes).
