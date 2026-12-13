# access-basic-topologies

End-to-end MI maximization on the diamond network and the two-hop relay
(projected gradient method, Armijo rule, 21 starting points each). With the
single-link and virtual-edge runs of `experiments/access-verification`, these
are the four basic topologies of the paper.

- Diamond: reference = water-filling on the equivalent single link with
  colored noise (computed in `run.py`).
- Two-hop relay: radiated-power constraint via whitening; no reference.
- Run: `uv run python experiments/access-basic-topologies/run.py`
