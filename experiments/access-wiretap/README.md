# access-wiretap

IEEE Access version of `experiments/wiretap-secrecy` (mimo wiretap channel, leakage-penalized objective).

- Model, input data (channels / network), starting points, iteration budgets:
  identical to `experiments/wiretap-secrecy`; the driver and model code of that folder
  are reused (`run.py` here is a thin wrapper).
- Difference: the line search accepts a step only if it satisfies the Armijo
  sufficient-increase condition along the projection arc (`armijo_sigma` in
  `config.yaml`), and the trial step is clipped to a fixed interval. The ITW
  2027 version accepts any strict increase.
- Run: `uv run python experiments/access-wiretap/run.py`
- Output: `results/results.npz`, `results/metadata.json` (same keys as the
  ITW 2027 version).
