"""Random layered relay network with layer-skipping edges.

Nodes are arranged in layers: layer 0 holds the two sources, layers
1..n_relay_layers hold the relays, and the last layer holds the sink. An edge
u -> v (layer(u) < layer(v)) is drawn independently with probability

    p(k) = edge_prob * skip_decay ** (k - 1),   k = layer(v) - layer(u),

so adjacent layers are connected with probability ``edge_prob`` and edges that
skip k - 1 layers become rarer with distance. Every edge carries a fixed d x d
channel matrix with i.i.d. CN(0, channel_sigma2) entries.

The generation rule and the validity conditions below are fixed before any
optimization is run. If the network drawn from ``network_seed`` violates a
validity condition, the seed is incremented by one until a valid network is
drawn; every rejected seed and the reason are returned and stored.

Validity (connectivity only; nothing here looks at rates):
  * every source has at least one outgoing edge,
  * every relay has at least one incoming and one outgoing edge,
  * the sink has at least one incoming edge,
  * the sink is reachable from each source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Network:
    n_nodes: int
    d: int
    layer: np.ndarray            # (n_nodes,) layer index of each node
    sources: list[int]
    relays: list[int]            # in topological (index) order
    sink: int
    edges: np.ndarray            # (n_edges, 2) rows (child, parent), parent < child
    H: np.ndarray                # (n_edges, d, d) complex channel of each edge
    noise_var: float
    seed: int

    def parents(self, node: int) -> list[tuple[int, int]]:
        """[(parent, edge_index)] of ``node``."""
        return [(int(p), e) for e, (c, p) in enumerate(self.edges) if c == node]


def _draw(seed: int, n_relay_layers: int, layer_width: int, d: int, edge_prob: float,
          skip_decay: float, channel_sigma2: float, noise_var: float) -> Network:
    rng = np.random.default_rng(seed)
    layer = [0, 0] + [l for l in range(1, n_relay_layers + 1) for _ in range(layer_width)] + [n_relay_layers + 1]
    layer = np.array(layer)
    n = len(layer)
    edges = []
    for child in range(n):
        for parent in range(child):
            k = int(layer[child] - layer[parent])
            if k >= 1 and rng.random() < edge_prob * skip_decay ** (k - 1):
                edges.append((child, parent))
    edges = np.array(edges, dtype=np.int64).reshape(-1, 2)
    H = (rng.standard_normal((len(edges), d, d)) + 1j * rng.standard_normal((len(edges), d, d)))
    H = H * np.sqrt(channel_sigma2 / 2.0)
    return Network(n_nodes=n, d=d, layer=layer, sources=[0, 1],
                   relays=list(range(2, n - 1)), sink=n - 1, edges=edges, H=H,
                   noise_var=noise_var, seed=seed)


def _invalid_reason(net: Network) -> str | None:
    children = {u: set() for u in range(net.n_nodes)}
    n_in = np.zeros(net.n_nodes, dtype=int)
    for c, p in net.edges:
        children[int(p)].add(int(c))
        n_in[int(c)] += 1
    for s in net.sources:
        if not children[s]:
            return f"source {s} has no outgoing edge"
    for r in net.relays:
        if n_in[r] == 0:
            return f"relay {r} has no incoming edge"
        if not children[r]:
            return f"relay {r} has no outgoing edge"
    if n_in[net.sink] == 0:
        return "sink has no incoming edge"
    for s in net.sources:
        seen, stack = {s}, [s]
        while stack:
            for v in children[stack.pop()]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if net.sink not in seen:
            return f"sink not reachable from source {s}"
    return None


def generate(network_seed: int, **kwargs) -> tuple[Network, list[dict]]:
    """Draw the first valid network at seeds network_seed, network_seed + 1, ..."""
    rejected = []
    seed = network_seed
    while True:
        net = _draw(seed, **kwargs)
        reason = _invalid_reason(net)
        if reason is None:
            return net, rejected
        rejected.append({"seed": seed, "reason": reason})
        seed += 1
        if seed - network_seed > 1000:
            raise RuntimeError("no valid network in 1000 seeds")
