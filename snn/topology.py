# -*- coding: utf-8 -*-
"""Network wiring used by the two legacy experiments.

All arrays describe the synapse population in *creation order*, which is the
order the legacy code used when appending synapses to a neuron's list.  The
vectorised simulator relies on this order to reproduce the floating point
summation order of the original code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .config import SimulationConfig


@dataclass
class NetworkSpec:
    """Description of a conductance-based LIF network with STDP synapses.

    Neuron indexing is "input first": input neurons are ``0 .. n_input - 1``
    and output (hidden) neurons are ``n_input .. n_input + n_outputs - 1``.
    ``post_idx`` stores the index into the output-neuron array (0-based).
    """

    exc_trains: List[np.ndarray]
    inh_trains: List[np.ndarray]
    n_input: int
    n_outputs: int

    pre_idx: np.ndarray  # (n_syn,) int -> combined neuron index
    post_idx: np.ndarray  # (n_syn,) int -> output neuron index
    is_excitatory: np.ndarray  # (n_syn,) bool -> associative (STDP) excitatory synapse
    init_weight: np.ndarray  # (n_syn,)
    e_syn: np.ndarray  # (n_syn,) reversal potential (mV)
    tau_syn: np.ndarray  # (n_syn,) conductance time constant (ms)
    source_kind: np.ndarray  # (n_syn,) int: 0 exc-input, 1 inh-input, 2 hidden-exc, 3 hidden-inh

    @property
    def n_synapses(self) -> int:
        return int(self.pre_idx.shape[0])

    @property
    def n_hidden(self) -> int:
        return self.n_outputs


class _SynapseBuilder:
    def __init__(self, config: SimulationConfig, n_input: int, n_outputs: int):
        self.config = config
        self.n_input = n_input
        self.n_outputs = n_outputs
        self.pre: List[int] = []
        self.post: List[int] = []
        self.is_exc: List[bool] = []
        self.weight: List[float] = []
        self.e_syn: List[float] = []
        self.tau_syn: List[float] = []
        self.kind: List[int] = []

    def add(self, pre: int, post: int, group: str, kind: int) -> None:
        exc, inh = self.config.exc, self.config.inh
        if group == "exc":
            syn = exc
            is_exc = True
        elif group == "inh":
            syn = inh
            is_exc = False
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown synapse group: {group}")
        self.pre.append(pre)
        self.post.append(post)
        self.is_exc.append(is_exc)
        self.weight.append(float(syn.weight))
        self.e_syn.append(float(syn.e_syn))
        self.tau_syn.append(float(syn.tau_syn))
        self.kind.append(kind)

    def build(self, exc_trains, inh_trains) -> NetworkSpec:
        return NetworkSpec(
            exc_trains=list(exc_trains),
            inh_trains=list(inh_trains),
            n_input=self.n_input,
            n_outputs=self.n_outputs,
            pre_idx=np.asarray(self.pre, dtype=np.int64),
            post_idx=np.asarray(self.post, dtype=np.int64),
            is_excitatory=np.asarray(self.is_exc, dtype=bool),
            init_weight=np.asarray(self.weight, dtype=np.float64),
            e_syn=np.asarray(self.e_syn, dtype=np.float64),
            tau_syn=np.asarray(self.tau_syn, dtype=np.float64),
            source_kind=np.asarray(self.kind, dtype=np.int64),
        )


def build_ego_network(
    config: SimulationConfig,
    exc_trains: Sequence[np.ndarray],
    inh_trains: Sequence[np.ndarray],
) -> NetworkSpec:
    """Experiment 1: a single read-out neuron driven by all input synapses."""
    n_input = config.num_exc_syn + config.num_inh_syn
    builder = _SynapseBuilder(config, n_input=n_input, n_outputs=1)
    for i in range(config.num_exc_syn):
        builder.add(pre=i, post=0, group="exc", kind=0)
    for i in range(config.num_inh_syn):
        builder.add(pre=config.num_exc_syn + i, post=0, group="inh", kind=1)
    return builder.build(exc_trains, inh_trains)


def build_random_network(
    config: SimulationConfig,
    exc_trains: Sequence[np.ndarray],
    inh_trains: Sequence[np.ndarray],
    seed: Optional[int] = None,
) -> NetworkSpec:
    """Experiment 2: random recurrent network on top of the input population.

    Wiring follows the legacy ``create_neuron_synapse_networkx``:

    * every excitatory / inhibitory input neuron projects onto one uniformly
      chosen hidden neuron;
    * ``n_hidden_syns`` recurrent connections between hidden neurons are
      sampled without repetition (in either direction) and without
      self-loops; a fraction ``hidden_exc_fraction`` is excitatory.
    """
    rng = np.random.default_rng(seed)
    n_input = config.num_exc_syn + config.num_inh_syn
    n_hidden = config.n_hidden
    builder = _SynapseBuilder(config, n_input=n_input, n_outputs=n_hidden)

    for i in range(config.num_exc_syn):
        post = int(rng.integers(0, n_hidden))
        builder.add(pre=i, post=post, group="exc", kind=0)

    for i in range(config.num_inh_syn):
        post = int(rng.integers(0, n_hidden))
        builder.add(pre=config.num_exc_syn + i, post=post, group="inh", kind=1)

    used_pairs: set[tuple[int, int]] = set()
    max_pairs = n_hidden * (n_hidden - 1)
    if config.n_hidden_syns > max_pairs:
        raise ValueError(
            f"n_hidden_syns={config.n_hidden_syns} exceeds available ordered "
            f"pairs without 2-cycles ({max_pairs // 2})"
        )
    target = min(config.n_hidden_syns, n_hidden * (n_hidden - 1) // 2)
    while len(used_pairs) < target:
        pre = int(rng.integers(0, n_hidden))
        post = int(rng.integers(0, n_hidden))
        if pre == post or (pre, post) in used_pairs or (post, pre) in used_pairs:
            continue
        used_pairs.add((pre, post))
        group = "exc" if rng.random() < config.hidden_exc_fraction else "inh"
        kind = 2 if group == "exc" else 3
        builder.add(pre=n_input + pre, post=post, group=group, kind=kind)

    return builder.build(exc_trains, inh_trains)
