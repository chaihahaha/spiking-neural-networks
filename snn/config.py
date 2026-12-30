# -*- coding: utf-8 -*-
"""Simulation parameters, grouped into small immutable dataclasses.

The defaults reproduce ``legacy/Parameters_Int_and_Fire.py`` one-to-one.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class NeuronParams:
    """Leaky integrate-and-fire neuron (conductance based)."""

    tau_mem: float = 20.0  # membrane time constant (ms)
    e_leak: float = -60.0  # leak reversal potential (mV)
    v_reset: float = -70.0  # reset voltage after a spike (mV)
    v_thresh: float = -50.0  # spike threshold (mV)


@dataclass(frozen=True)
class SynapseGroupParams:
    """Parameters shared by all synapses of one type."""

    e_syn: float  # reversal potential (mV)
    tau_syn: float  # conductance decay time constant (ms)
    weight: float  # initial / source weight


@dataclass(frozen=True)
class STDPParams:
    """Pairwise exponential spike-timing dependent plasticity."""

    tau_ltp: float = 17.0
    a_ltp: float = 0.02
    tau_ltd: float = 34.0
    a_ltd: float = -0.01
    w_max: float = 40.0
    w_min: float = 0.0


@dataclass(frozen=True)
class CorrelationParams:
    """Correlation structure of the excitatory input spike trains."""

    c1: float = 0.2
    c2: float = 0.1
    tau_c: float = 20.0  # reserved for jittered correlations (not used yet)


@dataclass(frozen=True)
class SimulationConfig:
    # time base
    t_0: float = 0.0
    t_max: float = 30000.0
    time_step_sim: float = 1.0

    # neuron + synapse groups
    neuron: NeuronParams = field(default_factory=NeuronParams)
    exc: SynapseGroupParams = field(
        default_factory=lambda: SynapseGroupParams(e_syn=0.0, tau_syn=3.0, weight=0.5)
    )
    inh: SynapseGroupParams = field(
        default_factory=lambda: SynapseGroupParams(e_syn=-80.0, tau_syn=5.0, weight=1.0)
    )

    # input population
    num_exc_syn: int = 20
    num_inh_syn: int = 10
    firing_rate_e: float = 3.0  # Hz
    firing_rate_i: float = 10.0  # Hz

    # learning
    stdp: STDPParams = field(default_factory=STDPParams)
    correlation: CorrelationParams = field(default_factory=CorrelationParams)

    # network experiment defaults (legacy ``create_neuron_synapse_networkx``)
    n_hidden: int = 20
    n_hidden_syns: int = 100
    hidden_exc_fraction: float = 0.8

    @property
    def n_steps(self) -> int:
        return int(round((self.t_max - self.t_0) / self.time_step_sim))

    def replace(self, **kwargs) -> "SimulationConfig":
        return replace(self, **kwargs)


def default_config() -> SimulationConfig:
    """Configuration matching the legacy ``Parameters_Int_and_Fire.py``."""
    return SimulationConfig()
