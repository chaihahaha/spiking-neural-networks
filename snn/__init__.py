"""Vectorised refactor of the original LIF + STDP simulation code.

The original scripts live in ``legacy/`` for reference; this package provides
the cleaned-up, tested and reproducible implementation, plus a biophysical
simulator (:mod:`snn.biophys`) and local biological plasticity rules
(:mod:`snn.plasticity`) inspired by the INCF course *Computational Modeling of
Neuronal Plasticity* and post-course neuroscience advances.
"""

from .biophys import (
    BioNeuronParams,
    BioSimulationResult,
    BioSynapseParams,
    BiophysicalSNN,
)
from .config import SimulationConfig, default_config
from .plasticity import (
    PLASTICITY_REGISTRY,
    BTSPRule,
    BurstDependentPlasticity,
    CalciumPlasticity,
    IntrinsicPlasticity,
    PairwiseSTDP,
    SynapticNormalization,
    SynapticScaling,
    ThreeFactorRule,
    TripletSTDP,
    make_rule,
    run_protocol,
)
from .simulator import SimulationResult, VectorizedSNNSimulator

__all__ = [
    "SimulationConfig",
    "default_config",
    "SimulationResult",
    "VectorizedSNNSimulator",
    "BiophysicalSNN",
    "BioNeuronParams",
    "BioSynapseParams",
    "BioSimulationResult",
    "PairwiseSTDP",
    "TripletSTDP",
    "CalciumPlasticity",
    "ThreeFactorRule",
    "BTSPRule",
    "BurstDependentPlasticity",
    "SynapticScaling",
    "SynapticNormalization",
    "IntrinsicPlasticity",
    "PLASTICITY_REGISTRY",
    "make_rule",
    "run_protocol",
]
