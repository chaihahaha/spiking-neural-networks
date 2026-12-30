# -*- coding: utf-8 -*-
"""Local biological plasticity rules and homeostatic mechanisms.

Every rule implements a small per-step interface (:class:`PlasticityRule`)
used by :class:`snn.biophys.BiophysicalSNN`:

* :meth:`PlasticityRule.reset` allocates per-synapse state for an
  ``(n_post, n_pre)`` weight matrix;
* :meth:`PlasticityRule.step` receives a :class:`StepContext` (spikes,
  optional plateau / neuromodulator signals, current weights) and returns a
  weight-change matrix (or ``None``);
* :meth:`PlasticityRule.apply` adds the change to the weights, honouring an
  optional ``plastic_mask`` and per-rule weight bounds.

Implemented rules
-----------------
* :class:`PairwiseSTDP` -- classical pair-based exponential STDP (baseline);
* :class:`TripletSTDP` -- triplet rule of Pfister & Gerstner (2006);
* :class:`CalciumPlasticity` -- bistable calcium model of Graupner & Brunel
  (2012), parameters from Luboeinski & Tetzlaff (2021), optionally extended
  with the slow calcium integrator of Chindemi et al. (2022);
* :class:`ThreeFactorRule` -- eligibility trace + neuromodulator (Frémaux &
  Gerstner 2016; Gerstner et al. 2018; Bellec et al. 2020);
* :class:`BTSPRule` -- behavioral-timescale synaptic plasticity (Bittner et
  al. 2017; binary rule of Wu & Maass 2025);
* :class:`BurstDependentPlasticity` -- burst-dependent rule of Payeur et al.
  (2021);
* :class:`SynapticScaling` -- multiplicative homeostatic synaptic scaling
  (Turrigiano 1998);
* :class:`SynapticNormalization` -- per-neuron weight normalisation (the INCF
  course's synaptic normalisation lesson);
* :class:`IntrinsicPlasticity` -- threshold homeostasis (Triesch 2005).

The module also provides :func:`run_protocol`, a tiny single-synapse driver
used by tests and demonstration protocols, and :data:`PLASTICITY_REGISTRY`
for constructing rules by name.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


# ----------------------------------------------------------------------
# Shared interface
# ----------------------------------------------------------------------
@dataclass
class StepContext:
    """Per-step context handed to plasticity rules.

    Attributes
    ----------
    t, dt:
        Current simulation time and step size (ms).
    pre_spike:
        Boolean ``(n_pre,)`` presynaptic spike vector at this step.
    post_spike:
        Boolean ``(n_post,)`` postsynaptic spike vector at this step.
    plateau:
        Optional boolean ``(n_post,)`` dendritic plateau event vector (used by
        BTSP).
    neuromodulator:
        Optional third factor, either a scalar or a ``(n_post,)`` array.
    weights:
        Reference to the current ``(n_post, n_pre)`` weight matrix.  Rules
        that act multiplicatively on weights read them here; never modify the
        array in place from ``step`` -- return ``delta`` instead.
    """

    t: float
    dt: float
    pre_spike: np.ndarray
    post_spike: np.ndarray
    plateau: np.ndarray | None = None
    neuromodulator: float | np.ndarray | None = None
    weights: np.ndarray | None = None


class PlasticityRule:
    """Base class for event/state based local plasticity rules."""

    name: str = "plasticity"
    w_bounds: tuple[float | None, float | None] | None = None

    def reset(self, n_post: int, n_pre: int) -> None:
        self.n_post = int(n_post)
        self.n_pre = int(n_pre)

    def step(self, ctx: StepContext) -> np.ndarray | None:  # pragma: no cover
        raise NotImplementedError

    def apply(
        self,
        weights: np.ndarray,
        delta: np.ndarray | None,
        plastic_mask: np.ndarray | None = None,
    ) -> None:
        """Apply ``delta`` to ``weights`` in place (masked and clipped)."""
        if delta is None:
            return
        if plastic_mask is not None:
            delta = delta * plastic_mask
        weights += delta
        if self.w_bounds is not None:
            lo, hi = self.w_bounds
            if lo is not None:
                if plastic_mask is None:
                    np.maximum(weights, lo, out=weights)
                else:
                    np.maximum(weights, lo, out=weights, where=plastic_mask)
            if hi is not None:
                if plastic_mask is None:
                    np.minimum(weights, hi, out=weights)
                else:
                    np.minimum(weights, hi, out=weights, where=plastic_mask)


# ----------------------------------------------------------------------
# Pairwise STDP (baseline)
# ----------------------------------------------------------------------
class PairwiseSTDP(PlasticityRule):
    """Classical pair-based exponential STDP (Bi & Poo 1998; Song et al. 2000).

    With ``Δt = t_post - t_pre``::

        Δw = +a_plus  exp(-Δt / tau_plus)   for Δt > 0  (post after pre, LTP)
        Δw = -a_minus exp( Δt / tau_minus)  for Δt < 0  (pre after post, LTD)

    Both ``a_plus`` and ``a_minus`` are positive amplitudes.
    """

    name = "pairwise_stdp"

    def __init__(
        self,
        tau_plus: float = 20.0,
        tau_minus: float = 20.0,
        a_plus: float = 0.01,
        a_minus: float = 0.012,
        w_bounds: tuple[float | None, float | None] | None = (0.0, 1.0),
    ):
        self.tau_plus = float(tau_plus)
        self.tau_minus = float(tau_minus)
        self.a_plus = float(a_plus)
        self.a_minus = float(a_minus)
        self.w_bounds = w_bounds

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._pre_trace = np.zeros(n_pre, dtype=np.float64)
        self._post_trace = np.zeros(n_post, dtype=np.float64)

    def step(self, ctx: StepContext) -> np.ndarray | None:
        pre = ctx.pre_spike.astype(np.float64)
        post = ctx.post_spike.astype(np.float64)
        self._pre_trace *= np.exp(-ctx.dt / self.tau_plus)
        self._post_trace *= np.exp(-ctx.dt / self.tau_minus)

        dW = np.zeros((self.n_post, self.n_pre), dtype=np.float64)
        if post.any():
            dW += self.a_plus * np.outer(post, self._pre_trace)
        if pre.any():
            dW -= self.a_minus * np.outer(self._post_trace, pre)

        self._pre_trace += pre
        self._post_trace += post
        return dW


# ----------------------------------------------------------------------
# Triplet STDP (Pfister & Gerstner 2006)
# ----------------------------------------------------------------------
class TripletSTDP(PlasticityRule):
    """Triplet spike-timing-dependent plasticity (Pfister & Gerstner 2006).

    All-to-all version (Eqs. 3-4 of the paper).  On a postsynaptic spike::

        Δw =  A2+ r1(t) + A3+ r1(t) o2(t-ε)

    on a presynaptic spike::

        Δw = -A2- o1(t) - A3- o1(t) r2(t-ε)

    where ``r1`` / ``r2`` are presynaptic traces with time constants
    ``tau_plus`` / ``tau_x`` and ``o1`` / ``o2`` postsynaptic traces with
    ``tau_minus`` / ``tau_y``.  Traces are decayed first, read for the
    update and only afterwards incremented by the current spikes, which
    implements the ``t-ε`` evaluation of the paper.

    Defaults are the *all-to-all full* visual cortex fit of Table 3
    (``a2_plus=5e-10``, ``a3_plus=6.2e-3``, ``a2_minus=7e-3``,
    ``a3_minus=2.3e-4``, ``tau_x=101``, ``tau_y=125``, with
    ``tau_plus=16.8`` and ``tau_minus=33.7`` from Bi & Poo 2001).  The
    minimal model is obtained with ``a2_plus=0, a3_minus=0``; the hippocampal
    culture full fit uses ``a2_plus=6.1e-3, a3_plus=6.7e-3, a2_minus=1.6e-3,
    a3_minus=1.4e-3, tau_x=946, tau_y=27``.
    """

    name = "triplet_stdp"

    def __init__(
        self,
        tau_plus: float = 16.8,
        tau_minus: float = 33.7,
        tau_x: float = 101.0,
        tau_y: float = 125.0,
        a2_plus: float = 5e-10,
        a3_plus: float = 6.2e-3,
        a2_minus: float = 7.0e-3,
        a3_minus: float = 2.3e-4,
        w_bounds: tuple[float | None, float | None] | None = (0.0, 1.0),
    ):
        self.tau_plus = float(tau_plus)
        self.tau_minus = float(tau_minus)
        self.tau_x = float(tau_x)
        self.tau_y = float(tau_y)
        self.a2_plus = float(a2_plus)
        self.a3_plus = float(a3_plus)
        self.a2_minus = float(a2_minus)
        self.a3_minus = float(a3_minus)
        self.w_bounds = w_bounds

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._r1 = np.zeros(n_pre, dtype=np.float64)
        self._r2 = np.zeros(n_pre, dtype=np.float64)
        self._o1 = np.zeros(n_post, dtype=np.float64)
        self._o2 = np.zeros(n_post, dtype=np.float64)

    def step(self, ctx: StepContext) -> np.ndarray | None:
        dt = ctx.dt
        pre = ctx.pre_spike.astype(np.float64)
        post = ctx.post_spike.astype(np.float64)

        self._r1 *= np.exp(-dt / self.tau_plus)
        self._r2 *= np.exp(-dt / self.tau_x)
        self._o1 *= np.exp(-dt / self.tau_minus)
        self._o2 *= np.exp(-dt / self.tau_y)

        dW = np.zeros((self.n_post, self.n_pre), dtype=np.float64)
        if post.any():
            # A2+ r1_j + A3+ r1_j o2_i  (read before o2 is incremented)
            ltp = self.a2_plus * self._r1[None, :] + self.a3_plus * np.outer(
                self._o2, self._r1
            )
            dW += post[:, None] * ltp
        if pre.any():
            # -A2- o1_i - A3- o1_i r2_j
            ltd = self.a2_minus * self._o1[:, None] + self.a3_minus * np.outer(
                self._o1, self._r2
            )
            dW -= pre[None, :] * ltd

        self._r1 += pre
        self._r2 += pre
        self._o1 += post
        self._o2 += post
        return dW


# ----------------------------------------------------------------------
# Calcium-based plasticity (Graupner & Brunel 2012; Chindemi et al. 2022)
# ----------------------------------------------------------------------
class CalciumPlasticity(PlasticityRule):
    """Calcium-controlled bidirectional plasticity with a bistable switch.

    Follows Graupner & Brunel (2012, PNAS)::

        τ_ρ dρ/dt = -ρ (1 - ρ) (ρ* - ρ)
                    + γ_p (1 - ρ) Θ[c - θ_p]
                    - γ_d ρ Θ[c - θ_d]

    where ``ρ`` is the synaptic efficacy (read from ``ctx.weights``),
    ``ρ* = 0.5`` is the unstable fixed point separating the LTD (ρ→0) and
    LTP (ρ→1) basins, and ``c`` is a postsynaptic calcium concentration
    built from exponentially decaying presynaptic and postsynaptic spike
    transients (time constant ``tau_ca``)::

        dc/dt = -c / tau_ca + c_pre δ_pre + c_post δ_post

    Default values reproduce the hippocampal fit collected in Luboeinski &
    Tetzlaff (2021, Commun Biol, Table 2): ``c_pre=1.0``,
    ``c_post=0.2758``, ``tau_ca=48.8`` ms, ``tau_rho=688.4 s``,
    ``gamma_p=1645.6``, ``gamma_d=313.1``, ``theta_p=3.0``,
    ``theta_d=1.2``.  At low pairing frequencies calcium stays below the
    depression threshold (no change), intermediate frequencies fall between
    ``theta_d`` and ``theta_p`` (LTD) and high-frequency bursts exceed
    ``theta_p`` (LTP) -- the classic BCM-like frequency dependence.

    Two optional extensions are provided:

    * ``pre_delay_ms`` delays the presynaptic calcium influx (Luboeinski &
      Tetzlaff use 18.8 ms);
    * ``slow_tau_ms > 0`` adds the slow calcium integrator of Chindemi et al.
      (2022, Nat Commun): ``dc*/dt = -c*/tau* + c(t)`` with ``tau* = 70 s``
      by default; thresholds then act on ``c*`` (which has different units,
      so recalibrate ``theta_d`` / ``theta_p`` if you enable it);
    * ``noise_sigma > 0`` adds thresholded Langevin noise (strength
      ``noise_sigma``) for stochastic plasticity.
    """

    name = "calcium_plasticity"

    def __init__(
        self,
        c_pre: float = 1.0,
        c_post: float = 0.2758,
        tau_ca: float = 48.8,
        tau_rho: float = 688400.0,
        gamma_p: float = 1645.6,
        gamma_d: float = 313.1,
        theta_p: float = 3.0,
        theta_d: float = 1.2,
        rho_star: float = 0.5,
        pre_delay_ms: float = 0.0,
        slow_tau_ms: float = 0.0,
        noise_sigma: float = 0.0,
        seed: int = 0,
        w_bounds: tuple[float | None, float | None] | None = (0.0, 1.0),
    ):
        self.c_pre = float(c_pre)
        self.c_post = float(c_post)
        self.tau_ca = float(tau_ca)
        self.tau_rho = float(tau_rho)
        self.gamma_p = float(gamma_p)
        self.gamma_d = float(gamma_d)
        self.theta_p = float(theta_p)
        self.theta_d = float(theta_d)
        self.rho_star = float(rho_star)
        self.pre_delay_ms = float(pre_delay_ms)
        self.slow_tau_ms = float(slow_tau_ms)
        self.noise_sigma = float(noise_sigma)
        self.w_bounds = w_bounds
        self._rng = np.random.default_rng(seed)

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._ca_pre = np.zeros(n_pre, dtype=np.float64)
        self._ca_post = np.zeros(n_post, dtype=np.float64)
        self._pre_buffer: deque = deque()
        self._delay_steps: int | None = None
        self._c_slow = (
            np.zeros((n_post, n_pre), dtype=np.float64)
            if self.slow_tau_ms > 0
            else None
        )

    def step(self, ctx: StepContext) -> np.ndarray | None:
        if ctx.weights is None:
            raise RuntimeError("CalciumPlasticity requires ctx.weights")
        dt = ctx.dt
        pre = ctx.pre_spike.astype(np.float64)
        post = ctx.post_spike.astype(np.float64)

        if self._delay_steps is None:
            self._delay_steps = (
                int(round(self.pre_delay_ms / dt)) if self.pre_delay_ms > 0 else 0
            )
        if self._delay_steps > 0:
            self._pre_buffer.append(pre.copy())
            if len(self._pre_buffer) > self._delay_steps:
                delayed_pre = self._pre_buffer.popleft()
            else:
                delayed_pre = np.zeros(self.n_pre, dtype=np.float64)
        else:
            delayed_pre = pre

        decay = np.exp(-dt / self.tau_ca)
        self._ca_pre *= decay
        self._ca_post *= decay
        self._ca_pre += self.c_pre * delayed_pre
        self._ca_post += self.c_post * post

        c = self._ca_pre[None, :] + self._ca_post[:, None]

        if self._c_slow is not None:
            self._c_slow *= np.exp(-dt / self.slow_tau_ms)
            self._c_slow += c * dt
            c_eff = self._c_slow
        else:
            c_eff = c

        rho = ctx.weights
        above_p = (c_eff > self.theta_p).astype(np.float64)
        above_d = (c_eff > self.theta_d).astype(np.float64)
        drive = (
            -rho * (1.0 - rho) * (self.rho_star - rho)
            + self.gamma_p * (1.0 - rho) * above_p
            - self.gamma_d * rho * above_d
        )
        dW = drive * (dt / self.tau_rho)

        if self.noise_sigma > 0:
            dW += (
                self.noise_sigma
                * np.sqrt(dt / self.tau_rho)
                * self._rng.standard_normal(dW.shape)
                * above_d
            )
        return dW


# ----------------------------------------------------------------------
# Three-factor rule (eligibility trace + neuromodulator)
# ----------------------------------------------------------------------
class ThreeFactorRule(PlasticityRule):
    """Neuromodulated three-factor local learning rule.

    A local eligibility trace ``e_ij`` is built from pre/post coincidences in
    the same way as pairwise STDP and decays with ``tau_e``::

        e_ij  <- e_ij exp(-dt/tau_e)
                 + a_plus  [post]_i x_j  - a_minus  y_i [pre]_j
        dw_ij/dt = eta * M(t) * e_ij

    ``M(t)`` is the third factor (reward / neuromodulator) passed via
    ``ctx.neuromodulator`` (scalar or per-postsynaptic array).  When
    ``M(t) = 0`` no weight change occurs, which allows a delayed reward to
    reinforce eligibility traces left behind seconds earlier (Frémaux &
    Gerstner 2016; Gerstner et al. 2018; Bellec et al. 2020).
    """

    name = "three_factor"

    def __init__(
        self,
        tau_e: float = 1000.0,
        tau_pre: float = 20.0,
        tau_post: float = 20.0,
        a_plus: float = 0.01,
        a_minus: float = 0.01,
        eta: float = 1e-3,
        w_bounds: tuple[float | None, float | None] | None = (0.0, 1.0),
    ):
        self.tau_e = float(tau_e)
        self.tau_pre = float(tau_pre)
        self.tau_post = float(tau_post)
        self.a_plus = float(a_plus)
        self.a_minus = float(a_minus)
        self.eta = float(eta)
        self.w_bounds = w_bounds

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._pre_trace = np.zeros(n_pre, dtype=np.float64)
        self._post_trace = np.zeros(n_post, dtype=np.float64)
        self._elig = np.zeros((n_post, n_pre), dtype=np.float64)

    @property
    def eligibility(self) -> np.ndarray:
        return self._elig

    def step(self, ctx: StepContext) -> np.ndarray | None:
        dt = ctx.dt
        pre = ctx.pre_spike.astype(np.float64)
        post = ctx.post_spike.astype(np.float64)

        self._pre_trace *= np.exp(-dt / self.tau_pre)
        self._post_trace *= np.exp(-dt / self.tau_post)
        self._elig *= np.exp(-dt / self.tau_e)

        if post.any():
            self._elig += self.a_plus * np.outer(post, self._pre_trace)
        if pre.any():
            self._elig -= self.a_minus * np.outer(self._post_trace, pre)

        self._pre_trace += pre
        self._post_trace += post

        if ctx.neuromodulator is None:
            return None
        m = np.asarray(ctx.neuromodulator, dtype=np.float64)
        if m.ndim == 0:
            if float(m) == 0.0:
                return None
            return (self.eta * float(m) * dt) * self._elig
        if float(np.max(np.abs(m))) == 0.0:
            return None
        return (self.eta * dt) * m[:, None] * self._elig


# ----------------------------------------------------------------------
# BTSP (Wu & Maass 2025 binary rule; Bittner et al. 2017)
# ----------------------------------------------------------------------
class BTSPRule(PlasticityRule):
    """Behavioral-timescale synaptic plasticity (BTSP), binary rule.

    Implements Eq. (1) of Wu & Maass (2025, Nat Commun 16:342), following
    the landmark BTSP experiments of Bittner et al. (2017, Science):
    a dendritic plateau event opens a ``[-6 s, +4 s]`` window around the
    plateau onset.  Presynaptic activity arriving in the inner window
    ``[-3 s, +2 s]`` causes LTP (low -> high weight); activity in the outer
    window ``[-6, -3) s U (2, 4] s`` causes LTD (high -> low weight).  Each
    active synapse flips with probability ``p_flip`` (0.5 in the paper).

    Both presynaptic spikes before the plateau (retrospective window) and
    after the plateau (prospective window) are handled online: recent
    presynaptic spikes are kept for ``window_ms`` and pending plateaus are
    kept for ``future_window_ms``.  With ``once_per_plateau=True`` a given
    synapse is flipped at most once per plateau event.
    """

    name = "btsp"

    def __init__(
        self,
        w_low: float = 0.0,
        w_high: float = 1.0,
        p_flip: float = 0.5,
        window_ms: float = 6000.0,
        inner_before_ms: float = 3000.0,
        inner_after_ms: float = 2000.0,
        future_window_ms: float = 4000.0,
        once_per_plateau: bool = True,
        seed: int = 0,
    ):
        if w_high <= w_low:
            raise ValueError("w_high must be greater than w_low")
        if not (0.0 < inner_before_ms <= window_ms):
            raise ValueError("inner_before_ms must lie in (0, window_ms]")
        if not (0.0 < inner_after_ms <= future_window_ms):
            raise ValueError("inner_after_ms must lie in (0, future_window_ms]")
        self.w_low = float(w_low)
        self.w_high = float(w_high)
        self.p_flip = float(p_flip)
        self.window_ms = float(window_ms)
        self.inner_before_ms = float(inner_before_ms)
        self.inner_after_ms = float(inner_after_ms)
        self.future_window_ms = float(future_window_ms)
        self.once_per_plateau = bool(once_per_plateau)
        self._rng = np.random.default_rng(seed)

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._recent_pre: deque = deque()  # (time, indices) within window_ms
        self._pending: list[tuple[float, int, int]] = []  # (t_plateau, post, pid)
        self._done: dict[int, set[tuple[int, int]]] = {}
        self._next_pid = 0

    def _try_flip(
        self,
        updates: dict[tuple[int, int], float],
        weights: np.ndarray | None,
        post_i: int,
        pre_j: int,
        sign: int,
        pid: int,
    ) -> None:
        if weights is None:
            return
        if self.once_per_plateau:
            seen = self._done.setdefault(pid, set())
            if (post_i, pre_j) in seen:
                return
        tol = 1e-9 * max(1.0, abs(self.w_high - self.w_low))
        w = float(weights[post_i, pre_j])
        if sign > 0:
            if abs(w - self.w_low) > tol:
                return
            delta = self.w_high - w
        else:
            if abs(w - self.w_high) > tol:
                return
            delta = self.w_low - w
        if self.p_flip < 1.0 and self._rng.random() >= self.p_flip:
            return
        if self.once_per_plateau:
            self._done.setdefault(pid, set()).add((post_i, pre_j))
        updates[(post_i, pre_j)] = updates.get((post_i, pre_j), 0.0) + delta

    def step(self, ctx: StepContext) -> np.ndarray | None:
        t = ctx.t
        weights = ctx.weights
        updates: dict[tuple[int, int], float] = {}

        # 1. current presynaptic spikes vs. pending plateaus (prospective window)
        if ctx.pre_spike.any():
            cols = np.flatnonzero(ctx.pre_spike)
            for t_p, post_i, pid in self._pending:
                age = t - t_p
                if age < 0.0 or age > self.future_window_ms:
                    continue
                if age <= self.inner_after_ms:
                    sign = 1
                else:
                    sign = -1
                for pre_j in cols:
                    self._try_flip(updates, weights, post_i, int(pre_j), sign, pid)

        # 2. new plateau events: schedule and process the retrospective window
        if ctx.plateau is not None and ctx.plateau.any():
            cur_cols = np.flatnonzero(ctx.pre_spike)
            for post_i in np.flatnonzero(ctx.plateau):
                post_i = int(post_i)
                pid = self._next_pid
                self._next_pid += 1
                self._pending.append((t, post_i, pid))
                if self.once_per_plateau:
                    self._done.setdefault(pid, set())
                # same-step presynaptic spikes (Δt = 0) belong to the inner window
                for pre_j in cur_cols:
                    self._try_flip(updates, weights, post_i, int(pre_j), 1, pid)
                # retrospective spikes, most recent first: inner-window spikes
                # are evaluated before outer-window spikes, so a low-weight
                # synapse with inner activity is potentiated rather than left
                # low when both windows contain spikes.
                for t_pre, cols in reversed(self._recent_pre):
                    age = t - t_pre
                    if age > self.window_ms:
                        continue
                    if age <= self.inner_before_ms:
                        sign = 1
                    else:
                        sign = -1
                    for pre_j in cols:
                        self._try_flip(updates, weights, post_i, int(pre_j), sign, pid)

        # 3. remember current presynaptic spikes (only future plateaus see them)
        if ctx.pre_spike.any():
            self._recent_pre.append((t, np.flatnonzero(ctx.pre_spike).copy()))
        while self._recent_pre and t - self._recent_pre[0][0] > self.window_ms:
            self._recent_pre.popleft()

        # 4. expire pending plateaus and their "already processed" sets
        if self._pending:
            keep = []
            for item in self._pending:
                if t - item[0] <= self.future_window_ms:
                    keep.append(item)
                else:
                    self._done.pop(item[2], None)
            self._pending = keep

        if not updates:
            return None
        dW = np.zeros((self.n_post, self.n_pre), dtype=np.float64)
        for (i, j), dv in updates.items():
            dW[i, j] += dv
        return dW


# ----------------------------------------------------------------------
# Burst-dependent plasticity (Payeur et al. 2021)
# ----------------------------------------------------------------------
class BurstDependentPlasticity(PlasticityRule):
    """Burst-dependent synaptic plasticity (Payeur et al. 2021, Nat Neurosci).

    Implements Eq. (20) of the review and the original rule::

        dW_ij/dt = eta M(t) [B_i(t) - P_i(t) E_i(t)] Ẽ_j(t)

    Definitions (Payeur et al. 2021):

    * a postsynaptic spike is part of a *burst* if it follows the previous
      spike of that neuron within ``b_th_ms`` (16 ms in the paper); a burst
      starts at the second spike of a group with ISI < ``b_th_ms``;
      additional spikes within the threshold belong to the same burst;
    * an *event* (``E_i``) occurs at an isolated spike or at the first spike
      of a burst -- always emitted immediately; a *burst* (``B_i``) is
      emitted at the second spike.  Hence every potentiation is preceded by
      a depression, but the burst term is larger, giving net LTP;
    * ``Ẽ_j`` is the presynaptic trace with time constant ``tau_pre``
      (default 50 ms);
    * ``P_i(t)`` is an exponential moving average of the burst frequency
      (ratio ``B̄_i / Ē_i`` with time constant ``tau_avg``, default 15 s,
      clipped to [0, 1]); it sets the relative strength of burst-triggered
      potentiation and event-triggered depression and acts as a
      self-regulating homeostatic gate;
    * ``M(t)`` is the neuromodulatory / teaching signal gating learning
      (``None`` means 0: no learning without a teaching signal).
    """

    name = "burst_dependent"

    def __init__(
        self,
        tau_pre: float = 50.0,
        tau_avg: float = 15000.0,
        b_th_ms: float = 16.0,
        eta: float = 0.1,
        w_bounds: tuple[float | None, float | None] | None = (0.0, 1.0),
    ):
        self.tau_pre = float(tau_pre)
        self.tau_avg = float(tau_avg)
        self.b_th_ms = float(b_th_ms)
        self.eta = float(eta)
        self.w_bounds = w_bounds

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._pre_trace = np.zeros(n_pre, dtype=np.float64)
        self._e_bar = np.zeros(n_post, dtype=np.float64)
        self._b_bar = np.zeros(n_post, dtype=np.float64)
        self._prev_spike = np.full(n_post, -np.inf, dtype=np.float64)
        self._in_burst = np.zeros(n_post, dtype=bool)

    @property
    def burst_probability(self) -> np.ndarray:
        denom = np.maximum(self._e_bar, 1e-12)
        return np.clip(self._b_bar / denom, 0.0, 1.0)

    def step(self, ctx: StepContext) -> np.ndarray | None:
        dt = ctx.dt
        pre = ctx.pre_spike.astype(np.float64)
        post = ctx.post_spike

        # presynaptic eligibility trace and burst statistics always advance
        self._pre_trace = self._pre_trace * np.exp(-dt / self.tau_pre) + pre
        dec_avg = np.exp(-dt / self.tau_avg)
        self._e_bar *= dec_avg
        self._b_bar *= dec_avg

        if not post.any():
            return None

        if ctx.neuromodulator is None:
            mod = np.zeros(self.n_post, dtype=np.float64)
            has_mod = False
        else:
            m = np.asarray(ctx.neuromodulator, dtype=np.float64)
            if m.ndim == 0:
                mod = np.full(self.n_post, float(m), dtype=np.float64)
            else:
                mod = m
            has_mod = bool(np.any(mod != 0.0))

        dW = np.zeros((self.n_post, self.n_pre), dtype=np.float64)
        for i in np.flatnonzero(post):
            i = int(i)
            dt_since = ctx.t - self._prev_spike[i]
            short_isi = dt_since < self.b_th_ms

            if short_isi and not self._in_burst[i]:
                # second spike of a burst -> B_i event (potentiation)
                self._in_burst[i] = True
                self._b_bar[i] += 1.0
                if has_mod and mod[i] != 0.0:
                    dW[i] += self.eta * mod[i] * 1.0 * self._pre_trace
            elif short_isi and self._in_burst[i]:
                # additional spike within the same burst: no new event
                pass
            else:
                # isolated spike or first spike of a burst -> E_i event (depression)
                self._in_burst[i] = False
                self._e_bar[i] += 1.0
                if has_mod and mod[i] != 0.0:
                    p_bar = float(self.burst_probability[i])
                    dW[i] -= self.eta * mod[i] * p_bar * self._pre_trace
            self._prev_spike[i] = ctx.t
        return dW


# ----------------------------------------------------------------------
# Homeostatic rules
# ----------------------------------------------------------------------
class SynapticScaling(PlasticityRule):
    """Multiplicative homeostatic synaptic scaling (Turrigiano 1998).

    Each postsynaptic neuron tracks its firing rate ``r_i`` (Hz) with an
    exponential moving average (``tau_rate``) and scales all its incoming
    weights multiplicatively towards a target rate ``r_target``::

        w_ij <- w_ij * (1 + (dt / tau_scale) (r_target - r_i))

    Because the factor is shared by all inputs of neuron ``i``, relative
    synaptic strengths are preserved while the total drive is regulated.
    """

    name = "synaptic_scaling"

    def __init__(
        self,
        r_target: float | np.ndarray = 5.0,
        tau_scale: float = 120000.0,
        tau_rate: float = 10000.0,
        w_bounds: tuple[float | None, float | None] | None = (0.0, None),
    ):
        self.r_target = r_target
        self.tau_scale = float(tau_scale)
        self.tau_rate = float(tau_rate)
        self.w_bounds = w_bounds

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._rate = np.zeros(n_post, dtype=np.float64)
        target = np.asarray(self.r_target, dtype=np.float64)
        if target.ndim == 0:
            target = np.full(n_post, float(target))
        elif target.shape != (n_post,):
            raise ValueError(
                f"r_target must be a scalar or have shape ({n_post},), got {target.shape}"
            )
        self._target = target.copy()

    @property
    def rate_hz(self) -> np.ndarray:
        return self._rate

    def step(self, ctx: StepContext) -> np.ndarray | None:
        self._rate = self._rate * np.exp(-ctx.dt / self.tau_rate) + (
            1000.0 / self.tau_rate
        ) * ctx.post_spike
        if ctx.weights is None:
            return None
        factor = (self._target - self._rate) * (ctx.dt / self.tau_scale)
        return ctx.weights * factor[:, None]


class SynapticNormalization(PlasticityRule):
    """Per-neuron weight normalisation (INCF course, synaptic normalisation).

    Every ``every_steps`` steps the incoming weight vector of each
    postsynaptic neuron is rescaled so that its L1 or L2 norm equals
    ``target_norm``.  Rows with negligible norm are left untouched.
    """

    name = "synaptic_normalization"

    def __init__(
        self,
        target_norm: float = 1.0,
        norm: str = "l1",
        every_steps: int = 1,
        eps: float = 1e-12,
    ):
        if norm not in ("l1", "l2"):
            raise ValueError("norm must be 'l1' or 'l2'")
        if every_steps < 1:
            raise ValueError("every_steps must be >= 1")
        self.target_norm = float(target_norm)
        self.norm = norm
        self.every_steps = int(every_steps)
        self.eps = float(eps)
        self.w_bounds = None

    def reset(self, n_post: int, n_pre: int) -> None:
        super().reset(n_post, n_pre)
        self._step_count = 0

    def step(self, ctx: StepContext) -> np.ndarray | None:
        self._step_count += 1
        if self._step_count % self.every_steps != 0:
            return None
        if ctx.weights is None:
            return None
        w = ctx.weights
        if self.norm == "l1":
            norms = np.abs(w).sum(axis=1)
        else:
            norms = np.sqrt((w**2).sum(axis=1))
        scale = np.where(norms > self.eps, self.target_norm / np.maximum(norms, self.eps), 1.0)
        return w * (scale - 1.0)[:, None]


class IntrinsicPlasticity:
    """Threshold homeostasis / intrinsic plasticity (Triesch 2005).

    Tracks an exponential moving average of each neuron's firing rate
    ``r_i`` (Hz) and adapts a threshold offset ``theta_i`` (mV)::

        r_i     <- r_i exp(-dt/tau_rate) + (1000/tau_rate) spike_i
        theta_i <- clip(theta_i + eta (r_i - r_target_i) dt, theta_min, theta_max)

    :class:`snn.biophys.BiophysicalSNN` adds ``theta_i`` to the firing
    threshold; ``eta`` has units mV / (Hz ms).
    """

    def __init__(
        self,
        r_target: float | np.ndarray = 5.0,
        eta: float = 2e-4,
        tau_rate: float = 10000.0,
        theta_min: float = -15.0,
        theta_max: float = 40.0,
    ):
        self.r_target = r_target
        self.eta = float(eta)
        self.tau_rate = float(tau_rate)
        self.theta_min = float(theta_min)
        self.theta_max = float(theta_max)
        self.theta: np.ndarray | None = None
        self._rate: np.ndarray | None = None
        self._target: np.ndarray | None = None

    def reset(self, n_post: int) -> None:
        self.theta = np.zeros(n_post, dtype=np.float64)
        self._rate = np.zeros(n_post, dtype=np.float64)
        target = np.asarray(self.r_target, dtype=np.float64)
        if target.ndim == 0:
            target = np.full(n_post, float(target))
        elif target.shape != (n_post,):
            raise ValueError(
                f"r_target must be a scalar or have shape ({n_post},), got {target.shape}"
            )
        self._target = target.copy()

    @property
    def rate_hz(self) -> np.ndarray:
        if self._rate is None:
            raise RuntimeError("call reset(n_post) first")
        return self._rate

    def step(self, post_spike: np.ndarray, dt: float) -> np.ndarray:
        if self.theta is None:
            raise RuntimeError("call reset(n_post) first")
        self._rate = self._rate * np.exp(-dt / self.tau_rate) + (
            1000.0 / self.tau_rate
        ) * post_spike
        self.theta = self.theta + self.eta * (self._rate - self._target) * dt
        np.clip(self.theta, self.theta_min, self.theta_max, out=self.theta)
        return self.theta


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
PLASTICITY_REGISTRY: dict[str, type[PlasticityRule]] = {
    "pairwise_stdp": PairwiseSTDP,
    "triplet_stdp": TripletSTDP,
    "calcium": CalciumPlasticity,
    "three_factor": ThreeFactorRule,
    "btsp": BTSPRule,
    "burst_dependent": BurstDependentPlasticity,
    "synaptic_scaling": SynapticScaling,
    "synaptic_normalization": SynapticNormalization,
}


def make_rule(name: str, **kwargs) -> PlasticityRule:
    """Instantiate a registered plasticity rule by name."""
    try:
        cls = PLASTICITY_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(
            f"unknown plasticity rule {name!r}; available: {sorted(PLASTICITY_REGISTRY)}"
        ) from exc
    return cls(**kwargs)


# ----------------------------------------------------------------------
# Single-synapse protocol driver
# ----------------------------------------------------------------------
def _event_vector(times: Sequence[float] | None, n_steps: int, dt: float) -> np.ndarray | None:
    if times is None:
        return None
    vec = np.zeros(n_steps, dtype=bool)
    if len(times):
        idx = np.rint(np.asarray(times, dtype=np.float64) / dt).astype(int)
        idx = idx[(idx >= 0) & (idx < n_steps)]
        vec[idx] = True
    return vec


def run_protocol(
    rule: PlasticityRule,
    pre_times: Sequence[float],
    post_times: Sequence[float],
    t_max: float,
    dt: float = 1.0,
    w0: float = 0.5,
    plateau_times: Sequence[float] | None = None,
    neuromodulator: float | Sequence[float] | Callable[[float], float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Drive a single synapse (``n_pre = n_post = 1``) under ``rule``.

    Parameters
    ----------
    pre_times, post_times, plateau_times:
        Event times in ms (converted to nearest simulation step).
    t_max:
        Total simulated time in ms.
    dt:
        Simulation step (ms).
    w0:
        Initial weight.
    neuromodulator:
        ``None``, a constant, a ``(n_steps,)`` array or a callable
        ``f(t) -> value``.

    Returns
    -------
    (times, weights):
        ``times`` has length ``n_steps + 1`` (ms) and ``weights`` is the
        weight trajectory of the single synapse (also length ``n_steps + 1``).
    """
    n_steps = int(round(t_max / dt))
    if n_steps <= 0:
        raise ValueError("t_max must cover at least one step")
    pre_vec = _event_vector(pre_times, n_steps, dt)
    post_vec = _event_vector(post_times, n_steps, dt)
    plateau_vec = _event_vector(plateau_times, n_steps, dt)

    if neuromodulator is None:
        mod_mode = "none"
        mod_data = None
    elif callable(neuromodulator):
        mod_mode = "callable"
        mod_data = neuromodulator
    else:
        arr = np.asarray(neuromodulator, dtype=np.float64)
        if arr.ndim == 0:
            mod_mode = "scalar"
            mod_data = float(arr)
        elif arr.ndim == 1 and arr.shape[0] == n_steps:
            mod_mode = "array"
            mod_data = arr
        else:
            raise ValueError(
                f"neuromodulator must be scalar, callable or have length {n_steps}"
            )

    rule.reset(1, 1)
    weights = np.array([[float(w0)]], dtype=np.float64)
    history = np.empty(n_steps + 1, dtype=np.float64)
    history[0] = float(w0)
    for k in range(n_steps):
        t = k * dt
        if mod_mode == "none":
            mod = None
        elif mod_mode == "scalar":
            mod = mod_data
        elif mod_mode == "array":
            mod = float(mod_data[k])
        else:
            mod = float(mod_data(t))  # type: ignore[operator]
        ctx = StepContext(
            t=float(t),
            dt=float(dt),
            pre_spike=pre_vec[k : k + 1],
            post_spike=post_vec[k : k + 1],
            plateau=None if plateau_vec is None else plateau_vec[k : k + 1],
            neuromodulator=mod,
            weights=weights,
        )
        delta = rule.step(ctx)
        rule.apply(weights, delta)
        history[k + 1] = weights[0, 0]

    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    return times, history
