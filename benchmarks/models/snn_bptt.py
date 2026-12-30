# -*- coding: utf-8 -*-
"""Surrogate-gradient spiking neural network (LIF + BPTT) for Fashion-MNIST.

Architecture: 784 -> 448 LIF -> 448 LIF -> 10 linear read-out (membrane
accumulator).  Inputs are rate coded with Bernoulli spikes over ``T`` steps.
The spike non-linearity uses the arctan surrogate gradient (Fang et al. 2021)
so gradients can flow through the discrete spike events during BPTT.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v_rel: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.save_for_backward(v_rel)
        ctx.alpha = alpha
        return (v_rel >= 0).to(v_rel.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (v_rel,) = ctx.saved_tensors
        alpha = ctx.alpha
        # derivative of (1/pi) * atan(pi/2 * alpha * x)
        grad = (alpha / 2.0) / (1.0 + (torch.pi / 2.0 * alpha * v_rel) ** 2)
        return grad_output * grad, None


def surrogate_spike(v_rel: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    return _SurrogateSpike.apply(v_rel, alpha)


class SNNBPTT(nn.Module):
    def __init__(
        self,
        hidden1: int = 448,
        hidden2: int = 448,
        num_classes: int = 10,
        beta: float = 0.9,
        threshold: float = 1.0,
        alpha: float = 2.0,
        input_dim: int = 784,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1, bias=False)
        self.fc2 = nn.Linear(hidden1, hidden2, bias=False)
        self.fc3 = nn.Linear(hidden2, num_classes, bias=False)
        self.beta = beta
        self.threshold = threshold
        self.alpha = alpha
        self.hidden1 = hidden1
        self.hidden2 = hidden2

    def init_weights_snn(self) -> None:
        # smaller fan-in scaled init keeps firing rates moderate at t=0
        for fc in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_uniform_(fc.weight, a=5 ** 0.5)

    def forward(self, input_spikes: torch.Tensor) -> torch.Tensor:
        """Run over a spike tensor of shape (B, T, 784).

        Returns logits (B, num_classes) = integrated read-out membrane.
        """
        B, T, _ = input_spikes.shape
        device = input_spikes.device
        dtype = self.fc1.weight.dtype

        mem1 = torch.zeros(B, self.hidden1, device=device, dtype=dtype)
        mem2 = torch.zeros(B, self.hidden2, device=device, dtype=dtype)
        out_acc = torch.zeros(B, self.fc3.out_features, device=device, dtype=dtype)

        for t in range(T):
            x = input_spikes[:, t]
            mem1 = self.beta * mem1 + self.fc1(x)
            s1 = surrogate_spike(mem1 - self.threshold, self.alpha)
            mem1 = mem1 - s1 * self.threshold

            mem2 = self.beta * mem2 + self.fc2(s1)
            s2 = surrogate_spike(mem2 - self.threshold, self.alpha)
            mem2 = mem2 - s2 * self.threshold

            out_acc = out_acc + self.fc3(s2)

        return out_acc / T
