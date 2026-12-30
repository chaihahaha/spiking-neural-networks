# -*- coding: utf-8 -*-
"""Fashion-MNIST loading as in-memory tensors.

Two views of the inputs are returned:

* ``x01``  -- raw pixel intensities scaled to ``[0, 1]`` (used by the rate-coded
  spiking models, where intensity maps to firing probability);
* ``x_std`` -- train-set standardised version (used by the attention and MLP
  baselines).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torchvision import datasets

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


@dataclass
class FashionMNISTData:
    x_train01: torch.Tensor
    y_train: torch.Tensor
    x_test01: torch.Tensor
    y_test: torch.Tensor
    mean: float
    std: float

    @property
    def x_train_std(self) -> torch.Tensor:
        return (self.x_train01 - self.mean) / self.std

    @property
    def x_test_std(self) -> torch.Tensor:
        return (self.x_test01 - self.mean) / self.std


_CACHE: dict[str, FashionMNISTData] = {}


def load_fashion_mnist(root: str | Path = "data") -> FashionMNISTData:
    key = str(Path(root).resolve())
    if key in _CACHE:
        return _CACHE[key]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    train = datasets.FashionMNIST(root=str(root), train=True, download=True)
    test = datasets.FashionMNIST(root=str(root), train=False, download=True)

    x_train = train.data.float().reshape(-1, 784) / 255.0
    y_train = train.targets.long()
    x_test = test.data.float().reshape(-1, 784) / 255.0
    y_test = test.targets.long()

    data = FashionMNISTData(
        x_train01=x_train,
        y_train=y_train,
        x_test01=x_test,
        y_test=y_test,
        mean=float(x_train.mean().item()),
        std=float(x_train.std().item()),
    )
    _CACHE[key] = data
    return data
