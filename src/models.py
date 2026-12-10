# -*- coding: utf-8 -*-
"""Model zoo for the classifier-uncertainty experiments (contract section 2.1).

Architectures (all trained from scratch on CPU, ``forward`` returns **logits**):

============  =============================  ==========================================
name          FashionMNIST (C=10)            UCI (C=2, binary as 1 logit)
============  =============================  ==========================================
``logreg``    ``Linear(784, 10)``             ``Linear(d, 1)``
``mlp``       ``784 -> 256 -> 10``            ``d -> 64 -> 32 -> 1``
============  =============================  ==========================================

The dataset is identified by ``n_classes``: ``n_classes == 2`` means the binary UCI
task (a single logit, sigmoid applied by the training script); any larger value means
the multi-class FashionMNIST task (softmax applied by the training script).

Public API (contract 2.1)::

    build_model(name, in_dim, n_classes) -> nn.Module
    count_params(model) -> int
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

# Hidden widths fixed by the pre-registered contract (docs/PROJECT_SPEC.md 2.1).
MULTICLASS_HIDDEN: tuple[int, ...] = (256,)
BINARY_HIDDEN: tuple[int, ...] = (64, 32)

MODEL_NAMES: tuple[str, ...] = ("logreg", "mlp")


def hidden_sizes(name: str, n_classes: int) -> tuple[int, ...]:
    """Hidden-layer widths used by ``name`` for a task with ``n_classes`` classes."""
    name = str(name).lower()
    if name == "logreg":
        return ()
    if name == "mlp":
        return MULTICLASS_HIDDEN if int(n_classes) == 10 else BINARY_HIDDEN
    raise ValueError(f"unknown model name {name!r}; expected one of {MODEL_NAMES}")


def _validate(name: str, in_dim: int, n_classes: int) -> None:
    if str(name).lower() not in MODEL_NAMES:
        raise ValueError(f"unknown model name {name!r}; expected one of {MODEL_NAMES}")
    if int(in_dim) <= 0:
        raise ValueError(f"in_dim must be positive, got {in_dim!r}")
    if int(n_classes) < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes!r}")


def build_model(name: str, in_dim: int, n_classes: int) -> nn.Module:
    """Build a model.

    Parameters
    ----------
    name : {"logreg", "mlp"}
    in_dim : int
        Number of input features (784 for FashionMNIST, ``d`` for UCI).
    n_classes : int
        Number of classes.  ``2`` means the binary UCI task: the model then emits a
        single logit and the caller applies ``sigmoid``; otherwise the model emits
        ``n_classes`` logits for ``CrossEntropyLoss``.

    Returns
    -------
    nn.Module
        Module whose ``forward`` returns raw logits of shape ``[N, 1]`` (binary) or
        ``[N, n_classes]`` (multi-class).
    """
    _validate(name, in_dim, n_classes)
    in_dim = int(in_dim)
    n_classes = int(n_classes)
    binary = n_classes == 2
    out_dim = 1 if binary else n_classes
    hidden: Iterable[int] = hidden_sizes(name, n_classes)

    layers: list[nn.Module] = []
    prev = in_dim
    for width in hidden:
        layers.append(nn.Linear(prev, int(width)))
        layers.append(nn.ReLU())
        prev = int(width)
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


def count_params(model: nn.Module) -> int:
    """Total number of scalar parameters (all tensors in ``model.parameters()``)."""
    return int(sum(p.numel() for p in model.parameters()))
