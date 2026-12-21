import math
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.evaluate import EvalStats, classification_stats


class Observer(Protocol):
    def before_step(self) -> None:
        ...

    def after_step(self, step: int, batch: int, size: int) -> None:
        ...

    def record_batch(self, correct: torch.Tensor, loss_sum: float) -> None:
        ...


@dataclass(frozen=True)
class EpochStats:
    n: int
    steps: int
    loss: float
    batch_loss: float
    metrics: EvalStats | None = None
    last_batch_size: int = 0


class Divergence(FloatingPointError):
    """Reports successful updates and examples before a numerical failure."""

    def __init__(self, reason: str, steps: int, n: int, batch_size: int = 0):
        super().__init__(reason)
        self.steps = steps
        self.n = n
        self.batch_size = batch_size


def train_epoch(
    model: nn.Module,
    optimizer: Any,
    criterion: nn.Module,
    loader: DataLoader,
    device: torch.device,
    step_offset: int = 0,
    observer: Observer | None = None,
    *,
    check: bool = True,
) -> EpochStats:
    """Runs one optimization pass and computes both sample and batch averages."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n = steps = 0
    total = weighted = 0.0
    matrix = None
    for inputs, labels in loader:
        if check and not torch.isfinite(inputs).all():
            raise Divergence("nonfinite train input", steps, n, len(labels))
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(inputs)
        if check:
            if logits.ndim != 2 or labels.shape != (len(logits),) or labels.dtype != torch.long:
                raise ValueError("invalid training logits or labels")
            if not torch.isfinite(logits).all():
                raise Divergence("nonfinite train logits", steps, n, len(labels))
        loss = criterion(logits, labels)
        value = loss.item()
        if check and not math.isfinite(value):
            raise Divergence("nonfinite train loss", steps, n, len(labels))
        loss.backward()
        if check:
            grads = [p.grad for p in params if p.grad is not None]
            if len(grads) != len(params):
                raise RuntimeError("missing gradient on active parameter")
            if not torch.stack([torch.isfinite(g).all() for g in grads]).all():
                raise Divergence("nonfinite gradient", steps, n, len(labels))
        if observer is not None:
            observer.before_step()
        optimizer.step()
        if check and not torch.stack([torch.isfinite(p).all() for p in params]).all():
            raise Divergence("nonfinite parameter", steps, n, len(labels))
        steps += 1
        if check or observer is not None:
            classes = logits.shape[1]
            if matrix is None:
                matrix = labels.new_zeros(classes * classes)
            predictions = logits.detach().argmax(1)
            matrix.scatter_add_(0, labels * classes + predictions, torch.ones_like(labels))
            if observer is not None:
                observer.after_step(step_offset + steps, steps, len(labels))
                observer.record_batch((predictions == labels).sum(), value * len(labels))
        n += len(labels)
        total += value
        weighted += value * len(labels)
    if not n:
        raise ValueError("empty train loader")
    stats = classification_stats(matrix.cpu().reshape(classes, classes), weighted) if matrix is not None else None
    return EpochStats(n, steps, weighted / n, total / steps, stats, len(labels))


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
) -> float:
    """Returns the original coursework loss with equal weight for each batch."""
    return train_epoch(model, optimizer, criterion, train_loader, device, check=False).batch_loss
