import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler, default_collate

from src.types import IDs, Row
from src.utils import digest


class NonfiniteEvaluation(FloatingPointError):
    """Numerical failure on valid inputs, counting examples through the failing batch."""

    def __init__(self, reason: str, n: int):
        super().__init__(reason)
        self.n = n


def _predictions(
    model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int | None = None
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    model.eval()
    seen = 0
    for inputs, labels in loader:
        if not torch.isfinite(inputs).all():
            raise ValueError("nonfinite evaluation input")
        if labels.shape != (len(inputs),) or labels.dtype != torch.long:
            raise ValueError("invalid evaluation labels")
        with torch.no_grad():
            logits = model(inputs.to(device))
            if (
                logits.ndim != 2
                or logits.shape[0] != len(labels)
                or (num_classes is not None and logits.shape[1] != num_classes)
            ):
                raise ValueError("unexpected logits shape")
            if ((labels < 0) | (labels >= logits.shape[1])).any():
                raise ValueError("evaluation labels outside class range")
            seen += len(labels)
            if not torch.isfinite(logits).all():
                raise NonfiniteEvaluation("nonfinite_logits", seen)
            predictions = logits.argmax(dim=1)
        yield labels, predictions, logits


@dataclass(frozen=True)
class EvalStats:
    n: int
    correct: int
    loss: float
    accuracy_pct: float
    macro_f1_pct: float
    precision_pct: float
    recall_pct: float
    loss_sum: float = 0.0
    confusion: list[int] | None = None


def loader_ids(loader: DataLoader) -> IDs:
    """Bind rows to dataset IDs only for a verified sequential pass."""
    if (
        type(loader.sampler) is not SequentialSampler
        or type(loader.batch_sampler) is not BatchSampler
        or loader.batch_sampler.sampler is not loader.sampler
        or loader.drop_last
        or loader.collate_fn is not default_collate
        or not getattr(loader, "in_order", True)
    ):
        raise ValueError("recording predictions requires a sequential, complete loader")
    size = len(loader.dataset)  # type: ignore[arg-type]
    ids = getattr(loader.dataset, "ids", None)
    if ids is None:
        # A plain TensorDataset, e.g. a synthetic fixture, is indexed by row.
        return tuple(map(str, range(size)))
    if len(ids) != size or len(set(ids)) != size:
        raise ValueError("duplicate or missing object IDs")
    return tuple(ids)


def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    *,
    records: list[Row] | None = None,
    split: str = "validation",
) -> EvalStats:
    """Computes sample-weighted loss and macro metrics over all configured classes."""
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
    total = 0.0
    ids = loader_ids(loader) if records is not None else ()
    class_map = getattr(loader.dataset, "labels", None)
    class_hash = digest(class_map if isinstance(class_map, dict) else list(range(num_classes)))
    offset = 0
    for labels, predictions, logits in _predictions(model, loader, device, num_classes):
        total += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
        if not math.isfinite(total):
            raise NonfiniteEvaluation("nonfinite_loss", int(matrix.sum()) + len(labels))
        pairs = labels.cpu() * num_classes + predictions.cpu()
        matrix += torch.bincount(pairs, minlength=num_classes**2).reshape_as(matrix)
        if records is not None:
            batch_ids = ids[offset : offset + len(labels)]
            for name, label, vector in zip(batch_ids, labels.tolist(), logits.float().tolist(), strict=True):
                if isinstance(class_map, dict) and class_map[name.split("/")[1]] != label:
                    raise ValueError("prediction label disagrees with object ID")
                records.append(
                    dict(
                        object_id=name,
                        label=label,
                        logits=vector,
                        split=split,
                        group_id=None,
                        class_order_hash=class_hash,
                    )
                )
            offset += len(labels)
    if records is not None and offset != len(ids):
        raise ValueError("incomplete prediction loader")
    return classification_stats(matrix, total)


def classification_stats(matrix: torch.Tensor, total: float) -> EvalStats:
    """Compute train and evaluation percentages using a common class set."""
    n = int(matrix.sum())
    if not n:
        raise ValueError("empty evaluation loader")
    tp = matrix.diag().double()
    correct = int(tp.sum())
    actual, predicted = matrix.sum(1), matrix.sum(0)

    def macro(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
        return float((numerator / denominator.clamp_min(1)).mean()) * 100

    return EvalStats(
        n,
        correct,
        total / n,
        100 * correct / n,
        macro(2 * tp, actual + predicted),
        macro(tp, predicted),
        macro(tp, actual),
        total,
        matrix.flatten().tolist(),
    )


def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Computes coursework metrics on the classes seen in labels or predictions."""
    all_labels: list[int] = []
    all_predictions: list[int] = []
    for labels, predicted, _ in _predictions(model, test_loader, device):
        all_labels.extend(labels.numpy())
        all_predictions.extend(predicted.cpu().numpy())

    return {
        "accuracy": accuracy_score(all_labels, all_predictions) * 100,
        "precision": precision_score(all_labels, all_predictions, average="macro", zero_division=0) * 100,
        "recall": recall_score(all_labels, all_predictions, average="macro", zero_division=0) * 100,
        "f1_score": f1_score(all_labels, all_predictions, average="macro", zero_division=0) * 100,
    }
