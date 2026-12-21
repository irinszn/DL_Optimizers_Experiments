from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeAlias

import torch
import torch.nn as nn
from torch.optim import Optimizer

OptimizerFactory: TypeAlias = Callable[..., Optimizer]
OptimizerRegistry: TypeAlias = Mapping[str, OptimizerFactory]

ModelFactory: TypeAlias = Callable[..., nn.Module]
ModelRegistry: TypeAlias = Mapping[str, ModelFactory]

NoiseTransform: TypeAlias = Callable[[torch.Tensor], torch.Tensor]
NoiseFactory: TypeAlias = Callable[..., NoiseTransform]
NoiseRegistry: TypeAlias = Mapping[str, NoiseFactory]


@dataclass(frozen=True)
class Triple:
    dataset: str
    model: str
    optimizer: str


@dataclass(frozen=True)
class Candidate:
    triple: Triple
    list_id: str
    draw_index: int
    candidate_id: str
    sampler_seed: int
    fixed_json: str
    sampled_json: str
    params_hash: str
    raw_json: str = "{}"
    implementation: str = ""
    version: str = ""
    groups_json: str = "{}"
    draw_order: tuple[str, ...] = ()
    seed_rule: str = "direct-or-sha256-be32-v1"


@dataclass(frozen=True)
class DataManifest:
    dataset: str
    data_id: str
    split_id: str
    transform_id: str
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    panel_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    scenario_hashes: dict[str, str]
    class_to_idx: dict[str, int]


@dataclass(frozen=True)
class FitSpec:
    fit_id: str
    phase: str
    triple: Triple
    candidate: Candidate
    train_scenario: str
    split_id: str
    train_data_id: str
    seed: int
    epochs: int
    batch_size: int
    recipe: dict[str, Any]
    execution: dict[str, Any]
    diagnostics: dict[str, Any]
    requested_horizons: tuple[int, ...] = ()


@dataclass(frozen=True)
class EpochRow:
    fit_id: str
    attempt_id: str
    epoch: int
    train_n: int
    train_loss: float
    val_n: int
    val_correct: int
    val_loss: float
    val_accuracy_pct: float
    duration_s: float
    status: str
    step: int = 0
    lr_json: str = ""
    train_s: float = 0.0
    val_s: float = 0.0
    train_correct: int | None = None
    train_loss_sum: float | None = None
    val_loss_sum: float | None = None
    train_accuracy_pct: float | None = None
    train_precision_pct: float | None = None
    train_recall_pct: float | None = None
    train_macro_f1_pct: float | None = None
    val_precision_pct: float | None = None
    val_recall_pct: float | None = None
    val_macro_f1_pct: float | None = None
    train_confusion: Sequence[int] | None = None
    val_confusion: Sequence[int] | None = None
    last_batch_size: int | None = None
    cumulative_s: float | None = None
    order_hash: str | None = None
    G: float | None = None
    U: float | None = None
    relative_step: float | None = None


@dataclass(frozen=True)
class FitResult:
    fit_id: str
    attempt_id: str
    status: str
    last_complete_epoch: int
    failed_epoch: int | None
    reason: str | None
    timings: dict[str, Any]
    artifact_refs: dict[str, Any]


@dataclass(frozen=True)
class Selection:
    selection_id: str
    triple: Triple
    source_scenario: str
    horizon: int
    rule: str
    eligible_ids: tuple[str, ...]
    ordered_ids: tuple[str, ...]
    scores_by_seed: dict[str, dict[int, float | None]]
    means: dict[str, float | None]
    winner_id: str | None
    status: str
    reason: str | None = None
    exclusions: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Assignment:
    selection_id: str
    parameter_source: str
    source_scenario: str
    train_scenario: str
    comparison: str
    selection_horizon: int
    shortlist_size: int
    snapshot_horizon: int
    confirm_seed: int
    candidate_id: str
    fit_id: str


@dataclass(frozen=True)
class Snapshot:
    fit_id: str
    requested_horizon: int
    best_epoch: int
    checkpoint_id: str
    path: str
    checksum: str
    best_accuracy: float = 0.0
    dtype: str = "float32"


@dataclass(frozen=True)
class Evaluation:
    evaluation_id: str
    checkpoint_id: str
    test_set_id: str
    test_scenario: str
    correct: int | None
    n: int
    accuracy_pct: float | None
    macro_f1_pct: float | None
    duration_s: float
    status: str
    precision_pct: float | None = None
    recall_pct: float | None = None
    reason: str | None = None
    loss_sum: float | None = None
    confusion: list[int] | None = None
    prediction_hash: str | None = None
    device: str | None = None
    precision: str | None = None
    workers: int | None = None
    pin_memory: bool | None = None


class FitSink(Protocol):
    attempt_id: str

    def write(self, table: str, rows: list[dict[str, Any]]) -> None:
        ...

    def snapshot(self, horizon: int, best_epoch: int, best_accuracy: float, state_dict: dict[str, Any]) -> Snapshot:
        ...


IDs: TypeAlias = tuple[str, ...]
Batch: TypeAlias = tuple[torch.Tensor, torch.Tensor]
Copies: TypeAlias = Iterator[tuple[str, int, torch.Tensor]]
Row: TypeAlias = dict[str, Any]
DiagnosticKey: TypeAlias = tuple[int, str, str, str]
FitFactory: TypeAlias = Callable[[str, Candidate, str, int], FitSpec]
Tables: TypeAlias = dict[str, list[Row]]
Curves: TypeAlias = Mapping[str, Sequence[EpochRow]]
FitIndex: TypeAlias = dict[tuple[Triple, str], dict[tuple[str, int], str]]
Panel: TypeAlias = Callable[
    [], Iterable[tuple[int, torch.Tensor, torch.Tensor, Iterable[tuple[str, int, torch.Tensor]]]]
]
