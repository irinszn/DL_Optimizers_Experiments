import hashlib
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any, Protocol, TypeVar

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import SchedulerConfig, TrainingConfig
from src.registry import model_from_recipe
from src.training.diagnostics import Groups, StepObserver, probe_current
from src.training.early_stopping import EarlyStopping
from src.training.evaluate import EvalStats, NonfiniteEvaluation, evaluate_model, loader_ids, validate
from src.training.optimizers import build_optimizer
from src.training.scheduler import build_scheduler
from src.training.train import Divergence, EpochStats, train_epoch, train_one_epoch
from src.types import Candidate, EpochRow, FitResult, FitSink, FitSpec, Panel, Row
from src.utils import canonical, digest, set_random_seed


@dataclass
class SingleRunResult:
    epoch_losses: list[float]
    val_metrics_history: list[dict[str, float]]
    best_val_metrics: dict[str, float]
    best_model_state: dict | None
    best_val_accuracy: float
    best_epoch: int
    convergence_time: float | None
    stopped_epoch: int


_Training = TypeVar("_Training")
_Validation = TypeVar("_Validation", EvalStats, dict[str, float])


def run_epochs(
    model: nn.Module,
    optimizer: Any,
    epochs: int,
    schedule: SchedulerConfig,
    tracker: EarlyStopping,
    train: Callable[[int], _Training],
    evaluate: Callable[[], _Validation],
) -> Iterator[tuple[int, _Training, _Validation]]:
    """Trains and validates before advancing the scheduler and tracking the first maximum."""
    scheduler = build_scheduler(
        optimizer=optimizer, scheduler_config=schedule, total_epochs=epochs, base_lr=optimizer.param_groups[0]["lr"]
    )
    for epoch in range(1, epochs + 1):
        training = train(epoch)
        validation = evaluate()
        metrics = {"accuracy": validation.accuracy_pct} if isinstance(validation, EvalStats) else validation
        if scheduler is not None:
            scheduler.step()
        stop = tracker.step(metrics, model, epoch - 1)
        yield epoch, training, validation
        if stop:
            break


def train_single_run(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    training_config: TrainingConfig,
    device: torch.device,
) -> SingleRunResult:
    """Runs the full training loop with early stopping and best-model tracking."""
    early_stopping = EarlyStopping(
        patience=training_config.early_stopping_patience,
        metric=training_config.early_stopping_metric,
    )
    epoch_losses: list[float] = []
    val_metrics_history: list[dict[str, float]] = []
    convergence_time = -1.0
    start_time = time.time()

    for _, epoch_loss, val_metrics in run_epochs(
        model,
        optimizer,
        training_config.epochs,
        training_config.scheduler,
        early_stopping,
        lambda _: train_one_epoch(model, optimizer, criterion, train_loader, device),
        lambda: evaluate_model(model, val_loader, device),
    ):
        epoch_losses.append(epoch_loss)
        val_metrics_history.append(val_metrics)

        if epoch_loss <= training_config.target_loss and convergence_time < 0:
            convergence_time = time.time() - start_time

    return SingleRunResult(
        epoch_losses=epoch_losses,
        val_metrics_history=val_metrics_history,
        best_val_metrics=early_stopping.best_val_metrics,
        best_model_state=early_stopping.best_model_state,
        best_val_accuracy=early_stopping.best_val_accuracy,
        best_epoch=early_stopping.best_epoch,
        convergence_time=convergence_time if convergence_time >= 0 else None,
        stopped_epoch=early_stopping.stopped_epoch,
    )


class Loaders(Protocol):
    """Exposes only the training and validation partitions of a scenario."""

    def train(self, scenario: str, seed: int, epoch: int, /) -> DataLoader:
        ...

    def validation(self, scenario: str, /) -> DataLoader:
        ...

    def first_batches(self, scenario: str, seed: int, epoch: int, /) -> tuple[tuple[str, ...], ...]:
        ...


def clock(device: torch.device) -> float:
    """Reads the monotonic timer after pending device work completes."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def fit_trajectory(
    spec: FitSpec,
    loaders: Loaders,
    sink: FitSink,
    *,
    panel: Panel | None = None,
    model_factory: Callable[[int], nn.Module] | None = None,
    optimizer_factory: Callable[[nn.Module, Candidate], Any] = build_optimizer,
) -> FitResult:
    """Records one trajectory without opening tests or restoring intermediate snapshots."""
    if spec.phase in ("screen", "recheck") and spec.requested_horizons:
        raise ValueError("search fits must not request snapshots")
    detailed = spec.execution.get("measurement_schema", 1) >= 3
    timing = spec.phase == "timing_only"
    capture_steps = detailed and (not timing or spec.execution.get("capture_steps", True))
    capture_predictions = detailed and (not timing or spec.execution.get("capture_predictions", True))
    device = torch.device(spec.execution["device"])
    cuda = device.type == "cuda"
    start = clock(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    initial_bytes = torch.cuda.memory_allocated(device) if cuda else 0
    set_random_seed(spec.seed)
    classes = spec.recipe["num_classes"]
    model = model_factory(classes) if model_factory else model_from_recipe(spec.recipe)
    hasher = hashlib.sha256()
    for value in model.state_dict().values():
        hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    scenario = spec.train_scenario
    first = loaders.first_batches(scenario, spec.seed, 1)
    model.to(device)
    optimizer = optimizer_factory(model, spec.candidate)
    lr = canonical({g.get("name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)})
    criterion = nn.CrossEntropyLoss()
    diag = spec.diagnostics
    panel_id = diag.get("panel_id") or digest([spec.split_id, diag])
    observer = (
        StepObserver(
            Groups(model, optimizer),
            diag.get("raw_steps", []),
            capture_steps=capture_steps,
            monitor_only=spec.execution.get("measurement_schema", 1) >= 4,
        )
        if diag or capture_steps
        else None
    )
    ids = dict(fit_id=spec.fit_id, attempt_id=sink.attempt_id)
    manifest = getattr(loaders, "manifest", None)
    panel_ids = getattr(manifest, "panel_ids", ())
    class_order = getattr(manifest, "class_to_idx", list(range(classes)))
    class_hash = digest(class_order)
    validation_ids = getattr(manifest, "val_ids", ())
    if capture_steps and observer:
        sink.write("tensors", [ids | row for row in observer.groups.tensors])
    snapshots = []
    tracker = EarlyStopping(patience=0, snapshot="cpu" if spec.requested_horizons else "none")
    schedule = SchedulerConfig(name=spec.recipe.get("scheduler", "constant"))
    train_s = val_s = probe_s = write_s = 0.0
    step = train_n = last = probes = epoch = 0
    reason = None
    operation = "train"
    predictions: list[Row] = []
    order_hash: str | None = None
    prepared = clock(device)

    def probe() -> None:
        nonlocal probe_s, probes
        if observer is None or epoch not in diag.get("probe_epochs", []):
            return
        if panel is None:
            raise ValueError("requested probe without panel")
        begin = clock(device)
        panel_predictions: list[Row] = []
        grams: list[Row] = []
        pairs, quality = probe_current(
            model,
            panel,
            observer.groups,
            predictions=panel_predictions if capture_predictions else None,
            grams=grams if capture_steps else None,
            panel_ids=panel_ids,
            class_order_hash=class_hash,
        )
        for table, rows in (
            ("probes", pairs),
            ("paired_validation", quality),
            ("panel_predictions", panel_predictions),
            ("panel_grams", grams),
        ):
            if rows:
                sink.write(table, [dict(**ids, epoch=epoch, step=step, panel_id=panel_id, **row) for row in rows])
        probes += 1
        probe_s += clock(device) - begin

    begin = trained = validated = 0.0
    details_written = 0

    def write_details(epoch_index: int, failure: Divergence | None = None) -> None:
        nonlocal details_written
        if not capture_steps or observer is None or epoch_index <= details_written:
            return
        details_written = epoch_index
        batches, products = observer.details()
        if failure is not None and operation == "train":
            batches.append(
                dict(
                    step=step + 1,
                    batch=failure.steps + 1,
                    batch_size=failure.batch_size,
                    lr_json=observer.rates[-1]
                    if len(observer.rates) > len(batches)
                    else canonical({g.get("name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)}),
                    correct=None,
                    loss_sum=None,
                    status="diverged",
                    reason=str(failure),
                )
            )
        for table, rows in (("batches", batches), ("tensor_steps", products)):
            if rows:
                sink.write(table, [dict(**ids, epoch=epoch_index, **r) for r in rows])

    def train(epoch_index: int) -> EpochStats:
        nonlocal begin, trained, step, train_n, train_s, order_hash, operation, lr
        lr = canonical({g.get("name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)})
        begin = clock(device)
        operation = "train"
        if observer:
            observer.reset()
        loader = loaders.train(scenario, spec.seed, epoch_index)
        if detailed and hasattr(loader.dataset, "ids"):
            order_hash = digest(loader_ids(loader))
        try:
            stats = train_epoch(model, optimizer, criterion, loader, device, step, observer)
        except Divergence as error:
            step += error.steps
            train_n += error.n
            train_s += clock(device) - begin
            raise
        step += stats.steps
        train_n += stats.n
        trained = clock(device)
        train_s += trained - begin
        return stats

    def evaluate() -> EvalStats:
        nonlocal val_s, validated, operation, validation_ids
        operation = "validation"
        loader = loaders.validation(scenario)
        predictions.clear()
        try:
            if capture_predictions:
                val = validate(model, loader, device, classes, records=predictions)
                ordered = tuple(r["object_id"] for r in predictions)
                if validation_ids and ordered != validation_ids:
                    raise ValueError("inconsistent validation IDs")
                validation_ids = ordered
            else:
                val = validate(model, loader, device, classes)
        except NonfiniteEvaluation as error:
            val_s += clock(device) - trained
            raise Divergence(str(error), 0, 0) from error
        validated = clock(device)
        val_s += validated - trained
        return val

    probe()
    try:
        for epoch, stats, val in run_epochs(model, optimizer, spec.epochs, schedule, tracker, train, evaluate):
            write_details(epoch)
            if predictions:
                sink.write("validation_predictions", [dict(**ids, epoch=epoch, **row) for row in predictions])
            summary: Row = {}
            if observer and observer.monitor_only:
                summary = observer.monitoring()
            elif observer:
                steps, moments = observer.rows()
                summary = {r["metric"]: r["mean"] for r in moments if r["scope"] == "global"}
                if diag:
                    sink.write("training_steps", [dict(**ids, epoch=epoch, lr_json=lr, **r) for r in steps])
                    sink.write("norm_moments", [dict(**ids, epoch=epoch, **r) for r in moments])
            if epoch in spec.requested_horizons:
                if tracker.best_model_state is None:
                    raise RuntimeError("Missing state for requested checkpoint")
                snapshots.append(
                    sink.snapshot(
                        epoch, tracker.best_epoch, tracker.best_val_accuracy, tracker.best_model_state
                    ).checkpoint_id
                )
            write_s += clock(device) - validated
            probe()
            before_row = clock(device)
            metrics = stats.metrics
            if metrics is None:
                raise RuntimeError("Missing training metrics")
            row = EpochRow(
                spec.fit_id,
                sink.attempt_id,
                epoch,
                stats.n,
                stats.loss,
                val.n,
                val.correct,
                val.loss,
                val.accuracy_pct,
                validated - begin,
                "completed",
                step,
                lr,
                trained - begin,
                validated - trained,
                train_correct=metrics.correct,
                train_loss_sum=metrics.loss_sum,
                val_loss_sum=val.loss_sum,
                train_accuracy_pct=metrics.accuracy_pct,
                train_precision_pct=metrics.precision_pct,
                train_recall_pct=metrics.recall_pct,
                train_macro_f1_pct=metrics.macro_f1_pct,
                val_precision_pct=val.precision_pct,
                val_recall_pct=val.recall_pct,
                val_macro_f1_pct=val.macro_f1_pct,
                train_confusion=metrics.confusion,
                val_confusion=val.confusion,
                last_batch_size=stats.last_batch_size,
                cumulative_s=before_row - start,
                order_hash=order_hash,
                **summary,
            )
            sink.write("epochs", [asdict(row)])
            write_s += clock(device) - before_row
            last = epoch
    except Divergence as error:
        reason = str(error)
        write_start = clock(device)
        write_details(last + 1, error)
        write_s += clock(device) - write_start
    except (Exception, KeyboardInterrupt):
        # Keep successful updates even if validation or the next batch failed.
        if observer and observer.products:
            write_details(last + 1)
        raise
    timings = dict(
        duration_s=clock(device) - start,
        prepare_s=prepared - start,
        train_s=train_s,
        val_s=val_s,
        probe_s=probe_s,
        write_s=write_s,
        steps=step,
        train_n=train_n,
        probes=probes,
        initial_allocated_bytes=initial_bytes,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else 0,
    )
    sink.write("timings", [{**ids, **timings}])
    return FitResult(
        spec.fit_id,
        sink.attempt_id,
        "diverged" if reason else "completed",
        last,
        last + 1 if reason else None,
        reason,
        timings,
        dict(
            initial_hash=hasher.hexdigest(),
            first_batches=first,
            checkpoint_ids=snapshots,
            measurement_scopes={s["scope"]: s["parameter_count"] for s in observer.groups.scopes} if observer else {},
            tensor_count=len(observer.groups.params) if observer else 0,
            class_order_hash=class_hash,
            class_order=class_order,
            validation_ids_hash=digest(sorted(validation_ids)),
            panel_ids_hash=digest(sorted(panel_ids)),
            failed_operation=operation if reason else None,
        ),
    )
