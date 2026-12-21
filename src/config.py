from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import torch
import yaml
from pydantic import BaseModel, Field, PositiveInt, ValidationError, model_validator

from src.components import Components, Name, Schema, Seed
from src.utils import SPLIT_RANDOM_STATE


class MLflowConfig(BaseModel):
    experiment_name: str


class DataConfig(BaseModel):
    dataset_name: str
    clean_data_path: str
    preprocessed_root_path: str
    scenario_folder_template: str
    num_classes: int
    image_size: int = 128
    num_workers: int = 2
    pin_memory: bool = False
    debug_subset_size: int | None = None


class ModelConfig(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class SchedulerConfig(BaseModel):
    name: str = "constant"  # constant | cosine | linear
    warmup_ratio: float = 0.0
    min_lr_ratio: float = 0.1


class TunerConfig(BaseModel):
    n_trials: int = 50
    timeout: int | None = None
    tune_scenarios: list[str] = Field(default_factory=list)


class TrainingConfig(BaseModel):
    epochs: int
    batch_size: int
    target_loss: float
    criterion: str
    num_runs: int = 1
    save_model_mode: str = "best"
    early_stopping_patience: int = 0
    early_stopping_metric: str = "accuracy"
    scheduler: SchedulerConfig = SchedulerConfig()
    use_tuner: bool = False
    tuner: TunerConfig = TunerConfig()


class RobustnessConfig(BaseModel):
    trained_on_scenario: str


class NoiseTransformConfig(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class OptimizerConfig(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, list[float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_lr_in_params(self) -> "OptimizerConfig":
        if "lr" not in self.params:
            raise ValueError(f"Optimizer '{self.name}' must have 'lr' in params.")
        return self


class GridSearchConfig(BaseModel):
    optimizers: list[OptimizerConfig]
    noise_scenarios: dict[str, list[NoiseTransformConfig]]


class ExperimentConfig(BaseModel):
    mlflow: MLflowConfig
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    robustness: RobustnessConfig
    grid_search: GridSearchConfig


def load_config(config_path: str | Path) -> ExperimentConfig:
    """Loads and validates a YAML config file, returning a typed ExperimentConfig."""
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig(**raw)


def uses_stages(config_path: Path) -> bool:
    """Identifies an early selection experiment before selecting the appropriate YAML schema."""
    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    return isinstance(raw, dict) and ("experiment_name" in raw or "schema_version" in raw)


STAGES = ("screen", "recheck", "confirm", "evaluate", "analysis")
Source = Literal["clean", "per_scenario"]
Comparison = Literal["early_early", "early_full", "full_full"]
NonNegative = Annotated[int, Field(ge=0)]
FileName = Annotated[str, Field(min_length=1)]


def _unique(values: list[Any], field: str) -> None:
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{field} must be nonempty and contain no duplicates")


class Matrix(Schema):
    datasets: list[Name]
    models: list[Name]
    optimizers: list[Name]

    @model_validator(mode="after")
    def check_axes(self) -> "Matrix":
        for key, values in self.model_dump().items():
            _unique(values, key)
        return self


class Clean(Schema):
    kind: Literal["clean"]


class Gaussian(Schema):
    kind: Literal["gaussian"]
    std: Annotated[float, Field(gt=0)]


class SaltPepper(Schema):
    kind: Literal["salt_pepper"]
    amount: Annotated[float, Field(gt=0, le=1)]


def generate_run_seeds(num_runs: int, stream: int = 0) -> list[int]:
    """Stream zero reproduces ExperimentRunner. Other phases have independent stable prefixes."""
    rng = np.random.default_rng([SPLIT_RANDOM_STATE, stream] if stream else SPLIT_RANDOM_STATE)
    return rng.integers(0, 2**32 - 1, size=num_runs).tolist()


class Seeds(Schema):
    split: Seed = SPLIT_RANDOM_STATE
    corruption_if_generated: Seed = 811
    panel: Seed = 1711
    screen: list[Seed] = Field(min_length=1, max_length=1)
    recheck: list[Seed] = Field(min_length=1)
    timing_only: list[Seed] = Field(min_length=1)
    confirm: list[Seed] = Field(min_length=1)

    @model_validator(mode="after")
    def disjoint(self) -> "Seeds":
        _unique(self.screen + self.recheck + self.confirm + self.timing_only, "training seeds")
        return self


class Training(Schema):
    batch_size: PositiveInt
    criterion: Literal["cross_entropy"] = "cross_entropy"
    scheduler: Literal["constant"]
    early_stopping: Literal[False] = False
    drop_last: Literal[False] = False


class Search(Schema):
    sampler: Literal["optuna_random"] = "optuna_random"
    sampler_version: str = Field(default_factory=lambda: version("optuna"))
    candidates_per_triple: PositiveInt  # Archived field name. Each triple uses the entire optimizer grid.
    shared_across_noise: Literal[True] = True
    weight_decay_scope: Literal["all_trainable"] = "all_trainable"


class Correlation(Schema):
    method: Literal["spearman"] = "spearman"
    phase: Literal["screen"] = "screen"
    reference: Literal["full"] = "full"
    every_epoch: Literal[True] = True


class SelectionOptions(Schema):
    early_percent: list[Annotated[int, Field(gt=0, lt=100)]]
    parameter_source: list[Source]

    def horizons(self, epochs: int) -> list[int]:
        return [(p * epochs + 99) // 100 for p in self.early_percent]


class Selection(SelectionOptions):
    rounding: Literal["ceil"] = "ceil"
    metric: Literal["val_accuracy_pct"] = "val_accuracy_pct"
    epoch_rule: Literal["best_so_far"] = "best_so_far"
    recheck_top: PositiveInt
    recheck_aggregation: Literal["mean_new_seeds_only"] = "mean_new_seeds_only"
    early_shortlist_sizes: list[PositiveInt] = [1, 3]
    rank_correlation: Correlation = Field(default_factory=Correlation)


class Evaluation(Schema):
    validation_scenario: Literal["match_train"] = "match_train"
    policy: Literal["full_matrix"] = "full_matrix"
    comparisons: list[Comparison] = ["early_early", "full_full", "early_full"]
    timing_only_draw_index: NonNegative = 0


class Panel(Schema):
    batches: PositiveInt
    batch_size: PositiveInt
    noise_replicas: PositiveInt = 2
    exclude_from_selection: Literal[True] = True


class Probes(Schema):
    mode: Literal["eval"] = "eval"
    autograd: Literal[True] = True
    update_weights: Literal[False] = False


class Diagnostics(Schema):
    phases: list[Literal["screen", "recheck", "confirm"]] = ["screen", "recheck", "confirm"]
    norm_moments: Literal["every_step"] = "every_step"
    raw_steps: list[PositiveInt]
    probe_epochs: list[NonNegative]
    panel: Panel
    probes: Probes = Field(default_factory=Probes)

    @classmethod
    def for_training(cls, batches: int, epochs: int, horizons: list[int], panel_size: int) -> "Diagnostics":
        # Four equally spaced batch indices including both ends, even for a short last batch.
        steps = sorted({1 + (i * (batches - 1) + 1) // 3 for i in range(4)})
        panel_batch = next(n for n in range(min(64, panel_size), 0, -1) if panel_size % n == 0)
        return cls(
            raw_steps=steps,
            probe_epochs=sorted({0, 1, *horizons, epochs}),
            panel=Panel(batches=panel_size // panel_batch, batch_size=panel_batch),
        )


class RunSettings(Schema):
    precision: Literal["fp32"] = "fp32"
    source_root: FileName
    raw_root: FileName
    results_root: FileName = "results"
    trusted_manifest: FileName | None = None
    tracking: Literal["disabled", "mlflow_summary", "mlflow"] = "mlflow"
    resume: Literal["completed_fits"] = "completed_fits"
    tables: Literal["parquet"] = "parquet"
    keep_weights: Literal["selected_confirm"] = "selected_confirm"


class LoaderSettings(Schema):
    num_workers: NonNegative | None = None
    pin_memory: bool | None = None


class Experiment(RunSettings):
    schema_version: Literal[2, 3] = 3
    series: Name
    components: FileName = "components.yaml"
    data: LoaderSettings = Field(default_factory=LoaderSettings)
    stages: list[str] = Field(default_factory=lambda: list(STAGES))
    matrix: Matrix
    scenarios: dict[Name, Annotated[Clean | Gaussian | SaltPepper, Field(discriminator="kind")]]
    seeds: Seeds
    training: Training
    search: Search
    selection: Selection
    evaluation: Evaluation = Field(default_factory=Evaluation)
    diagnostics: Diagnostics

    def input_files(self, source: Path) -> dict[str, Path]:
        """Snapshot each source once, even when the catalog is in the experiment YAML."""
        files = {"experiment": source}
        if self.components != source.name:
            files["components"] = source.parent / self.components
        return files

    @model_validator(mode="after")
    def check_protocol(self) -> "Experiment":
        _unique(self.stages, "stages")
        phases = self.stages[:-1] if self.stages[-1] == "analysis" else self.stages
        if tuple(phases) != STAGES[:-1][: len(phases)]:
            raise ValueError("stages must follow screen → recheck → confirm → evaluate, with optional analysis last")
        if not isinstance(self.scenarios.get("no_noise"), Clean):
            raise ValueError("scenarios.no_noise must be clean")
        _unique([s.model_dump_json() for s in self.scenarios.values()], "scenarios")
        for key, scenario in self.scenarios.items():
            if isinstance(scenario, Clean):
                continue
            value = scenario.std if isinstance(scenario, Gaussian) else scenario.amount
            prefix, _, suffix = key.rpartition("_")
            if prefix != scenario.kind or not _matches(suffix, value):
                raise ValueError(f"scenarios.{key} does not match {scenario.kind} {value}")
        sel, ev = self.selection, self.evaluation
        _unique(sel.early_percent, "selection.early_percent")
        _unique(sel.early_shortlist_sizes, "selection.early_shortlist_sizes")
        _unique(sel.parameter_source, "selection.parameter_source")
        _unique(ev.comparisons, "evaluation.comparisons")
        _unique(self.diagnostics.raw_steps, "diagnostics.raw_steps")
        _unique(self.diagnostics.probe_epochs, "diagnostics.probe_epochs")
        if sel.early_percent != sorted(sel.early_percent):
            raise ValueError("selection.early_percent must increase")
        count = self.search.candidates_per_triple
        if not max(sel.early_shortlist_sizes) <= sel.recheck_top <= count:
            raise ValueError("selection requires shortlist sizes <= recheck_top <= candidates_per_triple")
        if ev.timing_only_draw_index >= count:
            raise ValueError("evaluation.timing_only_draw_index exceeds the candidate list")
        return self


def _matches(suffix: str, value: float) -> bool:
    try:
        return float(suffix) == value
    except ValueError:
        return False


def automatic_device() -> Literal["cpu", "cuda"]:
    """Use the current CUDA device when PyTorch can access it."""
    return "cuda" if torch.cuda.is_available() else "cpu"


class Machine(RunSettings):
    """Resolved runtime settings stored in a plan, including historical plans."""

    device: Literal["cpu", "cuda"]
    workers: NonNegative
    pin_memory: bool


class EarlySelectionConfig(Schema):
    experiment: Experiment
    components: Components
    machine_name: Name | None = None  # Older resolved plans stored a profile label.
    machine: Machine

    @model_validator(mode="before")
    @classmethod
    def read_archived_plan(cls, value: Any) -> Any:
        """Older plans already contain the resolved settings from their third YAML."""
        if (
            isinstance(value, dict)
            and isinstance(value.get("experiment"), dict)
            and "environment" in value["experiment"]
        ):
            experiment = value["experiment"].copy()
            experiment.pop("environment")
            machine = value["machine"]
            experiment.update({key: machine[key] for key in RunSettings.model_fields if key in machine})
            return dict(value, experiment=experiment)
        return value

    @model_validator(mode="after")
    def check_links(self) -> "EarlySelectionConfig":
        exp, catalog = self.experiment, self.components
        for axis, names in exp.matrix.model_dump().items():
            available = getattr(catalog, axis)
            missing = sorted(set(names).difference(available))
            if missing:
                raise ValueError(
                    f"matrix.{axis}: {missing} missing in components.{axis}, available: {sorted(available)}"
                )
        from src.data.datasets import DATASET_REGISTRY
        from src.registry import MODEL_REGISTRY

        _unique([catalog.datasets[k].raw_directory for k in exp.matrix.datasets], "datasets.raw_directory")
        _unique([catalog.datasets[k].directory_template for k in exp.matrix.datasets], "datasets.directory_template")
        for name in exp.matrix.datasets:
            data = catalog.datasets[name]
            if name not in DATASET_REGISTRY:
                raise ValueError(f"Unknown dataset handler {name}")
            DATASET_REGISTRY[name].check_recipe(data)
            diag = self.diagnostics_for(name, exp.matrix.models[0])
            if data.panel_size != diag.panel.batches * diag.panel.batch_size:
                raise ValueError(f"datasets.{name}.panel_size does not match diagnostics.panel")
            batch = exp.training.batch_size
            if max(diag.raw_steps) > (data.train_size + batch - 1) // batch:
                raise ValueError(f"diagnostics.raw_steps exceed batches per epoch for datasets.{name}")
        for name in exp.matrix.models:
            if catalog.models[name].implementation not in MODEL_REGISTRY:
                raise ValueError(f"models.{name}: unknown implementation")
            total = catalog.models[name].epochs
            horizons = exp.selection.horizons(total)
            _unique(horizons + [total], f"models.{name}.epochs and selection.early_percent")
            if max(self.diagnostics_for(exp.matrix.datasets[0], name).probe_epochs) > total:
                raise ValueError(f"diagnostics.probe_epochs exceed models.{name}.epochs")
        return self

    def diagnostics_for(self, dataset: str, model: str) -> Diagnostics:
        """Replay a single archived schedule verbatim. Derive each matrix schedule independently."""
        exp = self.experiment
        if len(exp.matrix.datasets) == len(exp.matrix.models) == 1:
            return exp.diagnostics
        ds = self.components.datasets[dataset]
        epochs = self.components.models[model].epochs
        batch = exp.training.batch_size
        diag = Diagnostics.for_training(
            (ds.train_size + batch - 1) // batch, epochs, exp.selection.horizons(epochs), ds.panel_size
        )
        diag.phases = exp.diagnostics.phases
        diag.panel.noise_replicas = exp.diagnostics.panel.noise_replicas
        return diag

    def for_dataset(self, dataset: str) -> "EarlySelectionConfig":
        """Bind input paths and panel settings without changing the series or its training seeds."""
        exp = self.experiment
        if exp.matrix.datasets == [dataset]:
            return self
        ds = self.components.datasets[dataset]
        raw_root = str(Path(self.machine.raw_root) / ds.raw_directory)
        settings = dict(raw_root=raw_root, trusted_manifest=ds.trusted_manifest)
        local = exp.model_copy(
            update=dict(
                **settings,
                matrix=exp.matrix.model_copy(update={"datasets": [dataset]}),
                diagnostics=self.diagnostics_for(dataset, exp.matrix.models[0]),
            )
        )
        return self.model_copy(update=dict(experiment=local, machine=self.machine.model_copy(update=settings)))


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.tag != "tag:yaml.org,2002:str":
                raise ValueError(f"expected a string key on line {key.start_mark.line + 1}")
            if key.value in seen:
                raise ValueError(f"duplicate key {key.value!r} on line {key.start_mark.line + 1}")
            seen.add(key.value)
        return super().construct_mapping(node, deep=deep)


class SeriesData(LoaderSettings):
    datasets: list[Name]
    root: FileName


class ModelRun(Schema):
    name: Name
    epochs: Annotated[int, Field(gt=1)]


class SeriesTraining(Schema):
    batch_size: PositiveInt
    scheduler: Literal["constant"]
    num_runs: PositiveInt


class SearchOptions(Schema):
    n_trials: PositiveInt
    top_k: Annotated[int, Field(ge=3)]
    recheck_runs: PositiveInt


class Noise(Schema):
    clean: Literal[True]
    gaussian: list[Annotated[float, Field(gt=0)]] = []
    salt_pepper: list[Annotated[float, Field(gt=0, le=1)]] = []

    def scenarios(self) -> dict[str, Clean | Gaussian | SaltPepper]:
        result: dict[str, Clean | Gaussian | SaltPepper] = {"no_noise": Clean(kind="clean")}
        for kind, levels in (("gaussian", self.gaussian), ("salt_pepper", self.salt_pepper)):
            if levels:
                _unique(levels, f"noise.{kind}")
            for level in levels:
                # Match existing PNG folder names (0.10), retaining finer levels losslessly.
                suffix = f"{level:.2f}"
                if float(suffix) != level:
                    suffix = format(Decimal(str(level)), "f")
                result[f"{kind}_{suffix}"] = (
                    Gaussian(kind="gaussian", std=level)
                    if kind == "gaussian"
                    else SaltPepper(kind="salt_pepper", amount=level)
                )
        return result


class ExperimentFile(Schema):
    """Research choices only. Technical settings are recorded in the resolved Experiment."""

    experiment_name: Name
    data: SeriesData
    models: list[ModelRun]
    training: SeriesTraining
    optimizers: list[Name]
    search: SearchOptions
    selection: SelectionOptions
    noise: Noise

    def resolve(self, catalog: dict[str, Any]) -> tuple[Experiment, Components]:
        matrix = Matrix(datasets=self.data.datasets, models=[m.name for m in self.models], optimizers=self.optimizers)
        components = Components.from_catalog(catalog, {m.name: m.epochs for m in self.models})
        if missing := set(matrix.datasets) - components.datasets.keys():
            raise ValueError(f"matrix.datasets: {sorted(missing)} missing in components.datasets")
        if self.search.top_k > self.search.n_trials:
            raise ValueError("search.top_k must not exceed search.n_trials")
        dataset = components.datasets[matrix.datasets[0]]
        root = Path(self.data.root)
        epochs = self.models[0].epochs
        batch = self.training.batch_size
        batches = (dataset.train_size + batch - 1) // batch
        exp = Experiment(
            series=self.experiment_name,
            raw_root=str(root / dataset.raw_directory if len(matrix.datasets) == 1 else root),
            source_root=str(root / "preprocessed"),
            trusted_manifest=dataset.trusted_manifest if len(matrix.datasets) == 1 else None,
            data=LoaderSettings(num_workers=self.data.num_workers, pin_memory=self.data.pin_memory),
            matrix=matrix,
            scenarios=self.noise.scenarios(),
            seeds=Seeds(
                screen=generate_run_seeds(1, stream=1),
                recheck=generate_run_seeds(self.search.recheck_runs, stream=2),
                timing_only=generate_run_seeds(3, stream=3),
                confirm=generate_run_seeds(self.training.num_runs),
            ),
            training=Training(batch_size=batch, scheduler=self.training.scheduler),
            search=Search(candidates_per_triple=self.search.n_trials),
            selection=Selection(**self.selection.model_dump(), recheck_top=self.search.top_k),
            diagnostics=Diagnostics.for_training(batches, epochs, self.selection.horizons(epochs), dataset.panel_size),
        )
        return exp, components


def _read(path: Path) -> dict[str, Any]:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
        if not isinstance(data, dict):
            raise ValueError("expected a YAML mapping")
        return data
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_early_selection(path: str | Path) -> EarlySelectionConfig:
    """Read an embedded catalog or resolve a separate catalog relative to the series file."""
    source = Path(path).resolve()
    raw = _read(source)
    try:
        if "schema_version" in raw:
            exp = Experiment.model_validate(raw)
            catalog = Components.model_validate(_read(source.parent / exp.components))
        else:
            if "components" in raw:
                components = source
                recipes = raw.pop("components")
                if not isinstance(recipes, dict):
                    raise ValueError("components must be a mapping")
            else:
                components = source.with_name("components.yaml")
                nested = source.parent / "early_selection" / "components.yaml"
                if not components.exists() and nested.is_file():
                    components = nested
                recipes = _read(components)
            settings = ExperimentFile.model_validate(raw)
            exp, catalog = settings.resolve(recipes)
            exp.components = components.relative_to(source.parent).as_posix()
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if exp.schema_version == 3:
        if exp.stages != list(STAGES) or exp.tracking != "mlflow" or exp.diagnostics.phases != list(STAGES[:3]):
            raise ValueError("Version 3 requires all stages, MLflow and diagnostics on every training phase")
        if exp.diagnostics.panel.noise_replicas != 2:
            raise ValueError("Version 3 requires two noise_replicas")
    device = automatic_device()
    cuda = device == "cuda"
    workers = exp.data.num_workers
    if workers is None:
        workers = 4 if cuda and exp.matrix.datasets != ["synthetic"] else 0
    machine = Machine(
        **exp.model_dump(include=set(RunSettings.model_fields)),
        device=device,
        workers=workers,
        pin_memory=cuda if exp.data.pin_memory is None else exp.data.pin_memory,
    )
    try:
        return EarlySelectionConfig(experiment=exp, components=catalog, machine=machine)
    except ValidationError as exc:
        raise ValueError(f"{source.name} + {exp.components}: {exc}") from exc
