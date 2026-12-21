import logging
import platform
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from pydantic import TypeAdapter

from src.config import EarlySelectionConfig
from src.data.processing import DataSources, data_for
from src.experiment.store import MEASUREMENT_SCHEMA, fit_inputs, load_accepted_fit, read_json, save_json, write_table
from src.registry import OPTIMIZER_IMPLEMENTATIONS, build_model, model_recipe
from src.training.tuner import OptimizerDraw, draw_grid, grid_id
from src.types import Assignment, Candidate, FitFactory, FitSpec, Selection, Snapshot, Triple
from src.utils import checksum, digest


def plan_screen(cfg: EarlySelectionConfig, candidates: Sequence[Candidate], factory: FitFactory) -> list[FitSpec]:
    """Schedules one training seed per candidate and training scenario."""
    exp = cfg.experiment
    return [factory("screen", c, q, exp.seeds.screen[0]) for c, q in product(candidates, exp.scenarios)]


def plan_recheck(
    cfg: EarlySelectionConfig, candidates: Sequence[Candidate], factory: FitFactory, shortlists: Sequence[Selection]
) -> list[FitSpec]:
    """Repeats the union of horizon shortlists on independent tuning seeds."""
    if not shortlists or any(s.rule != "screen" for s in shortlists):
        raise ValueError("recheck requires screen shortlists")
    members = {(s.triple, s.source_scenario, cid) for s in shortlists for cid in s.ordered_ids}
    exp = cfg.experiment
    return [
        factory("recheck", c, q, seed)
        for c, q, seed in product(candidates, exp.scenarios, exp.seeds.recheck)
        if (c.triple, q, c.candidate_id) in members
    ]


def roles(cfg: EarlySelectionConfig, total: int) -> Iterator[tuple[str, int, int, int, str]]:
    """Yields each requested comparison with its selection and checkpoint horizons."""
    exp = cfg.experiment
    for comparison in exp.evaluation.comparisons:
        if comparison == "full_full":
            yield comparison, total, 1, total, "recheck"
        else:
            for h in exp.selection.horizons(total):
                if comparison == "early_early":
                    yield comparison, h, 1, h, "recheck"
                else:
                    for size in exp.selection.early_shortlist_sizes:
                        yield comparison, h, size, total, "recheck" if size == 1 else f"full_within_{size}"


def plan_confirm(
    cfg: EarlySelectionConfig, candidates: Sequence[Candidate], factory: FitFactory, selections: Sequence[Selection]
) -> tuple[list[FitSpec], list[Assignment]]:
    """Maps selected roles to unique training runs and required checkpoints."""
    exp = cfg.experiment
    choices = {(s.triple, s.source_scenario, s.horizon, s.rule): s for s in selections}
    by_id = {c.candidate_id: c for c in candidates}
    fits: dict[str, FitSpec] = {}
    horizons: dict[str, set[int]] = defaultdict(set)
    assignments = []
    for triple in dict.fromkeys(c.triple for c in candidates):
        for mode, q in product(exp.selection.parameter_source, exp.scenarios):
            source = "no_noise" if mode == "clean" else q
            for role, h, size, snapshot, rule in roles(cfg, cfg.components.models[triple.model].epochs):
                choice = choices.get((triple, source, h, rule))
                if choice is None:
                    raise ValueError(f"confirm requires recheck for {triple}, {source}, {h}, {rule}")
                cid = choice.winner_id
                if cid is None:
                    continue
                for seed in exp.seeds.confirm:
                    fit = factory("confirm", by_id[cid], q, seed)
                    fid = fit.fit_id
                    if fits.setdefault(fid, fit) != fit:
                        raise ValueError(f"fit_id collision: {fid}")
                    horizons[fid].add(snapshot)
                    assignments.append(
                        Assignment(choice.selection_id, mode, source, q, role, h, size, snapshot, seed, cid, fid)
                    )
    return [replace(f, requested_horizons=tuple(sorted(horizons[k]))) for k, f in fits.items()], assignments


def plan_evaluation(
    assignments: Sequence[Assignment], snapshots: Sequence[Snapshot], scenarios: Iterable[str]
) -> list[tuple[Snapshot, str]]:
    """Pairs each distinct requested checkpoint with all test scenarios."""
    needed = {(a.fit_id, a.snapshot_horizon) for a in assignments}
    unique: dict[str, Snapshot] = {}
    for snap in snapshots:
        if (snap.fit_id, snap.requested_horizon) in needed:
            if unique.setdefault(snap.checkpoint_id, snap).checksum != snap.checksum:
                raise ValueError(f"checkpoint_id collision: {snap.checkpoint_id}")
    return list(product(unique.values(), scenarios))


ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def collect_versions() -> dict[str, Any]:
    """Captures the dependencies and source files that affect a training trajectory."""
    files = [
        *(f"models/{p.stem}" for p in sorted((ROOT / "src/models").glob("*.py"))),
        "data/datasets",
        "training/train",
        "training/evaluate",
        "data/noises",
        "data/processing",
        "utils",
        "training/single_run",
        "training/early_stopping",
        "training/scheduler",
        "registry",
        "data/cache",
        "training/optimizers",
        "training/diagnostics",
    ]
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        lock=checksum(ROOT / "uv.lock"),
        packages={
            p: version(p)
            for p in (
                "torch",
                "torchvision",
                "optuna",
                "torch-optimizer",
                "pyarrow",
                "numpy",
                "pillow",
                "scikit-learn",
                "scipy",
            )
        },
        sources={p: checksum(ROOT / "src" / f"{p}.py") for p in files},
    )


def _optimizer_grid(cfg: EarlySelectionConfig, root: Path, name: str) -> list[OptimizerDraw]:
    """Read the actual draws on resume. The checksum covers all rows in draw order."""
    key = grid_id(cfg, name)
    path = root / "candidates" / f"{key}.parquet"
    if not path.exists():
        points = draw_grid(cfg, name)
        checksum = digest(points)
        write_table(path, [dict(asdict(point), grid_hash=checksum) for point in points])
        logger.info(
            "Saved grid for %s: %d settings (seed %d)",
            name,
            len(points),
            points[0].sampler_seed,
            extra={"details": f" | path={path}"},
        )
        return points
    rows = pq.ParquetFile(path).read().to_pylist()
    hashes = {row.pop("grid_hash", None) for row in rows}
    if (
        len(rows) != cfg.experiment.search.candidates_per_triple
        or hashes != {digest(rows)}
        or any(row["list_id"] != key or row["optimizer"] != name for row in rows)
    ):
        raise ValueError(f"Candidate grid mismatch {path}")
    points = TypeAdapter(list[OptimizerDraw]).validate_python(rows)
    logger.info(
        "Reused grid for %s: %d settings (seed %d)",
        name,
        len(points),
        points[0].sampler_seed,
        extra={"details": f" | path={path}"},
    )
    return points


def prepare_candidates(cfg: EarlySelectionConfig, root: Path, synthetic: bool = False) -> list[Candidate]:
    """Prepare all optimizer grids before binding them to the dataset/model matrix."""
    from src.training.optimizers import build_optimizer

    m = cfg.experiment.matrix
    if synthetic != (m.datasets == ["synthetic"]):
        raise ValueError(f"Unsupported matrix {m}")
    for key in m.optimizers:
        if cfg.components.optimizers[key].implementation != OPTIMIZER_IMPLEMENTATIONS.get(key):
            raise ValueError(f"Unknown or incompatible matrix.optimizers entry {key}")
    grids = {name: _optimizer_grid(cfg, root, name) for name in m.optimizers}
    result = []
    for dataset, architecture in product(m.datasets, m.models):
        model = build_model(cfg, dataset, architecture)
        for grid in grids.values():
            for point in grid:
                candidate = point.bind(dataset, architecture)
                build_optimizer(model, candidate)
                result.append(candidate)
    return result


def save_plan(
    cfg: EarlySelectionConfig,
    source: Path,
    root: Path,
    items: list[Candidate],
    env: dict[str, Any],
    data_id: str | dict[str, str] | None = None,
) -> Path:
    """Records the resolved inputs and queue size under a content-based plan ID."""
    exp = cfg.experiment
    epochs = {m: cfg.components.models[m].epochs for m in exp.matrix.models}
    horizons = {m: exp.selection.horizons(n) + [n] for m, n in epochs.items()}
    files = exp.input_files(source)
    hashes = {k: checksum(p) for k, p in files.items()}
    n = len(items) * len(exp.scenarios)
    plan = dict(
        config=cfg.model_dump(exclude_none=True),
        versions=env,
        sha256=hashes,
        candidates=items,
        data_id=data_id,
        horizons=horizons,
        diagnostics_by_pair={
            d: {m: cfg.diagnostics_for(d, m).model_dump() for m in epochs} for d in exp.matrix.datasets
        },
        decision_sources={str(p.relative_to(ROOT)): checksum(p) for p in (ROOT / "src").rglob("*.py")},
        diagnostic_epsilon=1e-12,
        measurement_schema=MEASUREMENT_SCHEMA if exp.schema_version == 3 else 2,
        screen=n,
        screen_epochs=len(exp.scenarios) * sum(epochs[c.triple.model] for c in items),
        recheck_max=len(exp.matrix.optimizers)
        * len(exp.scenarios)
        * len(exp.seeds.recheck)
        * len(exp.matrix.datasets)
        * sum(
            min(exp.search.candidates_per_triple, len(cuts) * exp.selection.recheck_top) for cuts in horizons.values()
        ),
    )
    pid = digest(plan)
    folder = root / "plans" / pid
    for filename, payload in (("resolved_plan.json", dict(plan, plan_id=pid)), ("versions.json", env)):
        target = folder / filename
        if not target.exists():
            save_json(target, payload)
        elif digest(read_json(target)) != digest(payload):
            raise ValueError(f"Existing plan checksum mismatch {target}")
    for name, file in files.items():
        copy = folder / f"{name}.yaml"
        if not copy.exists():
            copy.write_bytes(file.read_bytes())
        if checksum(copy) != hashes[name]:
            raise ValueError(f"Configuration checksum mismatch for {copy} or {file}")
    return folder


def _active_execution(execution: dict[str, Any], diagnostics: bool) -> dict[str, Any]:
    """Keep the plan intact. The same filtered inputs identify and validate a fit."""
    versions = execution.get("versions", {})
    if diagnostics or "sources" not in versions:
        return execution
    sources = versions["sources"].copy()
    sources.pop("training/diagnostics", None)
    return dict(execution, versions=dict(versions, sources=sources))


def build_fit_spec(
    cfg: EarlySelectionConfig,
    data: DataSources,
    execution: dict[str, Any],
    phase: str,
    c: Candidate,
    q: str,
    seed: int,
) -> FitSpec:
    """Identifies a physical training run independently of its selection roles."""
    exp = cfg.experiment
    ds = cfg.components.datasets[c.triple.dataset]
    data = data_for(data, c.triple.dataset)
    recipe = dict(
        **exp.training.model_dump(),
        **model_recipe(cfg, c.triple.dataset, c.triple.model),
        train_size=ds.train_size,
        val_size=ds.val_size,
    )
    diag = {}
    if phase in exp.diagnostics.phases:
        diag = dict(
            **cfg.diagnostics_for(c.triple.dataset, c.triple.model).model_dump(),
            panel_id=data.panel_id,
            scenarios=list(exp.scenarios),
        )
    f = FitSpec(
        "",
        phase,
        c.triple,
        c,
        q,
        data.manifest.split_id,
        data.train_data_id(q),
        seed,
        cfg.components.models[c.triple.model].epochs,
        exp.training.batch_size,
        recipe,
        dict(
            _active_execution(execution, bool(diag)),
            measurement_schema=MEASUREMENT_SCHEMA if exp.schema_version == 3 else 2,
        ),
        diag,
    )
    return replace(f, fit_id=digest(fit_inputs(f)))


def compatible_factory(
    cfg: EarlySelectionConfig, root: Path, items: list[Candidate], factory: FitFactory
) -> FitFactory:
    """Resolve pre-schema search IDs before the first training, even after an interrupted plan."""
    candidates = {(c.triple, c.params_hash): c for c in items}
    aliases: dict[str, FitSpec] = {}
    changed: set[str] = set()
    exp = cfg.experiment
    for marker in sorted((root / "fits").glob("*/accepted.json")):
        meta = read_json(marker)
        old = meta["inputs"]
        execution = old["execution"]
        phase, scenario, seed = old["phase"], old["train_scenario"], old["seed"]
        candidate = candidates.get((Triple(**old["triple"]), old["params_hash"]))
        if (
            not candidate
            or phase not in exp.stages
            or scenario not in exp.scenarios
            or seed not in getattr(exp.seeds, phase)
        ):
            continue
        spec = factory(phase, candidate, scenario, seed)
        if (root / "fits" / spec.fit_id / "accepted.json").exists():
            continue
        if execution.get("measurement_schema", 1) == spec.execution["measurement_schema"]:
            changed.update(
                k
                for k in ("device", "workers", "pin_memory", "precision", "threads", "versions")
                if execution.get(k) != spec.execution.get(k)
            )
            continue
        # A legacy attempt may differ only by the inactive diagnostic source and schema tag.
        inputs = dict(
            old,
            execution=dict(
                _active_execution(execution, bool(old["diagnostics"])),
                measurement_schema=spec.execution["measurement_schema"],
            ),
        )
        reason = ""
        if exp.schema_version == 3:
            reason = "incompatible measurement schema"
        elif digest(old) != marker.parent.name:
            reason = "unverified legacy ID"
        elif old["diagnostics"] or spec.diagnostics:
            reason = "legacy diagnostics lack verified measurement coverage"
        elif digest(inputs) != spec.fit_id:
            reason = "different " + ", ".join(
                k for k, v in fit_inputs(spec).items() if digest(v) != digest(inputs.get(k))
            )
        elif "timings.parquet" not in meta["files"]:
            reason = "missing timings"
        elif spec.fit_id in aliases:
            reason = "ambiguous legacy attempts"
        if reason:
            raise ValueError(f"Incompatible legacy {phase} fit {marker}: {reason}. Use report or a new series.")
        archived = replace(spec, fit_id=marker.parent.name, execution=execution)
        if load_accepted_fit(root, archived) is None:
            raise ValueError(f"Incomplete legacy fit {marker}")
        aliases[spec.fit_id] = archived

    if changed:
        logger.warning(
            "Previously accepted fits have different %s. Check the new training counts before continuing.",
            ", ".join(sorted(changed)),
        )

    def resolve(phase: str, candidate: Candidate, scenario: str, seed: int) -> FitSpec:
        spec = factory(phase, candidate, scenario, seed)
        return aliases.get(spec.fit_id, spec)

    return resolve if aliases else factory
