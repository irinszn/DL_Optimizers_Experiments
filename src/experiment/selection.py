"""Prefix-only decisions. An absent fit is missing, a truncated accepted curve diverged."""

import logging
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from fractions import Fraction
from itertools import product
from math import isfinite
from pathlib import Path

from src.config import EarlySelectionConfig
from src.experiment.journal import percent
from src.experiment.store import StageIndex, checked_index, read_json, save_json
from src.types import Curves, EpochRow, FitIndex, FitSpec, Row, Selection, Triple
from src.utils import digest

logger = logging.getLogger(__name__)


def exact_mean_pct(counts: Sequence[tuple[int, int]]) -> Fraction:
    """Mean accuracy in percent with equal weight per seed, before any float conversion."""
    if not counts:
        raise ValueError("At least one seed is required")
    n = counts[0][1]
    if all(size == n for _, size in counts):
        return Fraction(100 * sum(correct for correct, _ in counts), n * len(counts))
    total = sum((Fraction(correct, size) for correct, size in counts), Fraction())
    return total * 100 / len(counts)


def score_prefix(curve: Sequence[EpochRow], horizon: int) -> tuple[float, int] | None:
    """Returns the first best accuracy and epoch within a complete prefix."""
    prefix = curve[:horizon]
    if not prefix or len(prefix) != horizon:
        return None
    if any(
        row.epoch != i or row.status != "completed" or row.val_n <= 0 or not isfinite(row.val_accuracy_pct)
        for i, row in enumerate(prefix, 1)
    ):
        return None
    best = max(prefix, key=lambda row: Fraction(row.val_correct, row.val_n))
    return best.val_accuracy_pct, best.epoch


def prefix_peak(curves: Curves, fit_id: str | None, seed: int, horizon: int) -> Row:
    """Keep the original counts and first best epoch behind a seed score."""
    if fit_id is None or fit_id not in curves:
        return dict(seed=seed, fit_id=fit_id, reason="missing_fit")
    best = score_prefix(curves[fit_id], horizon)
    if best is None:
        return dict(seed=seed, fit_id=fit_id, reason="invalid_prefix")
    row = curves[fit_id][best[1] - 1]
    return dict(seed=seed, fit_id=fit_id, epoch=row.epoch, correct=row.val_correct, n=row.val_n)


def index_fits(specs: Sequence[FitSpec], phase: str) -> FitIndex:
    """Indexes physical fits by triple, scenario, candidate and seed."""
    index: FitIndex = defaultdict(dict)
    for spec in specs:
        if spec.phase != phase:
            continue
        group = index[spec.triple, spec.train_scenario]
        key = (spec.candidate.candidate_id, spec.seed)
        if key in group:
            raise ValueError(f"duplicate {phase} input: {key}")
        group[key] = spec.fit_id
    return index


def _rank(
    triple: Triple,
    source: str,
    horizon: int,
    rule: str,
    ids: tuple[str, ...],
    seeds: list[int],
    fits: dict[tuple[str, int], str],
    curves: Curves,
    *,
    budget: int,
    limit: int,
    parent: str = "",
    blocked: str | None = None,
) -> Selection:
    scores: dict[str, dict[int, float | None]] = {}
    exclusions: dict[str, str] = {}
    exact: dict[str, Fraction] = {}
    inputs = []
    for cid in ids:
        scores[cid] = {}
        counts = []
        for seed in seeds:
            fid = fits.get((cid, seed))
            value = None
            if fid is None or fid not in curves:
                blocked = "missing_fit"
                exclusions[cid] = blocked
            else:
                prefix = curves[fid][:budget]
                best = score_prefix(prefix, budget)
                if best:
                    value, epoch = best
                    row = prefix[epoch - 1]
                    counts.append((row.val_correct, row.val_n))
                else:
                    exclusions[cid] = "invalid_prefix"
                inputs.append((fid, best, counts[-1] if best else None))
            scores[cid][seed] = value
        if cid not in exclusions:
            exact[cid] = exact_mean_pct(counts)
    means = {cid: float(exact[cid]) if cid in exact else None for cid in ids}
    ranked = sorted(exact, key=lambda cid: (-exact[cid], cid))
    order = () if blocked else tuple(ranked[:limit])
    reason = blocked or (None if order else "no_eligible_candidates")
    sid = digest(
        ["prefix_counts_v2", asdict(triple), source, horizon, rule, ids, seeds, budget, limit, parent, inputs, reason]
    )
    return Selection(
        sid,
        triple,
        source,
        horizon,
        rule,
        ids,
        order,
        scores,
        means,
        order[0] if order else None,
        "completed" if order else "unavailable",
        reason,
        exclusions,
    )


def make_shortlists(cfg: EarlySelectionConfig, screen_specs: Sequence[FitSpec], curves: Curves) -> list[Selection]:
    """Ranks screen candidates independently for each validation horizon."""
    exp = cfg.experiment
    out = []
    for (triple, source), fits in index_fits(screen_specs, "screen").items():
        ids = tuple(sorted({cid for cid, _ in fits}))
        total = cfg.components.models[triple.model].epochs
        for h in [*exp.selection.horizons(total), total]:
            out.append(
                _rank(
                    triple,
                    source,
                    h,
                    "screen",
                    ids,
                    exp.seeds.screen,
                    fits,
                    curves,
                    budget=h,
                    limit=exp.selection.recheck_top,
                    blocked="missing_candidates" if len(ids) != exp.search.candidates_per_triple else None,
                )
            )
    return out


def select(
    cfg: EarlySelectionConfig, shortlists: Sequence[Selection], recheck_specs: Sequence[FitSpec], curves: Curves
) -> list[Selection]:
    """Selects winners using only the new recheck seeds for each shortlist."""
    exp = cfg.experiment
    index = index_fits(recheck_specs, "recheck")
    out = []
    for original in shortlists:
        triple, source, h = original.triple, original.source_scenario, original.horizon
        fits = index.get((triple, source), {})
        total = cfg.components.models[triple.model].epochs
        choice = _rank(
            triple,
            source,
            h,
            "recheck",
            original.ordered_ids,
            exp.seeds.recheck,
            fits,
            curves,
            budget=h,
            limit=exp.selection.recheck_top,
            parent=original.selection_id,
            blocked=original.reason,
        )
        out.append(choice)
        if h < total:
            for size in exp.selection.early_shortlist_sizes:
                if size > 1:
                    ids = choice.ordered_ids[:size]
                    out.append(
                        _rank(
                            triple,
                            source,
                            h,
                            f"full_within_{size}",
                            ids,
                            exp.seeds.recheck,
                            fits,
                            curves,
                            budget=total,
                            limit=size,
                            parent=choice.selection_id,
                            blocked="insufficient_finalists" if len(ids) < size else None,
                        )
                    )
    return out


def _pair_keys(cfg: EarlySelectionConfig) -> Iterator[tuple[str, str, str, str, int]]:
    exp = cfg.experiment
    for dataset, model, mode in product(exp.matrix.datasets, exp.matrix.models, exp.selection.parameter_source):
        total = cfg.components.models[model].epochs
        for source in ["no_noise"] if mode == "clean" else sorted(exp.scenarios):
            for horizon in [*exp.selection.horizons(total), total]:
                yield dataset, model, mode, source, horizon


def select_pairs(cfg: EarlySelectionConfig, index: StageIndex, curves: Curves) -> list[Row]:
    """Compare only within-method recheck winners, using the prefix of each fresh seed."""
    choices = {(s.triple, s.source_scenario, s.horizon): s for s in index.selections if s.rule == "recheck"}
    fits = index_fits(index.specs, "recheck")
    candidates = {c.candidate_id: c for c in index.candidates}
    expected = sorted(cfg.experiment.matrix.optimizers)
    rows = []
    for dataset, model, mode, source, h in _pair_keys(cfg):
        scores: dict[str, Fraction] = {}
        methods: dict[str, Row] = {}
        for opt in expected:
            triple = Triple(dataset, model, opt)
            choice = choices.get((triple, source, h))
            cid = choice.winner_id if choice else None
            reason = choice.reason if choice else "missing_method"
            peaks: list[Row] = []
            if cid is not None and choice is not None:
                if candidates[cid].triple != triple or cid != choice.ordered_ids[0]:
                    raise ValueError(f"Inconsistent winner for {triple}, {source}, {h}")
                peaks = [
                    prefix_peak(curves, fits[triple, source].get((cid, seed)), seed, h)
                    for seed in cfg.experiment.seeds.recheck
                ]
                reason = next((p["reason"] for p in peaks if "reason" in p), reason)
                if not reason:
                    scores[opt] = exact_mean_pct([(r["correct"], r["n"]) for r in peaks])
            methods[opt] = dict(
                selection_id=choice.selection_id if choice else None,
                candidate_id=cid,
                params_hash=candidates[cid].params_hash if cid else None,
                peaks=peaks,
                mean_accuracy_pct=float(scores[opt]) if opt in scores else None,
                reason=reason,
            )
        complete = len(scores) == len(expected)
        maximum = max(scores.values()) if complete else None
        leaders = [opt for opt in expected if opt in scores and scores[opt] == maximum]
        winner = leaders[0] if complete else None
        decision = dict(
            dataset=dataset,
            model=model,
            parameter_source=mode,
            source_scenario=source,
            selection_horizon=h,
            rule="recheck_exact_mean_first_peak_lexical_optimizer_v1",
            methods=methods,
            leaders=leaders,
            optimizer=winner,
            candidate_id=methods[winner]["candidate_id"] if winner else None,
            selection_id=methods[winner]["selection_id"] if winner else None,
            status="completed" if complete else "unavailable",
            reason=None if complete else "incomplete_methods",
        )
        rows.append(dict(decision, pair_id=digest(decision)))
    return rows


def read_pairs(folder: Path, index: StageIndex) -> list[Row] | None:
    """An archive without a pretest record has no historical recommendation."""
    path = folder / "pairs.json"
    if not path.is_file():
        return None
    payload = read_json(path)
    sha = payload.pop("checksum")
    links = [s.selection_id for s in index.selections if s.rule == "recheck"]
    if digest(payload) != sha or payload["plan_id"] != folder.name or payload["recheck_ids"] != links:
        raise ValueError(f"Incorrect pretest decision file {path}")
    return payload["decisions"]


def freeze_pairs(folder: Path, cfg: EarlySelectionConfig, index: StageIndex, curves: Curves) -> None:
    """Persist once, before confirm. An interrupted repeat must agree with the original decisions."""
    decisions = select_pairs(cfg, index, curves)
    previous = read_pairs(folder, index)
    if previous is not None:
        if previous != decisions:
            raise ValueError(f"Pretest decisions changed in {folder}")
        return
    old = folder / "index.json"
    if old.exists() and "recheck" in checked_index(old).completed:
        raise ValueError(f"Missing pretest decisions in {folder}")
    payload = dict(
        plan_id=folder.name,
        recheck_ids=[s.selection_id for s in index.selections if s.rule == "recheck"],
        decisions=decisions,
    )
    save_json(folder / "pairs.json", dict(payload, checksum=digest(payload)))
    settings = {c.candidate_id: c.draw_index + 1 for c in index.candidates}
    for row in decisions:
        winner = row["optimizer"]
        logger.log(
            logging.INFO if winner else logging.WARNING,
            "Validation selection: %s / %s | %s / %s | Horizon: %d | %s, config %s | Mean Val Acc: %s (%s)",
            row["dataset"],
            row["model"],
            row["parameter_source"],
            row["source_scenario"],
            row["selection_horizon"],
            winner,
            settings.get(row["candidate_id"], "N/A"),
            percent(row["methods"][winner]["mean_accuracy_pct"] if winner else None),
            row["reason"] or row["status"],
            extra={"details": f" | candidate_id={row['candidate_id']}"},
        )
