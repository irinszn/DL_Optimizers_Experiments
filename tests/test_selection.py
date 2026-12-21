"""Cross-checks for the independent seven-candidate example and physical queues."""
from dataclasses import replace

import pytest

from src.config import load_early_selection
from src.experiment.metrics import rank_dynamics, spearman
from src.experiment.plan import plan_confirm, plan_evaluation, plan_recheck, plan_screen
from src.experiment.report import summarize
from src.experiment.selection import make_shortlists, score_prefix, select
from src.types import Candidate, EpochRow, FitSpec, Snapshot, Triple


def curve(fid, values):
    return [
        EpochRow(fid, "test", i, 100, 1.0, 100, v, 1.0, float(v), 1.0, "completed") for i, v in enumerate(values, 1)
    ]


def factory(phase, c, q, seed):
    return FitSpec(f"{phase}-{c.candidate_id}-{q}-{seed}", phase, c.triple, c, q, "s", "d", seed, 2, 2, {}, {}, {})


def candidate(cid, name="adamw"):
    return Candidate(Triple("cifar10", "simplecnn", name), "l", 0, cid, 1, "{}", "{}", cid)


def config():
    cfg = load_early_selection("configs/example_config.yaml")
    cfg.experiment.matrix.optimizers = ["adamw"]
    cfg.experiment.search.candidates_per_triple = 7
    cfg.experiment.selection.early_percent = [50]
    cfg.components.models["simplecnn"].epochs = 2
    cfg.experiment.seeds.confirm = [1201]
    return cfg


def test_seven_candidates():
    case = dict(
        screen=dict(zip("ABCDEFG", [[88, 89], [80, 81], [79, 92], [78, 91], [77, 90], [76, 94], [75, 96]])),
        recheck={
            "A": [[70, 81], [71, 80], [72, 82]],
            "B": [[71, 84], [72, 83], [73, 85]],
            "C": [[72, 90], [73, 91], [74, 92]],
            "D": [[69, 85], [70, 86], [71, 87]],
            "E": [[73, 87], [74, 88], [75, 89]],
            "F": [[85, 91], [86, 92], [87, 93]],
            "G": [[90, 95], [91, 96], [92, 97]],
        },
        expected=dict(
            early_five=list("ABCDE"),
            full_five=list("GFCDE"),
            recheck_count=21,
            early_three=list("ECB"),
            early_top1="E",
            early_score=74,
            best_full_within_three="C",
            full_top1="G",
            full_score=96,
        ),
    )
    cfg = config()
    exp = cfg.experiment
    exp.scenarios = {"no_noise": exp.scenarios["no_noise"]}
    expected = case["expected"]
    candidates = [candidate(cid) for cid in case["screen"]]
    screen = plan_screen(cfg, candidates, factory)
    curves = {f.fit_id: curve(f.fit_id, case["screen"][f.candidate.candidate_id]) for f in screen}
    short = make_shortlists(cfg, screen, curves)
    assert list(short[0].ordered_ids) == expected["early_five"]
    assert list(short[1].ordered_ids) == expected["full_five"]
    jobs = plan_recheck(cfg, candidates, factory, short)
    assert len(jobs) == expected["recheck_count"]
    for f in jobs:
        curves[f.fit_id] = curve(f.fit_id, case["recheck"][f.candidate.candidate_id][exp.seeds.recheck.index(f.seed)])
    early, trio, full = select(cfg, short, jobs, curves)
    assert list(early.ordered_ids[:3]) == expected["early_three"]
    assert early.winner_id == expected["early_top1"]
    assert early.means["E"] == expected["early_score"]
    assert trio.winner_id == expected["best_full_within_three"]
    assert full.winner_id == expected["full_top1"]
    assert full.means["G"] == expected["full_score"]
    tables = summarize(
        cfg, "p", candidates, screen + jobs, curves, [], short, [early, trio, full], [], [], [], ["screen", "recheck"]
    )
    assert tables["choices"][0]["full_in_top3"] is False
    assert "leaderboard" not in tables
    assert tables["stage_summary"][-1]["status"] == "unavailable"
    for f in jobs:
        if f.candidate.candidate_id == "B":
            curves[f.fit_id][1] = replace(curves[f.fit_id][1], val_correct=99, val_accuracy_pct=99.0)
    first, late, _ = select(cfg, short, jobs, curves)
    assert first == early and late.winner_id == "B"
    curves[jobs[0].fit_id] = []
    assert "A" in select(cfg, short, jobs, curves)[0].exclusions
    del curves[jobs[0].fit_id]
    assert select(cfg, short, jobs, curves)[0].reason == "missing_fit"


def test_physical_queues_and_ties():
    cfg = load_early_selection("configs/example_config.yaml")
    exp = cfg.experiment
    candidates = [candidate(name + str(i), name) for name in exp.matrix.optimizers for i in range(5)]
    screen = plan_screen(cfg, candidates, factory)
    assert len({f.fit_id for f in screen}) == 175
    curves = {f.fit_id: curve(f.fit_id, [25] * 30) for f in screen}
    short = make_shortlists(cfg, screen, curves)
    assert short[0].winner_id == min(short[0].eligible_ids)
    jobs = plan_recheck(cfg, candidates, factory, short)
    assert len({f.fit_id for f in jobs}) == 525
    with pytest.raises(ValueError, match="recheck"):
        plan_confirm(cfg, candidates, factory, short)
    curves.update({f.fit_id: curve(f.fit_id, [25] * 30) for f in jobs})
    decisions = select(cfg, short, jobs, curves)
    fits, assignments = plan_confirm(cfg, candidates, factory, decisions)
    assert len(fits) == 105 and len(assignments) == 105 * 2 * 16
    for phase, specs in (("screen", screen), ("recheck", jobs), ("confirm", fits)):
        for method in exp.matrix.optimizers:
            for scenario in exp.scenarios:
                assert {s.seed for s in specs if s.triple.optimizer == method and s.train_scenario == scenario} == set(
                    getattr(exp.seeds, phase)
                )
    assert fits[0].requested_horizons == (2, 3, 6, 9, 15, 30)
    a = Snapshot(fits[0].fit_id, 2, 1, "x", "x", "sum")
    b = replace(a, requested_horizon=30)
    assert len(plan_evaluation(assignments, [a, b], exp.scenarios)) == 7
    assert len(plan_evaluation(assignments, [a, replace(b, best_epoch=29, checkpoint_id="y")], exp.scenarios)) == 14
    exp.selection.parameter_source = ["clean"]
    exp.evaluation.comparisons = ["full_full"]
    fits, assignments = plan_confirm(cfg, candidates, factory, decisions)
    assert len(assignments) == 105 and fits[0].requested_horizons == (30,)


def test_failures_and_spearman():
    assert score_prefix(curve("x", [22, 22, float("nan")]), 2) == (22, 1)
    assert score_prefix(curve("x", [22, 22, float("nan")]), 3) is None
    assert spearman([1, 2, 3], [3, 2, 1])[0] == pytest.approx(-1)
    assert spearman([1, 2, 2], [5, 6, 6])[0] == pytest.approx(1)
    assert spearman([1, 2, 3], [1, 1, 1]) == (None, "constant")
    fits = [factory("screen", candidate(c), "no_noise", 1) for c in "abcd"]
    curves = {f.fit_id: curve(f.fit_id, vals) for f, vals in zip(fits, ([1, 1], [2, 2], [3], [4]))}
    rows = rank_dynamics(fits, curves)
    assert len(rows) == 4 and rows[0]["rho_complete"] == pytest.approx(1)
    assert rows[0]["n_failed_t"] == 0 and rows[0]["n_failed_T"] == 2


def test_late_divergence_does_not_replace_finalist():
    cfg = config()
    cfg.experiment.scenarios = {"no_noise": cfg.experiment.scenarios["no_noise"]}
    candidates = [candidate(c) for c in "ABCDEFG"]
    screen = plan_screen(cfg, candidates, factory)
    short = make_shortlists(cfg, screen, {f.fit_id: curve(f.fit_id, [99, 99]) for f in screen})
    jobs = plan_recheck(cfg, candidates, factory, short)
    curves = {f.fit_id: curve(f.fit_id, [70 + i % 3, 90]) for i, f in enumerate(jobs)}
    curves[jobs[0].fit_id] = curves[jobs[0].fit_id][:1]
    first, trio, full = select(cfg, short, jobs, curves)
    assert first.winner_id == "A" and first.means["A"] == 71
    assert trio.eligible_ids == ("A", "B", "C") and trio.winner_id == "B"
    assert full.winner_id == "B"
    for job in jobs:
        if job.candidate.candidate_id in "ABC":
            curves[job.fit_id] = []
    first, trio, full = select(cfg, short, jobs, curves)
    assert first.winner_id == "D" and trio.reason == "insufficient_finalists" and trio.winner_id is None


def counted_curve(fid, correct, n):
    return [EpochRow(fid, "test", i, 100, 1.0, n, correct, 1.0, 100 * correct / n, 1.0, "completed") for i in (1, 2)]


@pytest.mark.parametrize("extra,reverse", [(0, False), (0, True), (1, False)])
def test_exact_recheck_top3_boundary(extra, reverse):
    cfg = config()
    exp = cfg.experiment
    exp.scenarios = {"no_noise": exp.scenarios["no_noise"]}
    candidates = [candidate(cid) for cid in "ABCDEFG"]
    screen = plan_screen(cfg, candidates, factory)
    curves = {f.fit_id: curve(f.fit_id, [90 if f.candidate.candidate_id == "B" else 80] * 2) for f in screen}
    short = make_shortlists(cfg, screen, curves)
    jobs = plan_recheck(cfg, candidates, factory, short)
    counts = dict(A=(3518, 3561, 3597), B=(3540, 3561, 3575 + extra), C=(4000,) * 3, D=(3900,) * 3, E=(3000,) * 3)
    for f in jobs:
        correct = counts[f.candidate.candidate_id][exp.seeds.recheck.index(f.seed)]
        curves[f.fit_id] = counted_curve(f.fit_id, correct, 4744)
    if reverse:
        exp.seeds.recheck.reverse()
    early, trio, full = select(cfg, short, jobs, curves)
    expected = ("C", "D", "B" if extra else "A")
    assert early.ordered_ids[:3] == trio.eligible_ids == full.ordered_ids[:3] == expected
    assert (early.means["A"] == early.means["B"]) == (not extra)
    tables = summarize(
        cfg, "p", candidates, screen + jobs, curves, [], short, [early, trio, full], [], [], [], ["screen", "recheck"]
    )
    rows = {r["candidate_id"]: r for r in tables["recheck_scores"] if r["selection_id"] == early.selection_id}
    assert rows[expected[-1]]["rank"] == 3
    assert rows["A"]["tied_at_boundary"] == (0 if extra else 2)


def test_different_sizes_keep_equal_seed_weight():
    cfg = config()
    exp = cfg.experiment
    exp.scenarios = {"no_noise": exp.scenarios["no_noise"]}
    candidates = [candidate(cid) for cid in "ABCDEFG"]
    screen = plan_screen(cfg, candidates, factory)
    short = make_shortlists(cfg, screen, {f.fit_id: curve(f.fit_id, [99, 99]) for f in screen})
    jobs = plan_recheck(cfg, candidates, factory, short)
    curves = {}
    for f in jobs:
        i = exp.seeds.recheck.index(f.seed)
        n = (10, 100, 1000)[i]
        correct = {"A": (10, 100, 100), "B": (7, 70, 700)}.get(f.candidate.candidate_id, (0, 0, 0))[i]
        curves[f.fit_id] = counted_curve(f.fit_id, correct, n)
    first, _, _ = select(cfg, short, jobs, curves)
    assert first.winner_id == "A" and first.means["A"] == first.means["B"] == 70


def _method_choices():
    from src.experiment.store import StageIndex

    cfg = config()
    exp = cfg.experiment
    exp.matrix.optimizers = ["lion", "lamb", "adamw"]
    exp.search.candidates_per_triple = 5
    exp.scenarios = {q: exp.scenarios[q] for q in ("no_noise", "gaussian_0.04")}
    candidates = [candidate(opt + str(i), opt) for opt in exp.matrix.optimizers for i in range(5)]
    screen = plan_screen(cfg, candidates, factory)
    curves = {f.fit_id: curve(f.fit_id, [40, 41]) for f in screen}
    short = make_shortlists(cfg, screen, curves)
    jobs = plan_recheck(cfg, candidates, factory, short)
    for f in jobs:
        values = {"adamw0": [80, 80], "adamw1": [75, 90], "lion0": [79, 94], "lamb0": [71, 80]}.get(
            f.candidate.candidate_id, [60, 62]
        )
        if f.train_scenario != "no_noise" and f.candidate.candidate_id == "lamb0":
            values = [95, 95]
        curves[f.fit_id] = curve(f.fit_id, values)
    index = StageIndex(candidates, screen + jobs, short, select(cfg, short, jobs, curves))
    return cfg, index, curves


def test_freeze_validation_pair_and_independent_test_leaders(tmp_path):
    from src.experiment.selection import freeze_pairs, read_pairs
    from src.types import Evaluation

    cfg, index, curves = _method_choices()
    freeze_pairs(tmp_path, cfg, index, curves)
    saved = (tmp_path / "pairs.json").read_bytes()
    freeze_pairs(tmp_path, cfg, index, curves)
    assert (tmp_path / "pairs.json").read_bytes() == saved
    pairs = read_pairs(tmp_path, index)
    assert len(pairs) == 6
    assert {p["source_scenario"] for p in pairs if p["parameter_source"] == "clean"} == {"no_noise"}
    assert {p["optimizer"] for p in pairs if p["source_scenario"] != "no_noise"} == {"lamb"}
    assert all(r["epoch"] == 1 for p in pairs for r in p["methods"]["adamw"]["peaks"] if p["selection_horizon"] == 1)
    jobs, assignments = plan_confirm(cfg, index.candidates, factory, index.selections)
    shots = [Snapshot(f.fit_id, h, h, f"{f.fit_id}-{h}", "f", "sha") for f in jobs for h in f.requested_horizons]
    by_fit = {f.fit_id: f.candidate.candidate_id for f in jobs}
    evaluations = []
    for shot, q in plan_evaluation(assignments, shots, cfg.experiment.scenarios):
        scores = (
            {"lamb0": 95} if shot.requested_horizon == 1 else {"adamw0": 81, "adamw1": 83, "lion0": 85, "lamb0": 84}
        )
        value = scores.get(by_fit[shot.fit_id], 72)
        evaluations.append(
            Evaluation(
                shot.checkpoint_id + q,
                shot.checkpoint_id,
                q,
                q,
                value,
                100,
                float(value),
                float(value),
                0.1,
                "completed",
            )
        )

    def calculate():
        return summarize(
            cfg,
            "p",
            index.candidates,
            index.specs + jobs,
            curves,
            [],
            index.shortlists,
            index.selections,
            assignments,
            shots,
            evaluations,
            ["screen", "recheck", "confirm", "evaluate"],
            pairs=read_pairs(tmp_path, index),
        )

    rows = calculate()
    clean = [r for r in rows["pair_summary"] if r["parameter_source"] == "clean"]
    assert len(clean) == 4
    for row in clean:
        assert row["early_optimizer"] == "adamw" and row["full_optimizer"] == "lion"
        assert row["early_test_leaders"] == '["lamb"]' and row["full_test_leaders"] == '["lion"]'
        assert (row["early_full_pct"], row["full_full_pct"]) == (81, 85)
        assert (row["pair_loss_pp"], row["method_gap_pp"], row["tuning_gap_pp"]) == (4, 2, 2)
    same = [
        r for r in rows["pair_summary"] if r["parameter_source"] == "per_scenario" and r["train_scenario"] != "no_noise"
    ]
    assert len(same) == 2 and all(r["same_pair"] and r["same_method"] and r["pair_loss_pp"] == 0 for r in same)
    evaluations[:] = [replace(e, correct=100, accuracy_pct=100.0) for e in evaluations]
    assert calculate()["pair_decisions"] == rows["pair_decisions"]
    assert (tmp_path / "pairs.json").read_bytes() == saved
    (tmp_path / "pairs.json").write_bytes(saved.replace(b'"optimizer":"adamw"', b'"optimizer":"lamb"'))
    with pytest.raises(ValueError, match="pretest decision"):
        calculate()


def test_pair_uses_only_admitted_prefix_and_planned_methods(tmp_path):
    from src.experiment.selection import freeze_pairs, read_pairs, select_pairs
    from src.experiment.store import save_json
    from src.utils import digest

    cfg, index, curves = _method_choices()
    early = select_pairs(cfg, index, curves)[0]
    assert early["optimizer"] == "adamw"
    for job in index.specs:
        if job.candidate.candidate_id == "lamb0":
            curves[job.fit_id][1] = replace(curves[job.fit_id][1], val_correct=100, val_accuracy_pct=100.0)
    index.selections = select(cfg, index.shortlists, index.specs, curves)
    assert select_pairs(cfg, index, curves)[0] == early
    index.selections = [d for d in index.selections if d.horizon == 1 and d.rule == "recheck"]
    assert select_pairs(cfg, index, curves)[0] == early
    for job in index.specs:
        if job.candidate.candidate_id == "lion0":
            curves[job.fit_id] = curve(job.fit_id, [80, 80])
    index.selections = select(cfg, index.shortlists, index.specs, curves)
    tied = select_pairs(cfg, index, curves)[0]
    assert tied["leaders"] == ["adamw", "lion"] and tied["optimizer"] == "adamw"
    index.selections = [d for d in index.selections if d.triple.optimizer != "lion"]
    unavailable = select_pairs(cfg, index, curves)[0]
    assert unavailable["optimizer"] is None and unavailable["methods"]["lion"]["reason"] == "missing_method"
    index.selections = select(cfg, index.shortlists, index.specs, dict.fromkeys(curves, []))
    failed = select_pairs(cfg, index, curves)
    assert all(r["status"] == "unavailable" and r["candidate_id"] is None for r in failed)
    index.completed = ["screen", "recheck", "confirm", "evaluate"]
    save_json(tmp_path / "index.json", dict(index=index, checksum=digest(index)))
    assert read_pairs(tmp_path, index) is None
    with pytest.raises(ValueError, match="Missing pretest"):
        freeze_pairs(tmp_path, cfg, index, curves)


@pytest.mark.parametrize("count,expected", [(5, (40, 292, 310, 600)), (50, (130, 382, 400, 1950))])
def test_search_costs_include_hypothetical_top3(count, expected):
    cfg = load_early_selection("configs/example_config.yaml")
    exp = cfg.experiment
    exp.search.candidates_per_triple = count
    exp.matrix.optimizers = ["adamw"]
    exp.scenarios = {"no_noise": exp.scenarios["no_noise"]}
    candidates = [candidate(str(i)) for i in range(count)]
    screen = plan_screen(cfg, candidates, factory)
    curves = {f.fit_id: curve(f.fit_id, [70] * 30) for f in screen}
    short = make_shortlists(cfg, screen, curves)
    jobs = plan_recheck(cfg, candidates, factory, short)
    curves.update({f.fit_id: curve(f.fit_id, [70] * 30) for f in jobs})
    for fid, rows in curves.items():
        curves[fid] = [replace(r, cumulative_s=0.1 * r.epoch) for r in rows]
    decisions = select(cfg, short, jobs, curves)
    tables = summarize(
        cfg, "p", candidates, screen + jobs, curves, [], short, decisions, [], [], [], ["screen", "recheck"]
    )
    row = tables["search_budget"][0]
    assert (
        tuple(row[f"hypothetical_{rule}_epochs"] for rule in ("top1", "top3_continue", "top3_restart", "full"))
        == expected
    )
    assert row["hypothetical_top1_s"] == pytest.approx(0.1 * expected[0])
    assert len(tables["search_costs"]) == 1 and tables["search_costs"][0]["actual_epochs"] == expected[-1]
    assert tables["pair_decisions"][0]["reason"] == "no_pretest_decision"
    assert tables["choices"][0]["any_full_leader_top1"]


def test_shared_grid_ranks_independently_for_each_pair_method_noise_and_horizon(tmp_path, expanded_series):
    from src.experiment.plan import prepare_candidates

    cfg = load_early_selection(expanded_series)
    exp = cfg.experiment
    exp.search.candidates_per_triple = 5
    exp.selection.early_percent = [50]
    for model in cfg.components.models.values():
        model.epochs = 2
    candidates = prepare_candidates(cfg, tmp_path)
    screen = plan_screen(cfg, candidates, factory)
    # Rotate the winning draw with each context and again at the full horizon.
    expected = {}
    curves = {}
    for spec in screen:
        t, q = spec.triple, spec.train_scenario
        first = (
            exp.matrix.datasets.index(t.dataset)
            + exp.matrix.models.index(t.model)
            + exp.matrix.optimizers.index(t.optimizer)
            + list(exp.scenarios).index(q)
        ) % 5
        row = spec.candidate.draw_index
        scores = []
        for horizon, draw in [(1, first), (2, (first + 1) % 5)]:
            if row == draw:
                expected[t, q, horizon] = spec.candidate.candidate_id
            scores.append(40 * horizon if row == draw else 10)
        curves[spec.fit_id] = curve(spec.fit_id, scores)
    shortlists = make_shortlists(cfg, screen, curves)
    assert len(shortlists) == len(expected) == 8 * 5 * 7 * 2
    assert {(s.triple, s.source_scenario, s.horizon): s.winner_id for s in shortlists} == expected
