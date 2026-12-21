from dataclasses import asdict, replace

import pytest

from src.experiment.store import Attempt, fit_inputs, load_accepted_fit
from src.types import Candidate, EpochRow, FitResult, FitSpec, Triple
from src.utils import digest


def test_attempt_publication(tmp_path):
    t = Triple("synthetic", "simplecnn", "adamw")
    c = Candidate(t, "l", 0, "id", 1, "{}", "{}", "hash")
    f = FitSpec("fit", "screen", t, c, "q", "split", "data", 42, 2, 2, {}, {}, {})
    assert fit_inputs(f) == fit_inputs(replace(f, requested_horizons=(1,)))
    assert digest(fit_inputs(f)) != digest(fit_inputs(replace(f, seed=43)))
    interrupted = Attempt(tmp_path, f)
    assert load_accepted_fit(tmp_path, f) is None
    sink = Attempt(tmp_path, f)
    assert sink.attempt_id != interrupted.attempt_id
    result = FitResult("fit", sink.attempt_id, "diverged", 1, 2, "NaN", {}, {})
    with pytest.raises(ValueError):
        sink.finish(result)
    sink.write("epochs", [asdict(EpochRow("fit", sink.attempt_id, 1, 2, 1.0, 2, 0, 1.0, 0.0, 0.1, "completed"))])
    sink.finish(result)
    assert load_accepted_fit(tmp_path, f)[0] == result
    replacement = Attempt(tmp_path, f)
    replacement.finish(FitResult("fit", replacement.attempt_id, "diverged", 0, 1, "NaN", {}, {}))
    assert load_accepted_fit(tmp_path, f)[0].attempt_id == replacement.attempt_id
    assert load_accepted_fit(tmp_path, f, attempt_id=sink.attempt_id)[0] == result
    assert load_accepted_fit(tmp_path, f, attempt_id=interrupted.attempt_id) is None
    with pytest.raises(ValueError, match="Input mismatch"):
        load_accepted_fit(tmp_path, replace(f, seed=3))


def test_bounded_probe_writer(tmp_path):
    import pyarrow.parquet as pq

    t = Triple("synthetic", "simplecnn", "adamw")
    c = Candidate(t, "l", 0, "id", 1, "{}", "{}", "hash")
    f = FitSpec("fit", "confirm", t, c, "q", "split", "data", 42, 2, 2, {}, {}, {})
    sink = Attempt(tmp_path, f)
    sink.write("probes", [dict(cosine=None, reason="small_norm")] * 512)
    assert not sink.rows["probes"]
    sink.write("probes", [dict(cosine=1.0, reason=None)])
    sink.finish(FitResult("fit", sink.attempt_id, "diverged", 0, 1, "NaN", {}, {}))
    data = pq.ParquetFile(sink.final / "probes.parquet").read()
    assert len(data) == 513 and data["cosine"][-1].as_py() == 1


def test_measurement_schema_requires_search_timings(tmp_path):
    t = Triple("synthetic", "simplecnn", "adamw")
    c = Candidate(t, "l", 0, "id", 1, "{}", "{}", "hash")
    f = FitSpec("fit", "screen", t, c, "q", "split", "data", 42, 2, 2, {}, {"measurement_schema": 2}, {})
    sink = Attempt(tmp_path, f)
    result = FitResult("fit", sink.attempt_id, "diverged", 0, 1, "NaN", {}, {})
    with pytest.raises(ValueError, match="timings"):
        sink.finish(result)


def test_legacy_measurements_only_include_verified_files(tmp_path):
    from src.experiment.store import measurement_coverage, write_table

    t = Triple("synthetic", "simplecnn", "adamw")
    c = Candidate(t, "l", 0, "id", 1, "{}", "{}", "hash")
    f = FitSpec("fit", "confirm", t, c, "q", "split", "data", 42, 2, 2, {}, {}, {})
    sink = Attempt(tmp_path, f)
    result = FitResult("fit", sink.attempt_id, "diverged", 0, 1, "NaN", {}, {})
    sink.finish(result)
    coverage = measurement_coverage(tmp_path, f, result)
    assert coverage["measurement_status"] == "legacy_unverified"
    assert coverage["probes_rows"] == coverage["timings_rows"] == 0
    write_table(sink.final / "probes.parquet", [{"cosine": 0.5}])
    with pytest.raises(ValueError, match="probes"):
        load_accepted_fit(tmp_path, f)


def test_mixed_class_counts_survive_resume_and_batched_export(tmp_path):
    import csv
    import json
    from array import array

    import pyarrow.parquet as pq

    from src.experiment.store import write_table
    from src.utils import canonical

    triple = Triple("synthetic", "simplecnn", "adamw")
    candidate = Candidate(triple, "list", 0, "id", 1, "{}", "{}", "hash")
    spec = FitSpec("fit", "screen", triple, candidate, "q", "split", "data", 42, 1, 2, {}, {}, {})
    sink = Attempt(tmp_path, spec)
    counts = [70_000] + [0] * 9999
    epoch = EpochRow(
        "fit",
        sink.attempt_id,
        1,
        70_000,
        1.0,
        3,
        3,
        1.0,
        100.0,
        0.1,
        "completed",
        train_confusion=counts,
        val_confusion=[3] + [0] * 9999,
    )
    sink.write("epochs", [asdict(epoch)])
    sink.finish(FitResult("fit", sink.attempt_id, "completed", 1, None, None, {}, {}))
    (restored,) = load_accepted_fit(tmp_path, spec)[1]
    assert canonical(restored) == canonical(epoch)
    assert isinstance(restored.val_confusion, array)
    assert restored.val_confusion.itemsize == 2

    rows = [dict(train_confusion=[1, 2, 3, 4], score=None)] * 512
    rows.append(dict(train_confusion=restored.train_confusion, score=1.5))
    path = tmp_path / "epochs.parquet"
    write_table(path, rows, csv=True)
    data = pq.ParquetFile(path)
    assert data.num_row_groups == 2
    assert data.read()["train_confusion"][-1].as_py() == counts
    with path.with_suffix(".csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == 513 and float(saved[-1]["score"]) == 1.5
    assert json.loads(saved[-1]["train_confusion"]) == counts
