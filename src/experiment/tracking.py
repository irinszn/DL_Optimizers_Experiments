"""One disk-backed queue per series. Only its sender thread touches the MLflow client."""

import csv
import json
import logging
import os
import shlex
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
from filelock import FileLock, Timeout
from mlflow.entities import Metric, Param, RunTag

from src.utils import canonical, digest

logger = logging.getLogger(__name__)


class Conflict(Exception):
    """The remote result disagrees with a durable local event."""


class MLflowQueue:
    """Append before sending. A crash in state 'sending' requires history reconciliation."""

    def __init__(self, root: Path, series: str, *, smoke: bool):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.series = series
        uri = None if smoke else os.getenv("MLFLOW_TRACKING_URI")
        self.uri = uri or "sqlite:///" + (self.root / "mlflow.db").as_posix()
        self.target = digest([series, uri or "local"])
        self.path = self.root / "tracking.sqlite"
        if not uri:
            logger.info("Local MLflow: mlflow ui --backend-store-uri %s", shlex.quote(self.uri))
        self.db = self.connect()
        self.db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, target TEXT, owner TEXT, event TEXT, timestamp INTEGER,
                payload TEXT, state TEXT DEFAULT 'pending', UNIQUE(target, owner, event)
            );
            CREATE INDEX IF NOT EXISTS waiting ON events(target,id) WHERE state != 'sent';
            CREATE INDEX IF NOT EXISTS test_events ON events(target,event) WHERE event GLOB 'test/*';
            CREATE TABLE IF NOT EXISTS runs (
                target TEXT, owner TEXT, run_id TEXT, recovered INTEGER, PRIMARY KEY(target,owner)
            );
            """
        )
        self.wake = threading.Event()
        self.closing = threading.Event()
        self.thread = threading.Thread(target=self._send, daemon=True, name="mlflow-sender")
        self.error: Exception | None = None

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def known(self, owner: str, event: str) -> bool:
        query = "SELECT 1 FROM events WHERE target=? AND owner=? AND event=?"
        return self.db.execute(query, (self.target, owner, event)).fetchone() is not None

    def has_evaluation(self, eid: str) -> bool:
        query = "SELECT 1 FROM events WHERE target=? AND event GLOB 'test/*' AND event=?"
        return self.db.execute(query, (self.target, "test/" + eid)).fetchone() is not None

    def put(self, owner: str, event: str, *, notify: bool = True, **data: Any) -> None:
        if self.error:
            raise RuntimeError(f"Local tracking queue failure: {self.path}") from self.error
        with self.db:
            row = self.db.execute(
                "INSERT OR IGNORE INTO events(target,owner,event,timestamp,payload) VALUES(?,?,?,?,?)",
                (self.target, owner, event, time.time_ns() // 1_000_000, canonical(data)),
            )
        if row.rowcount and notify:
            self.wake.set()

    def pending(self, db: sqlite3.Connection) -> int:
        count, oldest, size = db.execute(
            "SELECT count(*), min(timestamp), sum(length(payload)) FROM events WHERE target=? AND state != 'sent'",
            (self.target,),
        ).fetchone()
        if count:
            logger.warning(
                "MLflow tracking_pending: %d events, oldest %.1fs, %d bytes queued, %d bytes free. Queue %s",
                count,
                time.time() - oldest / 1000,
                size,
                shutil.disk_usage(self.root).free,
                self.path,
            )
        return int(count)

    def close(self) -> None:
        self.closing.set()
        self.wake.set()
        self.thread.join(timeout=None if self.uri.startswith("sqlite:") else 10)
        try:
            if self.error:
                raise RuntimeError(f"Local tracking queue failure: {self.path}") from self.error
            if not self.pending(self.db):
                logger.info("MLflow synchronized")
        finally:
            self.db.close()

    def _send(self) -> None:
        try:
            with FileLock(str(self.path) + ".lock", timeout=5), closing(self.connect()) as db:
                self._drain(db)
        except Timeout:
            logger.warning("MLflow sender already running for %s", self.path)
        except Exception as error:
            self.error = error

    def _drain(self, db: sqlite3.Connection) -> None:
        client = None
        delay = 1
        while True:
            # Keep reports behind all preceding attempts. Retry ambiguous events individually.
            self.wake.clear()
            batch = db.execute(
                "SELECT * FROM events WHERE target=? AND state != 'sent' AND state != 'conflict' ORDER BY id LIMIT 16",
                (self.target,),
            ).fetchall()
            if not batch:
                if self.closing.is_set():
                    return
                self.wake.wait(2)
                continue
            for i, row in enumerate(batch[1:], 1):
                if row["owner"] != batch[0]["owner"] or row["state"] == "sending" or batch[0]["state"] == "sending":
                    batch = batch[:i]
                    break
            with db:
                db.executemany("UPDATE events SET state='sending' WHERE id=?", [(r["id"],) for r in batch])
            try:
                if client is None:
                    client = mlflow.MlflowClient(tracking_uri=self.uri)
                    experiment = client.get_experiment_by_name(self.series)
                    if experiment:
                        exp_id = experiment.experiment_id
                    else:
                        location = (self.root / "artifacts").as_uri() if self.uri.startswith("sqlite:") else None
                        exp_id = client.create_experiment(self.series, artifact_location=location)
                self._publish(db, client, exp_id, batch)
                state = "sent"
                delay = 1
            except Conflict:
                logger.error("MLflow history conflict for %s. Check queue %s", batch[0]["owner"], self.path)
                state = "conflict"
            except sqlite3.Error:
                raise
            except Exception as error:
                # The remote URI or exception message can contain credentials.
                client = None
                logger.warning("MLflow unavailable (%s). Retrying in %ds", type(error).__name__, delay)
                self.pending(db)
                if self.closing.wait(delay):
                    return
                delay = min(60, delay * 2)
                continue
            with db:
                db.executemany("UPDATE events SET state=? WHERE id=?", [(state, r["id"]) for r in batch])

    def _run(
        self, db: sqlite3.Connection, client: mlflow.MlflowClient, exp_id: str, first: sqlite3.Row
    ) -> tuple[str, bool]:
        owner = first["owner"]
        query = "SELECT run_id,recovered FROM runs WHERE target=? AND owner=?"
        known = db.execute(query, (self.target, owner)).fetchone()
        if known:
            return known[0], bool(known[1])

        key = digest([self.series, owner])
        matches = client.search_runs([exp_id], filter_string=f"tags.selection_key = '{key}'", max_results=2)
        if len(matches) > 1:
            raise Conflict()
        if matches:
            run = matches[0]
        else:
            data = json.loads(first["payload"])
            tags = {"selection_key": key, **data.get("tags", {})}
            if owner != "series":
                tags["mlflow.parentRunId"] = db.execute(query, (self.target, "series")).fetchone()[0]
            run = client.create_run(exp_id, run_name=data["name"], tags=tags, start_time=first["timestamp"])
        rid = run.info.run_id
        with db:
            db.execute("INSERT INTO runs VALUES(?,?,?,?)", (self.target, owner, rid, int(bool(matches))))
        return rid, bool(matches)

    def _publish(
        self, db: sqlite3.Connection, client: mlflow.MlflowClient, exp_id: str, batch: list[sqlite3.Row]
    ) -> None:
        run_id, recovered = self._run(db, client, exp_id, batch[0])
        metrics: list[Metric] = []
        params: list[Param] = []
        tags: dict[str, str] = {}
        ended = None
        for row in batch:
            data = json.loads(row["payload"])
            tags.update(data.get("tags", {}))
            params.extend(Param(k, str(v)) for k, v in data.get("params", {}).items())
            step = data.get("step", 0)
            for name, value in data.get("metrics", {}).items():
                if row["state"] == "sending" or recovered:
                    old = [p for p in client.get_metric_history(run_id, name) if p.step == step]
                    if old:
                        if len(old) != 1 or old[0].value != value:
                            raise Conflict()
                        continue
                metrics.append(Metric(name, float(value), row["timestamp"], step))
            if "artifacts" in data:
                directory = self.root / data["artifacts"]
                for name in data["files"]:
                    client.log_artifact(run_id, str(directory / name), artifact_path=data["artifacts"])
                if (directory / "runs.csv").is_file():
                    # The immutable local report has no tracking destination. Add a
                    # destination-specific index beside it only in the parent's artifacts.
                    with TemporaryDirectory() as temp, (directory / "runs.csv").open(encoding="utf-8") as runs:
                        links = Path(temp) / "run_links.csv"
                        with links.open("w", encoding="utf-8", newline="") as stream:
                            writer = csv.writer(stream)
                            writer.writerow(["fit_id", "attempt_id", "run_id"])
                            for item in csv.DictReader(runs):
                                owner = f"{item['fit_id']}/{item['attempt_id']}"
                                link = db.execute(
                                    "SELECT run_id FROM runs WHERE target=? AND owner=?", (self.target, owner)
                                ).fetchone()
                                writer.writerow([item["fit_id"], item["attempt_id"], link[0] if link else ""])
                        client.log_artifact(run_id, str(links), artifact_path=data["artifacts"])
            if data.get("status"):
                ended = (data["status"], row["timestamp"])

        # Keep well below the server's 1,000 entity and 1 MB limits, including tag/parameter bytes.
        entries = [RunTag(k, str(v)) for k, v in tags.items()]
        packet: dict[str, list[Any]] = {"metrics": [], "params": [], "tags": []}
        size = 0
        for values, field in ((metrics, "metrics"), (params, "params"), (entries, "tags")):
            limit = 500 if field == "metrics" else 80
            for value in values:
                n = len(json.dumps(dict(value)).encode()) + 8
                if len(packet[field]) >= limit or size + n > 450_000:
                    client.log_batch(run_id, synchronous=True, **packet)
                    packet = {"metrics": [], "params": [], "tags": []}
                    size = 0
                packet[field].append(value)
                size += n
        if size:
            client.log_batch(run_id, synchronous=True, **packet)
        if ended:
            client.set_terminated(run_id, status=ended[0], end_time=ended[1])
