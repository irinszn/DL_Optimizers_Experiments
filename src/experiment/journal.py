"""Readable series log and one detailed log per invocation, linked from the plan."""
import logging
import re
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from src.config import Experiment
from src.types import FitSpec

logger = logging.getLogger(__name__)


def training_run_name(spec: FitSpec, experiment: Experiment | None = None) -> str:
    """Keep the coursework naming convention and distinguish selection stages and settings."""
    base = f"{spec.triple.optimizer}_{spec.train_scenario}"
    setting = f"{spec.phase}, config {spec.candidate.draw_index + 1}"
    seeds = getattr(experiment.seeds, spec.phase, ()) if experiment else ()
    if experiment is None or spec.seed not in seeds:
        return f"{base}_seed_{spec.seed} ({setting})"
    number = seeds.index(spec.seed) + 1
    if len(experiment.matrix.datasets) > 1 or len(experiment.matrix.models) > 1:
        setting += f", {spec.triple.dataset}, {spec.triple.model}"
    return f"{base}_run_{number} ({setting})"


def percent(value: float | None) -> str:
    return f"{value:.2f}%" if value is not None else "N/A"


def redact(message: str) -> str:
    message = re.sub(r"(?i)\b(?!sqlite:///)[\w+.-]+://[^\s'\"]+", "[URI]", message)
    message = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [hidden]", message)
    return re.sub(
        r"""(?ix)([\w.-]*(?:token|password|passwd|secret|api[_-]?key|authorization)[\w.-]*["']?\s*[:=]\s*)
            ("[^"]*"|'[^']*'|[^\s,}]+)""",
        r"\1[hidden]",
        message,
    )


class SafeLog(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = redact(record.getMessage()), ()
        if hasattr(record, "details"):
            record.details = redact(record.details)
        record.exc_info = record.exc_text = None
        return True


@contextmanager
def journal(root: Path, series: str, config: Path) -> Iterator[Path]:
    path = root / "logs" / f"{uuid4().hex}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = logging.getLogger()
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    with ExitStack() as stack:
        for destination, mode, suffix in ((root / "experiment.log", "a", ""), (path, "x", "%(details)s")):
            handler = logging.FileHandler(destination, mode=mode, encoding="utf-8")
            stack.callback(handler.close)
            handler.setFormatter(logging.Formatter(fmt + suffix, datefmt, defaults={"details": ""}))
            parent.addHandler(handler)
            stack.callback(parent.removeHandler, handler)
        stack.callback(parent.setLevel, parent.level)
        parent.setLevel(min(parent.level, logging.INFO))
        safeguard = SafeLog()
        for output in parent.handlers:
            output.addFilter(safeguard)
            stack.callback(output.removeFilter, safeguard)
        logger.info("=" * 80)
        logger.info("Experiment: %s", series, extra={"details": f" | invocation={path.stem}"})
        logger.info("Config: %s", config)
        logger.info("Log: %s", root / "experiment.log")
        try:
            yield path
        except BaseException as exc:
            logger.error("Experiment stopped (%s)", type(exc).__name__)
            raise
