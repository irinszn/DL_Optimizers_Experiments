import argparse
import logging
import shlex
from pathlib import Path

import torch

from src.config import load_config, uses_stages
from src.data.processing import generate_noisy_datasets, prepare_cifar10
from src.experiment.robustness import run_comparative_robustness_evaluation
from src.experiment.runner import ExperimentRunner, run_early_selection
from src.registry import MODEL_REGISTRY, NOISE_REGISTRY, OPTIMIZER_REGISTRY
from src.utils import setup_logging

logger = logging.getLogger(__name__)


def run_generate(config_path: str) -> None:
    config = load_config(config_path)

    if config.data.dataset_name == "CIFAR10":
        prepare_cifar10(target_path=config.data.clean_data_path)

    generate_noisy_datasets(
        source_path=config.data.clean_data_path,
        target_root_path=config.data.preprocessed_root_path,
        noise_scenarios=config.grid_search.noise_scenarios,
        noise_registry=NOISE_REGISTRY,
        folder_template=config.data.scenario_folder_template,
        image_size=config.data.image_size,
    )


def run_experiments(config_path: str) -> None:
    runner = ExperimentRunner(
        config_path=config_path,
        model_registry=MODEL_REGISTRY,
        optimizer_registry=OPTIMIZER_REGISTRY,
    )
    runner.run()


def run_robustness(config_path: str) -> None:
    run_comparative_robustness_evaluation(
        config_path=config_path,
        optimizer_registry=OPTIMIZER_REGISTRY,
    )


def main() -> None:
    """Runs the requested operation with the configuration supplied by the user."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path("configs/base_config.yaml"), help="Path to config file")
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "experiments", "robustness", "generate", "smoke"],
        help="Early selection: omit for a full experiment, or use smoke. Coursework: all, generate, experiments, robustness.",
    )
    args = parser.parse_args()
    try:
        if uses_stages(args.config):
            setup_logging(log_file=None)
            if args.mode not in ("all", "experiments", "smoke"):
                parser.error("Use --config for an experiment or add --mode smoke")
            logger.info("Starting early selection with config %s (mode=%s)", args.config, args.mode)
            if args.mode == "smoke":
                torch.set_num_threads(1)
            output = run_early_selection(args.config, mode="smoke" if args.mode == "smoke" else "experiments")
            logger.info("Output %s", output)
            logger.info("python -m scripts.analysis --results %s", shlex.quote(str(output)))
            return
        if args.mode == "smoke":
            parser.error("Smoke requires an early selection configuration")
    except KeyboardInterrupt:
        logger.warning("Interrupted config=%s mode=%s", args.config, args.mode)
        raise
    except Exception as exc:
        # A third-party exception can include a tracking URI with credentials.
        logger.error("Run failed config=%s mode=%s error=%s", args.config, args.mode, type(exc).__name__)
        from src.experiment.journal import redact

        parser.error(redact(str(exc)) if isinstance(exc, (ValueError, OSError, RuntimeError)) else type(exc).__name__)
    setup_logging()
    if args.mode in ("all", "generate"):
        run_generate(str(args.config))
    if args.mode in ("all", "experiments"):
        run_experiments(str(args.config))
    if args.mode in ("all", "robustness"):
        run_robustness(str(args.config))


if __name__ == "__main__":
    main()
