"""Build temporary experiment inputs from the published example."""

from pathlib import Path

import yaml

EXAMPLE = Path(__file__).resolve().parents[1] / "configs/example_config.yaml"


def write_series(directory: Path, *, expanded: bool = False) -> Path:
    """Exercise the two-file layout without relying on private experiment files."""
    settings = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    catalog = settings.pop("components")
    settings["experiment_name"] = "cifar10_simplecnn"
    if expanded:
        settings["experiment_name"] = "optimizer_matrix"
        settings["data"]["datasets"] = ["cifar10", "cifar100", "svhn", "gtsrb"]
        settings["models"].append({"name": "resnet18", "epochs": 100})
        settings["search"]["n_trials"] = 50
        settings["training"]["num_runs"] = 30
    directory.mkdir(parents=True, exist_ok=True)
    series = directory / "experiment.yaml"
    series.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    (directory / "components.yaml").write_text(yaml.safe_dump(catalog, sort_keys=False), encoding="utf-8")
    return series
