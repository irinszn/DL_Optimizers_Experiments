# Comparison of Optimizers under Noisy Data Conditions

This project compares the **accuracy and robustness** of five optimizers under input noise — **SGD with Nesterov momentum**, **AdamW**, **LAMB**, **Lion** and **Muon + AdamW**. How early can validation results tell us which optimizer and hyperparameters will work best after training?

One experiment trains the models, selects settings using validation data and tests the selected checkpoints under clean, **Gaussian** and **Salt & Pepper** conditions. The [example configuration](configs/example_config.yaml) runs SimpleCNN on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) for 30 epochs. The same pipeline supports ResNet-18, CIFAR-100, SVHN and GTSRB.

[Supported optimizers](#supported-optimizers) · [Run locally or on a GPU server](#running) · [View results in MLflow](#viewing-results)

---

## Project Structure

```
DL_Optimizers_Experiments/
│
├── configs/
│   └── example_config.yaml       # Experiment settings and component definitions
│
├── src/
│   ├── config.py                 # Pydantic config schema and loader
│   ├── components.py             # Dataset, model and optimizer definitions
│   ├── registry.py               # Model, optimizer and noise registries
│   ├── types.py                  # Type aliases (registries, factories)
│   ├── utils.py                  # Reproducibility utilities, scenario parsing
│   ├── data/
│   │   ├── datasets.py           # Dataset sources and partitions
│   │   ├── cache.py              # Prepared images and integrity checks
│   │   ├── noises.py             # GaussianNoiseAdder, SaltAndPepperNoiseAdder
│   │   └── processing.py         # Dataset generation and DataLoaders
│   ├── models/
│   │   ├── simple_cnn.py         # SimpleCNN architecture
│   │   └── resnet18.py           # ResNet-18 for small images
│   ├── experiment/
│   │   ├── runner.py             # Experiment orchestration
│   │   ├── plan.py               # Hyperparameter grids and training plans
│   │   ├── selection.py          # Validation rankings and shortlists
│   │   ├── store.py              # Measurements, checkpoints and recovery
│   │   ├── tracking.py           # MLflow queue and retries
│   │   ├── robustness.py         # Cross-scenario robustness evaluation
│   │   ├── metrics.py            # Aggregation and summary tables
│   │   ├── mlflow_logger.py      # MLflow logging utilities
│   │   └── journal.py            # Training logs
│   └── training/
│       ├── optimizers.py         # Optimizer construction and parameter groups
│       ├── diagnostics.py        # Training steps and gradient measurements
│       ├── train.py              # Single epoch training loop
│       ├── evaluate.py           # Evaluation loop (Accuracy, Precision, Recall, F1)
│       ├── single_run.py         # Full training loop for one seed
│       └── tuner.py              # Reproducible hyperparameter sampling
│
├── scripts/analysis/             # Offline analysis of saved measurements
├── tests/
├── run.py                        # Entry point
└── pyproject.toml
```

---

## Experimental Methodology

### Data Preparation

The runner prepares missing data before training and saves noisy images as **PNG** files. All optimizers use the same images and data splits. The example uses seven conditions — clean images, Gaussian noise with standard deviations of 0.04, 0.08 and 0.10, and Salt & Pepper noise affecting 1%, 3% and 7% of pixels.

| Dataset | Training | Validation | Diagnostic panel | Test |
|---|---:|---:|---:|---:|
| CIFAR-10 | 45,000 | 4,744 | 256 | 10,000 |
| CIFAR-100 | 45,000 | 4,744 | 256 | 10,000 |
| SVHN | 65,931 | 7,070 | 256 | 26,032 |
| GTSRB | 34,019 | 3,900 | 1,290 | 12,630 |

The diagnostic panel measures how noise changes predictions and gradients. Only validation examples contribute to selection scores. The test set is reserved for the final evaluation.

### Hyperparameter Selection

The runner samples one grid per optimizer and reuses it across datasets, models, noise conditions and epoch budgets. Each run uses a constant learning rate per parameter group and trains for the full epoch budget. The saved validation curve lets us evaluate earlier decisions without retraining for each cutoff.

For the 30-epoch example, the cutoffs are epochs **2, 3, 6, 9, 15 and 30**. The score at each cutoff is the highest validation accuracy reached by that epoch. Ties go to the earliest epoch.

A single `run.py` command executes all four stages in order.

| Stage | What happens |
|---|---|
| `screen` | Rank settings by validation accuracy for each dataset, model, optimizer, noise level and epoch budget. |
| `recheck` | Repeat shortlisted settings with fresh seeds and select using mean validation accuracy. |
| `confirm` | Retrain selected settings with independent seeds and save the best validation checkpoints. |
| `evaluate` | Test those checkpoints across all noise conditions. |

Five optimizers × five settings × seven training conditions give **175 screening runs**. With `top_k: 5`, every eligible setting advances to rechecking. Three fresh seeds per setting give up to **525 recheck runs**.

### Robustness Evaluation

The experiment compares settings selected on clean data (`clean`) with settings selected separately for each training condition (`per_scenario`). For example, a model trained on Gaussian noise can use either the settings selected on clean images or those selected at that Gaussian noise level.

Each selected checkpoint is tested under all seven conditions. The **7 × 7 matrix** uses training conditions as rows and test conditions as columns. Its diagonal shows performance when training and test noise match.

### Statistical Reliability

The example uses three independent confirmation seeds. Optimizers share the same seeds within each stage. Each test records accuracy, macro-precision, macro-recall and macro-F1. The report summarizes accuracy and macro-F1 across repeats and shows how closely early rankings agree with the full training budget.

---

## Supported Optimizers

| Optimizer | YAML key | Implementation |
|---|---|---|
| SGD with Nesterov momentum | `sgd_nesterov` | `torch.optim.SGD` with `nesterov=True` |
| AdamW | `adamw` | `torch.optim.AdamW` |
| LAMB | `lamb` | `torch_optimizer.Lamb` |
| Lion | `lion` | [Lion update](src/training/optimizers.py) |
| Muon + AdamW | `muon_adamw` | [Muon](src/training/optimizers.py) updates hidden convolution weights. AdamW updates the remaining parameters. |

The [registry](src/registry.py) maps the YAML keys to implementations. Each optimizer has its own fixed parameters and sampling ranges in `components.optimizers`.

---

## Installation

The project uses [uv](https://github.com/astral-sh/uv) and Python 3.11 or later. Run the following commands on the machine that will train the models. Once the feature branch has been merged into `main`, omit `-b feat/early-selection-pilot`.

```bash
git clone -b feat/early-selection-pilot https://github.com/irinszn/DL_Optimizers_Experiments.git
cd DL_Optimizers_Experiments
uv sync --locked
```

---

## Configuration

[configs/example_config.yaml](configs/example_config.yaml) contains the experiment settings and all component definitions. The main settings in the example are shown below.

```yaml
experiment_name: example_early_selection
data:
  datasets: [cifar10]
  root: datasets
models:
  - name: simplecnn
    epochs: 30
training:
  batch_size: 128
  scheduler: constant
  num_runs: 3
optimizers: [sgd_nesterov, adamw, lamb, lion, muon_adamw]
search:
  n_trials: 5
  top_k: 5
  recheck_runs: 3
selection:
  early_percent: [5, 10, 20, 30, 50]
  parameter_source: [clean, per_scenario]
noise:
  clean: true
  gaussian: [0.04, 0.08, 0.10]
  salt_pepper: [0.01, 0.03, 0.07]
```

To customize the experiment, copy the complete file, including its `components` section. Set a new `experiment_name` for a fresh series. The runner validates the configuration at startup.

---

## Running

### Locally or on a GPU server

Use the same configuration and entry point on both machines. Run the commands from the repository root after [installation](#installation).

**Check the device and run a short smoke test.**

```bash
uv run python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
uv run python run.py --config configs/example_config.yaml --mode smoke
```

The runner selects CUDA automatically when available. Muon requires bfloat16 support on CUDA. If you expected a GPU and see `CPU`, check the server allocation and `nvidia-smi` before starting the pilot.

With the example configuration, the smoke check profiles all five optimizers on synthetic images and runs the four stages with AdamW for two epochs. It writes to `results/example_early_selection/synthetic/`. No configuration changes or cleanup are needed.

**Start the full CIFAR-10 pilot** when ready. The runner downloads missing data and records metrics locally by default. If you previously configured a remote MLflow server, run `unset MLFLOW_TRACKING_URI` first to use local storage.

To run in the current terminal, use the following command.

```bash
uv run python run.py --config configs/example_config.yaml
```

For a background run over SSH, use this command instead. Start only one training process per series.

```bash
nohup uv run python -u run.py --config configs/example_config.yaml >> pilot.log 2>&1 &
tail -f pilot.log
```

Press Ctrl+C to stop following the log. Training continues in the background after SSH disconnects. To [view MLflow](#viewing-results) during training, open a second terminal.

**Resume after interruption** by repeating the `nohup` command from the same directory once the previous process has stopped. Compatible completed runs are reused. An interrupted training run restarts from its first epoch. For a fresh series, change `experiment_name` in a copy of the example and use that name in the paths below.

**Build the report** after evaluation. The runner prints the analysis command for the completed plan in the terminal or at the end of `pilot.log`. If the series contains one plan, you can also use its directory.

```bash
uv run python -m scripts.analysis --results results/example_early_selection
```

The report uses saved measurements and can run on CPU without starting MLflow.

---

## Experiment Tracking

**MLflow** groups all training runs under one parent per experiment. The parent records stage progress. Each child records the optimizer settings, seed and metrics such as `train_loss`, `val_accuracy_pct` and `best_epoch`.

```text
example_early_selection
├── sgd_nesterov_no_noise_run_1 (screen, config 1)
├── adamw_no_noise_run_1 (screen, config 1)
└── ...
```

The same names appear in `experiment.log`. For example, `adamw_no_noise_run_2 (recheck, config 3)` is the second recheck of the third AdamW setting on clean images.

### Viewing results

Once the local database appears, start the MLflow UI from the project root on the training machine. Training records metrics even while the UI is closed.

```bash
uv run mlflow ui --host 127.0.0.1 --port 5056 --backend-store-uri sqlite:///results/example_early_selection/mlflow.db
```

For smoke results, use `sqlite:///results/example_early_selection/synthetic/mlflow.db` instead.

**On your Mac or other local machine**, replace `username@server_ip` with your SSH login and host. Skip this step if MLflow is running locally.

```bash
ssh -N -L 5056:127.0.0.1:5056 username@server_ip
```

Keep both terminals open and visit [MLflow](http://127.0.0.1:5056). Select `example_early_selection` and expand the parent run to inspect individual training curves.

To read the same runs programmatically on the training machine, use the local database path.

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///results/example_early_selection/mlflow.db")
runs = mlflow.search_runs(experiment_names=["example_early_selection"])
```

### Output files

Early selection writes to `results/<experiment_name>/`. Keep the entire directory for recovery.

| Path | Contents |
|------|----------|
| `experiment.log`, `logs/` | Progress across runs and detailed logs for each invocation |
| `mlflow.db`, `tracking.sqlite` | Local MLflow history and the queue for retrying pending events |
| `candidates/`, `plans/`, `data/` | Sampled settings, resolved configuration, seeds and data references |
| `fits/`, `tests/` | Training and test measurements in Parquet, with separate `.pt` checkpoints for confirmation runs |
| `exports/` | Tables and plots generated by offline analysis |

Start with `leaderboard.csv` for test scores, `matrix_summary.csv` for robustness across noise conditions and `rank_curves.svg` for early ranking agreement. These files are in the export directory printed by the analysis command.

---

## Reproducibility

- The split seed is fixed at 42. Every optimizer sees the same partitions.
- Screening, rechecking and confirmation use separate seed sequences. The resolved plan records the actual seeds, settings, device and software versions.
- The runner saves each optimizer's sampled grid in `candidates/` and verifies it on resume.
- If MLflow is temporarily unavailable, pending events remain in `tracking.sqlite`. Repeat the experiment command with the same tracking destination to retry delivery.
