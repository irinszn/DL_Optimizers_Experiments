import copy
import logging
from typing import Literal

import torch.nn as nn

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Tracks best model state and triggers early stopping when patience runs out."""

    def __init__(
        self, patience: int, metric: str = "accuracy", *, snapshot: Literal["device", "cpu", "none"] = "device"
    ) -> None:
        self.snapshot = snapshot
        self.patience = patience
        self.metric = metric
        self.epochs_without_improvement = 0
        self.best_val_accuracy: float = -1.0
        self.best_epoch: int = 0
        self.best_model_state: dict | None = None
        self.best_val_metrics: dict[str, float] = {}
        self.stopped_epoch: int = -1

    def step(self, val_metrics: dict[str, float], model: nn.Module, epoch: int) -> bool:
        """
        Updates internal state based on current epoch results.

        Args:
            val_metrics: Validation metrics for the current epoch.
            model: Current model. The snapshot policy controls where to keep its best weights.
            epoch: Current epoch index (0-based).

        Returns:
            True if training should stop, False otherwise.
        """
        current_accuracy = val_metrics.get(self.metric, 0.0)

        if current_accuracy > self.best_val_accuracy:
            self.best_val_accuracy = current_accuracy
            self.best_epoch = epoch + 1
            if self.snapshot == "device":
                self.best_model_state = copy.deepcopy(model.state_dict())
            elif self.snapshot == "cpu":
                self.best_model_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            self.best_val_metrics = val_metrics
            self.epochs_without_improvement = 0
            return False

        self.epochs_without_improvement += 1
        if self.patience > 0 and self.epochs_without_improvement >= self.patience:
            self.stopped_epoch = epoch + 1
            logger.info("Early stopping at epoch %d (no improvement for %d epochs)", epoch + 1, self.patience)
            return True

        return False
