from torch import nn


def hidden_conv_names(model: nn.Module) -> list[str]:
    """Ordered trainable filters shared by Muon grouping and diagnostics."""
    stem = getattr(model, "input_conv", None)
    if not isinstance(stem, nn.Conv2d):
        return []
    return [
        f"{name}.weight"
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d) and module is not stem and module.weight.requires_grad
    ]
