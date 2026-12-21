"""Reusable component descriptions. No model or optimizer is instantiated here."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Seed = Annotated[int, Field(ge=0, lt=2**32)]
Name = Annotated[str, Field(min_length=1, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]


class Normalization(Schema):
    mean: list[float]
    std: list[Annotated[float, Field(gt=0)]]


class Dataset(Schema):
    raw_directory: Name = "cifar-10"
    trusted_manifest: Annotated[str, Field(min_length=1)] | None = None
    classes: PositiveInt
    image_size: PositiveInt
    input_channels: PositiveInt
    train_size: PositiveInt
    val_size: PositiveInt
    panel_size: PositiveInt
    test_size: PositiveInt
    data_source: Literal["png_v1_checked"]
    directory_template: str
    normalization: Normalization
    augmentations: list[str] = Field(max_length=0)

    @model_validator(mode="after")
    def check_shape(self) -> "Dataset":
        if len(self.normalization.mean) != self.input_channels or len(self.normalization.std) != self.input_channels:
            raise ValueError("normalization must match input_channels")
        if any(c in self.directory_template for c in "/\\") or set(
            self.directory_template.replace("{scenario_name}", "")
        ) & {"{", "}"}:
            raise ValueError("directory_template must name one folder")
        if self.directory_template.count("{scenario_name}") != 1:
            raise ValueError("directory_template requires one {scenario_name}")
        return self


class Model(Schema):
    implementation: Name = "SimpleCNN"
    epochs: Annotated[int, Field(gt=1)]


class Groups(Schema):
    muon: Literal["hidden_convs"] | Annotated[list[Name], Field(min_length=1)]
    adamw: Literal["complement"]


class MuonSettings(Schema):
    momentum: Annotated[float, Field(gt=0, lt=1)]
    nesterov: bool
    ns_steps: PositiveInt


Beta = Annotated[float, Field(ge=0, lt=1)]


class AuxiliarySettings(Schema):
    betas: list[Beta] = Field(min_length=2, max_length=2)
    eps: Annotated[float, Field(gt=0)]
    amsgrad: bool


class Fixed(Schema):
    nesterov: bool | None = None
    dampening: float | None = None
    eps: Annotated[float, Field(gt=0)] | None = None
    amsgrad: bool | None = None
    clamp_value: Annotated[float, Field(gt=0)] | None = None
    adam: bool | None = None
    debias: bool | None = None
    muon: MuonSettings | None = None
    adamw: AuxiliarySettings | None = None


# Required arguments belong to the implementation. Bounds belong to components.yaml.
_ADAPTIVE = {"lr", "beta1", "beta2", "weight_decay"}
_HYBRID = "single_device_muon_conv_plus_torch_adamw"
_ARGUMENTS: dict[str, tuple[set[str], set[str]]] = {
    "torch.optim.SGD": ({"lr", "momentum", "weight_decay"}, {"nesterov", "dampening"}),
    "torch.optim.AdamW": (_ADAPTIVE, {"eps", "amsgrad"}),
    "torch_optimizer.Lamb": (_ADAPTIVE, {"eps", "clamp_value", "adam", "debias"}),
    "lion_google_reference": (_ADAPTIVE, set()),
    _HYBRID: ({"muon_lr", "adamw_lr", "muon_weight_decay", "adamw_weight_decay"}, {"muon", "adamw"}),
}


class Optimizer(Schema):
    seed: Seed
    implementation: str
    fixed: Fixed
    groups: Groups | None = None
    draw_order: list[Name]
    space: dict[Name, list[str | float]]

    @model_validator(mode="after")
    def check_arguments(self) -> "Optimizer":
        if self.implementation not in _ARGUMENTS:
            raise ValueError(f"unknown implementation {self.implementation}")
        sampled, fixed = _ARGUMENTS[self.implementation]
        if set(self.space) != sampled:
            raise ValueError(f"space must define {sorted(sampled)}")
        if set(self.draw_order) != sampled or len(self.draw_order) != len(sampled):
            raise ValueError("draw_order must contain each space key exactly once")
        if self.fixed.model_fields_set != fixed or set(self.fixed.model_dump(exclude_none=True)) != fixed:
            raise ValueError(f"fixed must define {sorted(fixed)}")
        if self.implementation == "torch.optim.SGD" and (not self.fixed.nesterov or self.fixed.dampening != 0):
            raise ValueError("SGD + Nesterov requires nesterov=true and dampening=0")
        if (self.implementation == _HYBRID) != (self.groups is not None):
            raise ValueError("groups must be specified only for Muon + AdamW")
        if self.groups and isinstance(self.groups.muon, list) and len(self.groups.muon) != len(set(self.groups.muon)):
            raise ValueError("duplicate groups.muon weights")
        for key, spec in self.space.items():
            if len(spec) != 3 or spec[0] not in ("uniform", "pow10_uniform"):
                raise ValueError(f"space.{key} requires [distribution, low, high]")
            dist, lo, hi = spec
            if not isinstance(lo, float) or not isinstance(hi, float) or lo >= hi:
                raise ValueError(f"space.{key} requires numeric low < high")
            lower, upper = lo, hi
            if dist == "pow10_uniform":
                if lo < -323 or hi > 308:
                    raise ValueError(f"space.{key} overflows or underflows")
                lower, upper = 10.0**lo, 10.0**hi
            if lower < 0 or (lower == 0 and (key.endswith("lr") or key == "momentum")):
                raise ValueError(f"space.{key} has invalid lower bound")
            if key in {"beta1", "beta2"} and upper >= 1:
                raise ValueError(f"space.{key} must stay below 1")
        return self


class Components(Schema):
    datasets: dict[Name, Dataset]
    models: dict[Name, Model]
    optimizers: dict[Name, Optimizer]

    @classmethod
    def from_catalog(cls, catalog: dict, epochs: dict[str, int]) -> "Components":
        """Resolve active model horizons and the original, order-independent Optuna streams."""
        models = catalog.get("models")
        if not isinstance(models, dict):
            raise ValueError("components.models must be a mapping")
        missing = epochs.keys() - models.keys()
        if missing:
            raise ValueError(f"matrix.models: {sorted(missing)} missing in components.models")
        for name, recipe in models.items():
            if not isinstance(recipe, dict) or set(recipe) != {"implementation"}:
                raise ValueError(
                    f"components.models.{name} requires implementation only. Set epochs in experiment.yaml"
                )
        catalog["models"] = {name: dict(models[name], epochs=total) for name, total in epochs.items()}
        seeds = {"sgd_nesterov": 711, "adamw": 712, "lamb": 713, "lion": 714, "muon_adamw": 715}
        methods = catalog.get("optimizers")
        if isinstance(methods, dict):
            for name, method in methods.items():
                if isinstance(method, dict):
                    if "seed" in method:
                        raise ValueError(f"components.optimizers.{name}.seed is assigned automatically")
                    if name in seeds:
                        method["seed"] = seeds[name]
        return cls.model_validate(catalog)
