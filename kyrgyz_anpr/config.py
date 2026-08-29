from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator


class DataConfig(BaseModel):
    root: str
    dataset_version: str = "local-v1"
    split: str | None = None

    model_config = ConfigDict(extra="forbid")


class ModelConfig(BaseModel):
    name: str
    pretrained: bool = True
    target_size: tuple[int, int] = (64, 288)
    double_line_target_size: tuple[int, int] = (64, 128)
    single_line_target_size: tuple[int, int] = (64, 288)
    plate_type_split: bool = True
    balance_plate_type_updates: bool = True
    hidden_size: int = 64

    model_config = ConfigDict(extra="forbid")

    @field_validator("target_size", "double_line_target_size", "single_line_target_size")
    @classmethod
    def validate_target_size(cls, value):
        if len(value) != 2 or any(int(size) <= 0 for size in value):
            raise ValueError("target_size must be a pair of positive integers")
        return tuple(int(size) for size in value)

    @field_validator("hidden_size")
    @classmethod
    def validate_hidden_size(cls, value):
        value = int(value)
        if value <= 0:
            raise ValueError("hidden_size must be positive")
        return value


class TrainingConfig(BaseModel):
    epochs: int = 10
    seed: int = 42
    batch_size: int = 32
    workers: int = 4
    freeze_backbone_epochs: int = 0

    model_config = ConfigDict(extra="forbid")

    @field_validator("epochs", "seed", "batch_size", "workers", "freeze_backbone_epochs")
    @classmethod
    def validate_ints(cls, value):
        value = int(value)
        if value < 0:
            raise ValueError("configuration values must be non-negative")
        return value

    @field_validator("batch_size", "workers")
    @classmethod
    def validate_positive(cls, value):
        value = int(value)
        if value <= 0:
            raise ValueError("batch_size and workers must be positive")
        return value


class OptimizerConfig(BaseModel):
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4

    model_config = ConfigDict(extra="forbid")

    @field_validator("learning_rate", "weight_decay")
    @classmethod
    def validate_positive_float(cls, value):
        value = float(value)
        if value < 0:
            raise ValueError("optimizer values must be non-negative")
        return value


class ExperimentConfig(BaseModel):
    mode: Literal["train", "eval"] = "train"
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    optimizer: OptimizerConfig

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_document(cls, document: dict[str, Any]):
        document = dict(document)
        if "data" not in document:
            document["data"] = {
                "root": document.get("data_root"),
                "dataset_version": document.get("dataset_version", "local-v1"),
                "split": document.get("data_split"),
            }
        if "model" not in document:
            document["model"] = {
                "name": document.get("model_name"),
                "pretrained": document.get("pretrained", True),
                "target_size": document.get("target_size", (64, 288)),
                "double_line_target_size": document.get("double_line_target_size", (64, 128)),
                "single_line_target_size": document.get("single_line_target_size", (64, 288)),
                "plate_type_split": document.get("plate_type_split", True),
                "balance_plate_type_updates": document.get("balance_plate_type_updates", True),
                "hidden_size": document.get("hidden_size", 64),
            }
        if "training" not in document:
            document["training"] = {
                "epochs": document.get("epochs", 10),
                "seed": document.get("seed", 42),
                "batch_size": document.get("batch_size", 32),
                "workers": document.get("workers", 4),
                "freeze_backbone_epochs": document.get("freeze_backbone_epochs", 0),
            }
        if "optimizer" not in document:
            document["optimizer"] = {
                "learning_rate": document.get("learning_rate", 3e-4),
                "weight_decay": document.get("weight_decay", 1e-4),
            }
        return cls.model_validate(document)

    def _flat_dict(self):
        return {
            "mode": self.mode,
            "data_root": self.data.root,
            "dataset_version": self.data.dataset_version,
            "data_split": self.data.split,
            "model_name": self.model.name,
            "pretrained": self.model.pretrained,
            "target_size": list(self.model.target_size),
            "double_line_target_size": list(self.model.double_line_target_size),
            "single_line_target_size": list(self.model.single_line_target_size),
            "plate_type_split": self.model.plate_type_split,
            "balance_plate_type_updates": self.model.balance_plate_type_updates,
            "hidden_size": self.model.hidden_size,
            "epochs": self.training.epochs,
            "seed": self.training.seed,
            "batch_size": self.training.batch_size,
            "workers": self.training.workers,
            "freeze_backbone_epochs": self.training.freeze_backbone_epochs,
            "learning_rate": self.optimizer.learning_rate,
            "weight_decay": self.optimizer.weight_decay,
        }

    def __iter__(self):
        return iter(self._flat_dict())

    def __len__(self):
        return len(self._flat_dict())

    def __getitem__(self, key):
        return self._flat_dict()[key]

    def keys(self):
        return self._flat_dict().keys()

    def items(self):
        return self._flat_dict().items()

    def values(self):
        return self._flat_dict().values()

    def get(self, key, default=None):
        return self._flat_dict().get(key, default)

    def __contains__(self, key):
        return key in self._flat_dict()

    @property
    def flattened(self):
        return self._flat_dict()


def load_experiment_config(path):
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open(encoding="utf-8") as config_file:
        document = yaml.safe_load(config_file) or {}

    if not isinstance(document, dict):
        raise ValueError("Configuration must contain a top-level mapping.")
    if "experiments" in document:
        raise ValueError(
            "A config file describes one experiment; remove the 'experiments' wrapper."
        )
    return ExperimentConfig.from_document(document)


def experiment_paths(path):
    experiment_dir = Path(path).resolve().parent
    return {
        "directory": experiment_dir,
        "latest_checkpoint": experiment_dir / "latest.pt",
        "best_checkpoint": experiment_dir / "best.pt",
        "tensorboard": experiment_dir / "tensorboard",
    }
