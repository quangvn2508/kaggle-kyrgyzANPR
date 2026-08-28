from pathlib import Path

import yaml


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
    return document


def experiment_paths(path):
    experiment_dir = Path(path).resolve().parent
    return {
        "directory": experiment_dir,
        "latest_checkpoint": experiment_dir / "latest.pt",
        "best_checkpoint": experiment_dir / "best.pt",
        "tensorboard": experiment_dir / "tensorboard",
    }
