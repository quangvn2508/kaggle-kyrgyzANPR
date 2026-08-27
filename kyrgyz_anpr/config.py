from pathlib import Path

import yaml


def load_experiment_config(path, experiment):
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open(encoding="utf-8") as config_file:
        document = yaml.safe_load(config_file) or {}

    experiments = document.get("experiments", {})
    if experiment not in experiments:
        available = ", ".join(sorted(experiments)) or "none"
        raise ValueError(f"Unknown experiment '{experiment}'. Available: {available}")

    selected = experiments[experiment]
    if not isinstance(selected, dict):
        raise ValueError(f"Experiment '{experiment}' must be a mapping.")
    return {"experiment": experiment, **selected}
