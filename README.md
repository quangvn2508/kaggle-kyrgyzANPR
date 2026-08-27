# kyrgyz-anpr

Simple ANPR dataset utilities.

## Installation (PEP 621 / pyproject)

Install the project with UV:

```bash
uv sync --extra tests --extra dev
```

This creates the environment and installs the runtime dependencies, including
PyTorch and torchvision, plus the test and development tools.

## Dataset schema and layout

The dataset loader expects a single CSV at the data root named `train.csv` and
it reads the required columns `path` and `label`.

Directory layout:

```text
data_root/
├── train.csv
├── train/
│   ├── img1.png
│   └── img2.png
└── ...
```

`path` is the image path relative to `data_root/train/` and `label` is the
license-plate text for that image. The loader accepts both a file under
`data_root/train/` and a file placed directly under `data_root/` as a fallback.

Label normalization rules:

- trim whitespace around the label
- convert the label to uppercase
- replace the `"<KG>"` marker with `"KG"`
- remove unsupported punctuation and whitespace
- keep only characters from the OCR vocabulary in `kyrgyz_anpr/charset.py`

The supported characters are:

```text
0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ
```

This means labels are stored in a canonical form without separators or
unsupported punctuation, for example `"<kg>ab-12"` becomes `"KGAB12"`.

Example CSV (header):

```csv
path,label
img1.png,01A234
```

Each dataset sample is a tuple `(image, plate_number)`, where `image` is a
`torch.Tensor` with shape `(channels, height, width)` and `plate_number` is a
1D `torch.Tensor` of encoded character IDs. Use
`license_plate_collate_fn` to batch samples with variable-length labels.

## Notes

- This project now uses `pyproject.toml` (PEP 621) for packaging metadata.
- Run the tests with `uv run pytest`.
- Run linting with `uv run ruff check .`.

## Training artifacts and inference

Each experiment uses one self-contained YAML file. Copy the template into a
dedicated experiment directory, edit it, then pass that file to training.

```bash
mkdir -p experiments/my_experiment
cp config.example.yaml experiments/my_experiment/config.yaml
# Edit experiments/my_experiment/config.yaml
uv run python -m kyrgyz_anpr.train \
	--config experiments/my_experiment/config.yaml
```

The configuration file contains the dataset, model, optimization, checkpoint,
and logging settings for that experiment. Edit the file before starting; the
training CLI accepts only the config path plus runtime-only options such as
`--resume` and `--checkpoint`.

Training checkpoints contain model configuration, vocabulary, preprocessing,
seed, dataset version, Git commit, runtime, optimizer, scheduler, and metrics
metadata. Keep promoted checkpoints under an immutable release name such as
`artifacts/models/kyrgyz-anpr-<version>.pt`; generated `checkpoints/`, `runs/`,
and `artifacts/` directories are ignored by Git.

Enable local TensorBoard logging with the tracking extra and `log_dir` in the
training API:

```bash
uv sync --extra tracking
tensorboard --logdir runs
```

Run inference on one or more images:

```bash
uv run python -m kyrgyz_anpr.inference \
	--checkpoint artifacts/models/kyrgyz-anpr-v1.pt \
	--image plate.jpg another-plate.png
```

Export a checkpoint to TorchScript and benchmark the production inference path:

```bash
uv run python -m kyrgyz_anpr.export --checkpoint model.pt --output model.ts
uv run python -m kyrgyz_anpr.benchmark --checkpoint model.pt --image plate.jpg
```

The same inference CLI can run in a container after building the image:

```bash
docker build -t kyrgyz-anpr .
docker run --rm -v "$PWD:/data" kyrgyz-anpr \
	--checkpoint /data/model.pt --image /data/plate.jpg
```
