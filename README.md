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
- preserve the `"<KG>"` marker as one semantic OCR token
- remove unsupported punctuation and whitespace
- keep only characters from the OCR vocabulary in `kyrgyz_anpr/charset.py`

The supported characters are:

```text
0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ
```

The model vocabulary treats `<KG>` as one token, so `"<kg>ab-12"` becomes
`"<KG>AB12"` internally. The submission formatter preserves the token as
`<KG>`.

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

The configuration file contains the dataset, model, and optimization settings
for that experiment. Checkpoints and TensorBoard logs are derived from the
config location, so the experiment directory contains the complete run:

Supported backbones are `resnet18`, `resnet50`, and
`vit_tiny_patch16_224`.

```text
experiments/my_experiment/
├── config.yaml
├── best.pt
├── latest.pt
└── tensorboard/
```

Training automatically oversamples suspected double-line images near aspect
ratio `1.8`. The sampler uses a `0.15` tolerance and gives matching images
`3x` sampling weight while keeping validation sampling unchanged.

Training starts from epoch 0 each time the command is run. Checkpoints are still
saved for the latest and best runs, but the training loop does not resume from a
previous checkpoint.

Training checkpoints contain model configuration, vocabulary, preprocessing,
seed, dataset version, Git commit, runtime, optimizer, scheduler, and metrics
metadata. Generated experiment checkpoints and TensorBoard logs are ignored by
Git.

Enable local TensorBoard logging with the tracking extra:

```bash
uv sync --extra tracking
tensorboard --logdir experiments/my_experiment/tensorboard
```

Run inference on one or more images:

```bash
uv run python -m kyrgyz_anpr.inference \
	--checkpoint experiments/my_experiment/best.pt \
	--image plate.jpg another-plate.png
```

Generate a `path,label` CSV for every image in a test directory:

```bash
uv run python -m kyrgyz_anpr.run \
	--checkpoint experiments/my_experiment/best.pt \
	--test-dir test \
	--output test_predictions.csv
```

Image paths are written relative to the current directory, and labels use the
same decoded character format as the inference API.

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
