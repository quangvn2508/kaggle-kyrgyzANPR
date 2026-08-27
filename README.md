# kyrgyz-anpr

Simple ANPR dataset utilities.

## Installation (PEP 621 / pyproject)

Install the project with UV:

```bash
uv sync --extra tests --extra dev
```

This creates the environment and installs the runtime dependencies, including
PyTorch and torchvision, plus the test and development tools.

## Usage

The dataset loader reads `train.csv` from the data root and expects each row to
contain `path,label`, where `label` is the license plate number. Images are
expected to be under `train/` by default.

Example CSV (header):

```
path,label
img1.png,01A-234
```

Here, `label` is the license plate number for that image. Labels may contain
digits and uppercase letters from the vocabulary in `kyrgyz_anpr/charset.py`.

Each dataset sample is a tuple `(image, plate_number)`, where `image` is a
`torch.Tensor` with shape `(channels, height, width)` and `plate_number` is a
1D `torch.Tensor` of encoded character IDs. Use
`license_plate_collate_fn` to batch samples with variable-length labels.

## Notes

- This project now uses `pyproject.toml` (PEP 621) for packaging metadata.
- Run the tests with `uv run pytest`.
- Run linting with `uv run ruff check .`.
