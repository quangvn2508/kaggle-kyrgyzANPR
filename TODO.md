# ML Pipeline TODO

This repository currently contains a dataset loader, image augmentation, an OCR model, and a partial CTC training loop. It is not yet a complete, reproducible machine learning pipeline.

## P0: Make the current project runnable

- [x] Fix the missing `kyrgyz_anpr.dataloader` import in `kyrgyz_anpr/__init__.py`, or remove the export until the module exists.
- [x] Fix the charset import in `kyrgyz_anpr/dataset.py` to use the local package module (`.charset`).
- [x] Resolve the dataset API mismatch:
  - Current implementation returns `(image_tensor, encoded_target)`.
  - Existing tests and README expect a dictionary containing a PIL image, filename, and text label.
  - Choose one contract, update the implementation/tests/documentation consistently, and preserve the training collate function.
- [x] Declare all runtime imports explicitly in `pyproject.toml`, especially `torch` and `torchvision`.
- [x] Install and run the development toolchain through UV, including Ruff.
- [x] Make `uv run pytest` pass before adding new pipeline behavior. Verified with 9 passing tests.

## P1: Establish reliable data preparation

- [ ] Define and document the dataset schema, directory layout, label normalization rules, and supported characters.
- [ ] Add a dataset validation command that checks:
  - Required CSV columns and malformed rows.
  - Missing, unreadable, or corrupt images.
  - Empty labels and labels containing unsupported characters.
  - Duplicate image paths and duplicate samples.
  - Labels longer than the model's available CTC sequence length.
- [ ] Add deterministic train/validation/test split generation.
- [ ] Prevent leakage by supporting grouping by vehicle, source, capture session, or another stable identity when available.
- [ ] Write split manifests containing dataset version, paths, labels, and split assignments.
- [ ] Add dataset statistics: sample counts, image dimensions, label lengths, and character frequencies.
- [ ] Add dataset versioning or immutable manifest storage.

## P1: Make the OCR model and training loop correct

- [ ] Derive the class count from the vocabulary instead of hardcoding `37`.
- [ ] Decide whether punctuation such as `-` is valid and update `charset.py`, validation, tests, and documentation consistently.
- [ ] Review the OCR sequence construction in `kyrgyz_anpr/model.py`; use image width as the CTC time axis and aggregate the feature-map height rather than flattening height and width together.
- [ ] Add the correct normalization for pretrained backbones.
- [ ] Review augmentations for license-plate validity; horizontal flipping should normally be removed.
- [ ] Add a real training entry point with CLI/configuration for:
  - Dataset paths and split manifests.
  - Model and backbone.
  - Image size, batch size, workers, epochs, and seed.
  - Optimizer, learning rate, weight decay, scheduler, and augmentation.
- [ ] Add deterministic seeding and record the execution environment.
- [ ] Add checkpoint saving, best-checkpoint selection, and resume support.
- [ ] Add learning-rate scheduling, early stopping, mixed precision where supported, and gradient clipping.
- [ ] Handle empty datasets and empty loaders with clear errors.
- [ ] Add a small end-to-end training smoke test using synthetic data.

## P1: Implement meaningful evaluation

- [ ] Implement CTC decoding with blank removal and repeated-character collapsing.
- [ ] Add greedy decoding first; consider beam search later if accuracy requires it.
- [ ] Add metrics for:
  - CTC/validation loss.
  - Character accuracy.
  - Character error rate.
  - Exact full-plate accuracy.
  - Accuracy grouped by label length and relevant plate categories.
- [ ] Add an untouched test-set evaluation command.
- [ ] Save predictions, targets, confidences, and error examples for analysis.
- [ ] Add regression tests for encoding, decoding, repeated characters, blanks, and invalid labels.

## P2: Add experiment tracking and artifacts

- [x] Log configuration, losses, metrics, learning rate, seed, Git commit, dataset manifest/version, and hardware.
- [x] Choose an experiment tracker such as TensorBoard, MLflow, or Weights & Biases.
- [x] Save checkpoints with model configuration, vocabulary, preprocessing, and metric metadata.
- [x] Keep a clear artifact layout and exclude generated artifacts from Git.
- [x] Add model promotion or registry conventions for the selected production checkpoint.

## P2: Add inference and deployment

- [x] Create an inference CLI that uses exactly the same preprocessing as training.
- [x] Support single-image and batch inference.
- [x] Return plate text, per-character confidence, overall confidence, and model/version metadata.
- [x] Add a prediction API if the model will be consumed as a service.
- [x] Add model export/serialization and verify load-and-predict behavior in a clean environment.
- [x] Add Docker or equivalent deployment configuration if required.
- [x] Benchmark latency, throughput, memory use, and CPU/GPU behavior.

## Definition of done

A first complete milestone is a reproducible command that:

1. Validates a versioned dataset manifest.
2. Creates or consumes deterministic train/validation/test splits.
3. Trains the OCR model from a documented configuration.
4. Saves and resumes checkpoints, including the best checkpoint.
5. Decodes CTC output and reports exact plate accuracy plus character-level metrics.
6. Runs inference on new images using shared preprocessing.
7. Records the dataset version, configuration, code version, and model artifact metadata.
8. Passes tests and linting in a clean UV environment.
