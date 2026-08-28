import logging
import os
import random
import re
from collections import defaultdict

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Subset, WeightedRandomSampler
from torchvision import transforms

from .charset import KG_TOKEN, VOCAB, encode

logger = logging.getLogger(__name__)

DATASET_SCHEMA = {
    "columns": ["path", "label"],
    "directory_layout": "data_root/train/<relative_image_path>",
    "label_format": "uppercase, normalized license-plate text",
    "supported_characters": VOCAB,
}

PLATE_LABEL_PATTERN = re.compile(
    r"^(?P<region>[0-9]{2})?<KG>(?P<suffix>[0-9A-Z]{4,7})$",
    re.IGNORECASE,
)


def normalize_plate_label(plate_number: str) -> str:
    """Canonicalize plate labels for the model's expected vocabulary.

    Rules:
    - trim leading/trailing whitespace
    - uppercase all characters
    - preserve the ``<KG>`` marker as one semantic token
    - drop whitespace and punctuation unsupported by the OCR vocabulary
    - keep only the digits and uppercase letters defined in ``kyrgyz_anpr.charset``
    """
    if plate_number is None:
        return ""

    normalized = plate_number.strip().upper().replace("<KG>", "\x00")
    normalized = "".join(ch for ch in normalized if ch in VOCAB or ch == "\x00")
    normalized = normalized.replace("\x00", KG_TOKEN)
    return normalized


def is_valid_plate_label(plate_number: str) -> bool:
    """Return whether a raw label follows the challenge plate format."""
    if plate_number is None:
        return False
    return PLATE_LABEL_PATTERN.fullmatch(str(plate_number).strip()) is not None


def validate_dataset(data_root, csv_path=None, max_label_length=32):
    """Validate a dataset root and return a structured report."""
    data_root = os.fspath(data_root)
    csv_path = os.fspath(csv_path) if csv_path else os.path.join(data_root, "train.csv")
    issues = _empty_validation_issues()

    if not os.path.exists(csv_path):
        issues["missing_csv"].append(f"CSV not found: {csv_path}")
        return _dataset_validation_result(issues)

    df = _load_dataset_dataframe(csv_path, issues)
    if df is None:
        return _dataset_validation_result(issues)

    _collect_missing_columns(df, issues)
    rows, path_counts, sample_counts = _scan_dataset_rows(df, data_root, issues, max_label_length)
    _collect_duplicate_records(path_counts, sample_counts, issues)

    return _dataset_validation_result(issues, rows)


def _empty_validation_issues():
    return {
        "missing_csv": [],
        "missing_columns": [],
        "malformed_rows": [],
        "missing_images": [],
        "unreadable_images": [],
        "empty_labels": [],
        "unsupported_characters": [],
        "duplicate_paths": [],
        "duplicate_samples": [],
        "label_too_long": [],
        "invalid_label_format": [],
    }


def _load_dataset_dataframe(csv_path, issues):
    try:
        return pd.read_csv(csv_path, dtype=str, keep_default_na=False, header=0)
    except Exception as exc:  # pragma: no cover - exercised by real CSV errors
        issues["malformed_rows"].append(str(exc))
        return None


def _collect_missing_columns(df, issues):
    missing_columns = [column for column in ("path", "label") if column not in df.columns]
    if missing_columns:
        issues["missing_columns"].extend(missing_columns)


def _scan_dataset_rows(df, data_root, issues, max_label_length):
    rows = []
    path_counts = defaultdict(int)
    sample_counts = defaultdict(int)

    for row_index, row in df.iterrows():
        path, label = _row_to_path_and_label(row, row_index)
        if path is None:
            issues["malformed_rows"].append(f"row_{row_index + 2}: invalid row")
            continue
        if not path:
            issues["malformed_rows"].append(f"row_{row_index + 2}: empty path")
            continue

        path_counts[path] += 1
        raw_label = (label or "").strip()
        normalized_label = normalize_plate_label(raw_label)
        sample_counts[(path, normalized_label)] += 1

        _record_label_issues(issues, row_index, path, raw_label)
        if not is_valid_plate_label(raw_label):
            issues["invalid_label_format"].append(
                f"row_{row_index + 2}: {path} -> {raw_label!r}"
            )
        if len(normalized_label) > max_label_length:
            issues["label_too_long"].append(f"row_{row_index + 2}: {path} ({len(normalized_label)})")

        image_path = _dataset_image_path(data_root, path)
        if image_path is None:
            issues["missing_images"].append(f"row_{row_index + 2}: {path}")
            continue
        if not _is_valid_image(image_path):
            issues["unreadable_images"].append(f"row_{row_index + 2}: {path}")
            continue

        rows.append({"path": path, "label": normalized_label})

    return rows, path_counts, sample_counts


def _collect_duplicate_records(path_counts, sample_counts, issues):
    for path, count in path_counts.items():
        if count > 1:
            issues["duplicate_paths"].append(path)

    for (path, label), count in sample_counts.items():
        if count > 1:
            issues["duplicate_samples"].append(f"{path} -> {label}")


def _dataset_validation_result(issues, rows=None):
    issues_map = {key: sorted(value) for key, value in issues.items()}
    return {
        "has_errors": any(value for value in issues_map.values()),
        "issues": sorted(k for k, v in issues_map.items() if v),
        "rows": rows or [],
    }


def _row_to_path_and_label(row, row_index):
    try:
        path = str(row.get("path", "") or "").strip()
        label = str(row.get("label", "") or "").strip()
    except Exception:  # pragma: no cover - row conversion errors are rare
        return None, None
    return path, label


def _record_label_issues(issues, row_index, path, raw_label):
    if not raw_label:
        issues["empty_labels"].append(f"row_{row_index + 2}: {path}")
        return

    unsupported = sorted({ch for ch in raw_label.upper().replace("<KG>", "KG") if ch not in VOCAB and not ch.isspace()})
    if unsupported:
        issues["unsupported_characters"].append(
            f"row_{row_index + 2}: {path} -> {raw_label!r} (unsupported={''.join(unsupported)})"
        )


def _dataset_image_path(data_root, path):
    image_path = os.path.join(data_root, "train", path)
    if os.path.exists(image_path):
        return image_path
    fallback = os.path.join(data_root, path)
    if os.path.exists(fallback):
        return fallback
    return None


def _is_valid_image(image_path):
    try:
        with Image.open(image_path) as image:
            image.verify()
    except (FileNotFoundError, OSError, UnidentifiedImageError, ValueError):
        return False
    return True


def _partition_indices(items, ratios, seed):
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    total = len(shuffled)
    if total == 0:
        return {"train": [], "val": [], "test": []}

    val_count = round(total * ratios["val"])
    test_count = round(total * ratios["test"])
    train_count = total - val_count - test_count

    if train_count < 0:
        train_count = 0
        val_count = max(0, total - test_count)
    if val_count + test_count > total:
        excess = val_count + test_count - total
        val_count = max(0, val_count - excess)

    train = shuffled[:train_count]
    val = shuffled[train_count:train_count + val_count]
    test = shuffled[train_count + val_count:train_count + val_count + test_count]
    if len(train) + len(val) + len(test) < total:
        remaining = shuffled[len(train) + len(val) + len(test):]
        test.extend(remaining)

    return {"train": train, "val": val, "test": test}


def generate_split_manifest(data_root, seed=42, val_ratio=0.2, test_ratio=0.2, group_by=None):
    """Generate deterministic train/validation/test assignments.

    If a stable grouping column is present, rows are shuffled by group to avoid
    leakage across related examples. Otherwise, samples are shuffled at the row
    level.
    """
    csv_path = os.path.join(data_root, "train.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, header=0)
    required_columns = ["path", "label"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset CSV missing required columns: {missing}")

    rows = []
    for _, row in df.iterrows():
        path = str(row.get("path", "") or "").strip()
        label = normalize_plate_label(row.get("label", ""))
        if not path or not label:
            continue
        rows.append({"path": path, "label": label, "group": row.get(group_by, "") if group_by else ""})

    if not rows:
        return {"train": [], "val": [], "test": []}

    if group_by and group_by in df.columns:
        groups = defaultdict(list)
        for row in rows:
            groups[row["group"]].append(row)
        partitions = []
        for items in groups.values():
            partitions.extend(_partition_indices(items, {"val": val_ratio, "test": test_ratio}, seed))
        train = []
        val = []
        test = []
        for partition in partitions:
            train.extend(partition["train"])
            val.extend(partition["val"])
            test.extend(partition["test"])
        return {"train": train, "val": val, "test": test}

    return _partition_indices(rows, {"val": val_ratio, "test": test_ratio}, seed)


def license_plate_collate_fn(batch):
    images = []
    sequences = []

    for image, seq in batch:
        images.append(image)
        sequences.append(seq)

    images = torch.stack(images, dim=0)

    return images, sequences


def classify_plate_type(ratio, target_ratio=1.8, tolerance=0.15):
    """Classify a plate by its aspect ratio into double-line or single-line families."""
    ratio = float(ratio)
    if ratio <= 0:
        raise ValueError(f"Aspect ratio must be positive, got {ratio!r}")
    return "double_line" if abs(ratio - target_ratio) <= tolerance else "single_line"


def split_dataset_by_plate_type(dataset, target_ratio=1.8, tolerance=0.15):
    """Split a dataset into double-line and single-line subsets by aspect ratio."""
    base_dataset = dataset.dataset if isinstance(dataset, Subset) else dataset
    selected_indices = dataset.indices if isinstance(dataset, Subset) else range(len(dataset))
    grouped = {"double_line": [], "single_line": []}
    for index in selected_indices:
        ratio = base_dataset.aspect_ratios[index]
        plate_type = classify_plate_type(ratio, target_ratio=target_ratio, tolerance=tolerance)
        grouped[plate_type].append(index)

    return {
        plate_type: Subset(base_dataset, indices)
        for plate_type, indices in grouped.items()
        if indices
    }


def aspect_ratio_sampler(
    dataset,
    target_ratio=1.8,
    tolerance=0.15,
    target_weight=3.0,
):
    """Build a replacement sampler that oversamples a ratio band.

    Supports both ``ANPRDataset`` and ``random_split`` subsets of it.
    """
    if tolerance < 0 or target_weight < 1:
        raise ValueError("tolerance must be non-negative and target_weight >= 1")

    base_dataset = dataset.dataset if isinstance(dataset, Subset) else dataset
    selected_indices = dataset.indices if isinstance(dataset, Subset) else range(len(dataset))
    weights = []
    for index in selected_indices:
        ratio = base_dataset.aspect_ratios[index]
        selected = abs(ratio - target_ratio) <= tolerance
        weights.append(target_weight if selected else 1.0)

    if not weights:
        raise ValueError("Cannot create an aspect-ratio sampler for an empty dataset")
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def _preprocess_license_plate(plate_number, strict=False) -> torch.Tensor:
    """Preprocess license plate number to a canonical format."""
    if strict and not is_valid_plate_label(plate_number):
        raise ValueError(
            "Invalid license plate label. Expected optional DD, <KG>, and "
            "4-7 uppercase alphanumeric characters: "
            f"{plate_number!r}"
        )
    normalized = normalize_plate_label(plate_number)
    encoded = encode(normalized)
    return torch.tensor(encoded, dtype=torch.long)

class ANPRDataset:
    """Dataset that loads images and license plate numbers and enforces a
    configured target size across the pipeline.

    `target_size` is expected as a tuple `(height, width)`. If provided the
    dataset will resize every image to that exact size before applying the
    torchvision transforms.
    """

    def __init__(self, data_root, mode="train", transform=None,
                 target_size=None, resample=Image.BILINEAR, strict_labels=False):
        self.data_root = data_root
        self.mode = mode
        self.transform = transform
        self.image_conversion = transforms.ToTensor()
        # target_size is (height, width) to match downstream model conventions
        self.target_size = target_size
        self.resample = resample
        self.strict_labels = strict_labels

        csv_path = os.path.join(data_root, "train.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"No train.csv file found in {data_root}")
        self.csv_path = csv_path

        self.items = []  # list of (filename, plate_number)
        self.aspect_ratios = []

        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, header=0)
        path_col = "path"
        label_col = "label"
        for _, row in df.iterrows():
            filename = (row[path_col] or "").strip()
            plate_number = (row[label_col] or "").strip()
            plate_number = _preprocess_license_plate(plate_number, strict=strict_labels)
            if filename:
                self.items.append((filename, plate_number))
                image_path = os.path.join(self.data_root, self.mode, filename)
                if not os.path.exists(image_path):
                    image_path = os.path.join(self.data_root, filename)
                with Image.open(image_path) as image:
                    width, height = image.size
                self.aspect_ratios.append(width / height)

    def _apply_resize(self, image):
        """Resize image to the configured `target_size` (height, width).

        Returns the original image if `target_size` is None.
        """
        if self.target_size is None:
            return image

        h, w = self.target_size
        target = (w, h)  # PIL expects (width, height)
        return image.resize(target, resample=self.resample)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        filename, plate_number = self.items[idx]

        img_path = os.path.join(self.data_root, self.mode, filename)
        if not os.path.exists(img_path):
            img_path = os.path.join(self.data_root, filename)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {filename} (tried {img_path})")

        img = Image.open(img_path).convert("RGB")
        img = self._apply_resize(img)

        if self.transform:
            img = self.transform(img)
        img = self.image_conversion(img)
        return img, plate_number
