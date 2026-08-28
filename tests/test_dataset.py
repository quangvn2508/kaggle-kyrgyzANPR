import csv
import os

import torch
from PIL import Image

from kyrgyz_anpr.augmentation import VisionAugmentation
from kyrgyz_anpr.charset import VOCAB
from kyrgyz_anpr.dataset import (
    ANPRDataset,
    generate_split_manifest,
    is_valid_plate_label,
    normalize_plate_label,
    split_dataset_by_plate_type,
    validate_dataset,
)


def make_image(path, size=(10, 10), color=(255, 0, 0)):
    img = Image.new("RGB", size, color)
    img.save(path)


def test_dataset_loads_image_and_encoded_text(tmp_path):
    data_root = str(tmp_path)
    train_dir = os.path.join(data_root, "train")
    os.makedirs(train_dir)

    img_name = "img1.png"
    img_path = os.path.join(train_dir, img_name)
    make_image(img_path)

    csv_path = os.path.join(data_root, "train.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerow([img_name, "ABC123"])

    ds = ANPRDataset(data_root)
    assert len(ds) == 1
    image, plate_number = ds[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 10, 10)
    assert plate_number.tolist() == [11, 12, 13, 2, 3, 4]


def test_dataset_supports_augmentation_transform(tmp_path):
    data_root = str(tmp_path)
    train_dir = os.path.join(data_root, "train")
    os.makedirs(train_dir)

    img_name = "img3.png"
    make_image(os.path.join(train_dir, img_name), size=(8, 8), color=(100, 150, 200))

    with open(os.path.join(data_root, "train.csv"), "w",
            newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerow([img_name, "ABC123"])

    ds = ANPRDataset(data_root, transform=VisionAugmentation())

    image, plate_number = ds[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 8, 8)
    assert plate_number.tolist() == [11, 12, 13, 2, 3, 4]


def test_dataset_resizes_when_patch_size_configured(tmp_path):
    data_root = str(tmp_path)
    train_dir = os.path.join(data_root, "train")
    os.makedirs(train_dir)

    img_name = "img_resize.png"
    make_image(os.path.join(train_dir, img_name), size=(62, 287), color=(1, 2, 3))

    with open(os.path.join(data_root, "train.csv"), "w",
              newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerow([img_name, "X"])

    ds = ANPRDataset(data_root, target_size=(64, 288))

    assert ds[0][0].shape == (3, 64, 288)


def test_dataset_handles_header(tmp_path):
    data_root = str(tmp_path)
    os.makedirs(os.path.join(data_root, "train"))

    img_name = "img2.png"
    make_image(os.path.join(data_root, "train", img_name))

    csv_path = os.path.join(data_root, "train.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerow([img_name, "123"])

    ds = ANPRDataset(data_root)
    assert len(ds) == 1
    assert ds[0][1].tolist() == [2, 3, 4]


def test_normalize_plate_label_uses_canonical_dataset_schema():
    assert normalize_plate_label("  <kg>ab-12  ") == "<KG>AB12"
    assert VOCAB == "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def test_plate_label_format_allows_optional_region_prefix():
    assert is_valid_plate_label("01<KG>203ABS")
    assert is_valid_plate_label("<KG>B3470C")
    assert not is_valid_plate_label("1<KG>203ABS")
    assert not is_valid_plate_label("01<KG>20A")


def test_split_dataset_by_plate_type_keeps_subset_structure(tmp_path):
    data_root = tmp_path
    train_dir = data_root / "train"
    train_dir.mkdir()

    rows = [
        ("double_a.png", (18, 10)),
        ("double_b.png", (19, 10)),
        ("wide.png", (48, 10)),
    ]
    for filename, size in rows:
        make_image(train_dir / filename, size=size)
    (data_root / "train.csv").write_text(
        "path,label\n" + "\n".join(f"{filename},AB12" for filename, _ in rows) + "\n",
        encoding="utf-8",
    )

    full_dataset = ANPRDataset(data_root)
    grouped = split_dataset_by_plate_type(full_dataset, target_ratio=1.8, tolerance=0.1)

    assert set(grouped) == {"double_line", "single_line"}
    assert len(grouped["double_line"]) == 2
    assert len(grouped["single_line"]) == 1


def test_validate_dataset_detects_bad_rows_and_duplicates(tmp_path):
    data_root = tmp_path
    train_dir = data_root / "train"
    train_dir.mkdir()

    good = train_dir / "good.png"
    good.write_bytes(b"fakeimage")
    (train_dir / "dup.png").write_bytes(b"fakeimage")

    csv_path = data_root / "train.csv"
    csv_path.write_text(
        "path,label\n"
        "good.png,ABC123\n"
        "dup.png,ABC123\n"
        "missing.png,XYZ999\n"
        "bad.png,AB!C\n"
        "empty.png,\n"
        "dup.png,ABC123\n",
        encoding="utf-8",
    )

    result = validate_dataset(str(data_root), max_label_length=10)
    assert result["has_errors"] is True
    assert "duplicate_samples" in result["issues"]
    assert "unsupported_characters" in result["issues"]
    assert "empty_labels" in result["issues"]
    assert "missing_images" in result["issues"]


def test_generate_split_manifest_is_deterministic(tmp_path):
    data_root = tmp_path
    train_dir = data_root / "train"
    train_dir.mkdir()

    for name in ["a.png", "b.png", "c.png", "d.png"]:
        (train_dir / name).write_bytes(b"fakeimage")

    csv_path = data_root / "train.csv"
    csv_path.write_text(
        "path,label\n"
        "a.png,AB12\n"
        "b.png,CD34\n"
        "c.png,EF56\n"
        "d.png,GH78\n",
        encoding="utf-8",
    )

    manifest = generate_split_manifest(str(data_root), seed=7, val_ratio=0.25, test_ratio=0.25)
    assert set(manifest.keys()) == {"train", "val", "test"}
    assert sum(len(v) for v in manifest.values()) == 4
    assert manifest["train"] != manifest["val"]
    assert manifest["train"] != manifest["test"]
