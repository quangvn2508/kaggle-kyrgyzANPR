import csv
import os

from PIL import Image

from kyrgyz_anpr.augmentation import VisionAugmentation
from kyrgyz_anpr.dataset import ANPRDataset
from kyrgyz_anpr.model import get_model_template


def make_image(path, size=(10, 10), color=(255, 0, 0)):
    img = Image.new("RGB", size, color)
    img.save(path)


def test_dataset_loads_image_and_text(tmp_path):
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
        writer.writerow([img_name, "Hello world"])

    ds = ANPRDataset(data_root)
    assert len(ds) == 1
    item = ds[0]
    assert item["filename"] == img_name
    assert isinstance(item["image"], Image.Image)
    assert item["plate_number"] == "Hello world"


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
        writer.writerow([img_name, "ABC-123"])

    ds = ANPRDataset(data_root, transform=VisionAugmentation())

    item = ds[0]
    assert isinstance(item["image"], Image.Image)
    assert item["image"].size == (8, 8)
    assert item["plate_number"] == "ABC-123"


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

    assert ds[0]["image"].size == (288, 64)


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
    assert ds[0]["plate_number"] == "123"
