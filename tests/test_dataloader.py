import csv
import os

from PIL import Image

from kyrgyz_anpr.dataloader import DataLoader
from kyrgyz_anpr.dataset import ANPRDataset


def make_image(path, color=(10, 20, 30)):
    Image.new("RGB", (8, 8), color=color).save(path)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        writer.writerows(rows)


def test_dataloader_batches_samples(tmp_path):
    data_root = str(tmp_path)
    train_dir = os.path.join(data_root, "train")
    os.makedirs(train_dir)

    make_image(os.path.join(train_dir, "a.png"), color=(1, 2, 3))
    make_image(os.path.join(train_dir, "b.png"), color=(4, 5, 6))
    make_image(os.path.join(train_dir, "c.png"), color=(7, 8, 9))

    write_csv(
        os.path.join(data_root, "train.csv"),
        [("a.png", "AAA"), ("b.png", "BBB"), ("c.png", "CCC")],
    )

    dataset = ANPRDataset(data_root)
    loader = DataLoader(dataset, batch_size=2)

    assert len(loader) == 2

    batches = list(loader)
    assert len(batches) == 2

    first_batch = batches[0]
    assert first_batch["filename"] == ["a.png", "b.png"]
    assert first_batch["plate_number"] == ["AAA", "BBB"]
    assert len(first_batch["image"]) == 2
    assert isinstance(first_batch["image"][0], Image.Image)


def test_dataloader_uses_custom_collate_fn(tmp_path):
    data_root = str(tmp_path)
    train_dir = os.path.join(data_root, "train")
    os.makedirs(train_dir)

    make_image(os.path.join(train_dir, "x.png"), color=(1, 1, 1))
    make_image(os.path.join(train_dir, "y.png"), color=(2, 2, 2))

    write_csv(
        os.path.join(data_root, "train.csv"),
        [("x.png", "X1"), ("y.png", "Y2")],
    )

    dataset = ANPRDataset(data_root)
    loader = DataLoader(
        dataset,
        batch_size=2,
        collate_fn=lambda batch: {"sample_count": len(batch)},
    )

    batch = next(iter(loader))

    assert batch == {"sample_count": 2}
