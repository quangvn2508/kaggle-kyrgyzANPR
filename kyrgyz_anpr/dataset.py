import logging
import os

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from .charset import VOCAB, encode

logger = logging.getLogger(__name__)

DATASET_SCHEMA = {
    "columns": ["path", "label"],
    "directory_layout": "data_root/train/<relative_image_path>",
    "label_format": "uppercase, normalized license-plate text",
    "supported_characters": VOCAB,
}


def normalize_plate_label(plate_number: str) -> str:
    """Canonicalize plate labels for the model's expected vocabulary.

    Rules:
    - trim leading/trailing whitespace
    - uppercase all characters
    - replace the ``<KG>`` marker with ``KG``
    - drop whitespace and punctuation unsupported by the OCR vocabulary
    - keep only the digits and uppercase letters defined in ``kyrgyz_anpr.charset``
    """
    if plate_number is None:
        return ""

    normalized = plate_number.strip().upper().replace("<KG>", "KG")
    normalized = "".join(ch for ch in normalized if ch in VOCAB)
    return normalized


def license_plate_collate_fn(batch):
    images = []
    sequences = []

    for image, seq in batch:
        images.append(image)
        sequences.append(seq)

    images = torch.stack(images, dim=0)

    return images, sequences


def _preprocess_license_plate(plate_number) -> torch.Tensor:
    """Preprocess license plate number to a canonical format."""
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
                 target_size=None, resample=Image.BILINEAR):
        self.data_root = data_root
        self.mode = mode
        self.transform = transform
        self.image_conversion = transforms.ToTensor()
        # target_size is (height, width) to match downstream model conventions
        self.target_size = target_size
        self.resample = resample

        csv_path = os.path.join(data_root, "train.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"No train.csv file found in {data_root}")
        self.csv_path = csv_path

        self.items = []  # list of (filename, plate_number)

        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, header=0)
        path_col = "path"
        label_col = "label"
        for _, row in df.iterrows():
            filename = (row[path_col] or "").strip()
            plate_number = (row[label_col] or "").strip()
            plate_number = _preprocess_license_plate(plate_number)
            if filename:
                self.items.append((filename, plate_number))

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
