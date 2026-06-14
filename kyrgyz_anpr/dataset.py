import logging
import os

import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)


def _round_to_patch_size(size, patch_size):
    """Round each dimension to the nearest multiple of patch_size."""
    if patch_size <= 0:
        raise ValueError("patch_size must be a positive integer")

    rounded = []
    for value in size:
        multiple = round(value / patch_size) * patch_size
        rounded.append(max(patch_size, multiple))
    return tuple(rounded)

class ANPRDataset:
    """Simple dataset that loads images and license plate numbers from a data root.

    Expects images to be under `<data_root>/train/` and a CSV file at
    `<data_root>/train.csv` containing rows of `path,label` (header optional).
    """

    def __init__(self, data_root, mode="train", transform=None, resize=None):
        self.data_root = data_root
        self.mode = mode
        self.transform = transform
        self.resize_config = resize

        csv_path = os.path.join(data_root, "train.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"No train.csv file found in {data_root}")
        self.csv_path = csv_path

        self.items = []  # list of (filename, plate_number)

        # Use pandas for CSV parsing (expects pandas to be installed).
        # The input format is assumed to be correct.
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, header=0)
        path_col = "path"
        label_col = "label"
        for _, row in df.iterrows():
            filename = (row[path_col] or "").strip()
            plate_number = (row[label_col] or "").strip()
            if filename:
                self.items.append((filename, plate_number))


    def _apply_resize(self, image):
        """Apply patch-aware resizing by inferring the target size from the image."""
        if self.resize_config is None:
            return image

        patch_size = self.resize_config.get("patch_size")
        if patch_size is None:
            return image

        mode = self.resize_config["mode"].upper()
        resample = getattr(Image, mode, Image.BILINEAR)
        target_size = _round_to_patch_size((image.width, image.height), patch_size)
        return image.resize(target_size, resample=resample)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        filename, plate_number = self.items[idx]

        # Try `<data_root>/<mode>/<filename>` first, then `<data_root>/<filename>`.
        img_path = os.path.join(self.data_root, self.mode, filename)
        if not os.path.exists(img_path):
            img_path = os.path.join(self.data_root, filename)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {filename} (tried {img_path})")

        img = Image.open(img_path).convert("RGB")
        img = self._apply_resize(img)

        if self.transform:
            img = self.transform(img)
        return {"image": img, "plate_number": plate_number, "filename": filename}
