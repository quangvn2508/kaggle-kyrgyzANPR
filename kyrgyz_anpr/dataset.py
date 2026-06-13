import logging
import os

import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)


class ANPRDataset:
    """Simple dataset that loads images and license plate numbers from a data root.

    Expects images to be under `<data_root>/train/` and a CSV file at
    `<data_root>/train.csv` containing rows of `path,label` (header optional).
    """

    def __init__(self, data_root, mode="train", transform=None):
        self.data_root = data_root
        self.mode = mode
        self.transform = transform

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
        if self.transform:
            img = self.transform(img)
        return {"image": img, "plate_number": plate_number, "filename": filename}
