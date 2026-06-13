"""kyrgyz_anpr package"""

__all__ = ["ANPRDataset", "VisionAugmentation"]

from .augmentation import VisionAugmentation
from .dataset import ANPRDataset
