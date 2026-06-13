import math
import random


def default_collate_fn(batch):
    """Combine a list of dataset samples into one batch dictionary."""
    if not batch:
        return {}

    first = batch[0]
    return {key: [sample[key] for sample in batch] for key in first}


class DataLoader:
    """A lightweight batch loader for vision-style datasets."""

    def __init__(self, dataset, batch_size=1, shuffle=False, collate_fn=None):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.collate_fn = collate_fn or default_collate_fn

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]
            batch = [self.dataset[idx] for idx in batch_indices]
            yield self.collate_fn(batch)
