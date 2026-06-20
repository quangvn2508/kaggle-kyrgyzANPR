VOCAB = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

BLANK = 0

char_to_idx = {c: i + 1 for i, c in enumerate(VOCAB)}
idx_to_char = {i + 1: c for i, c in enumerate(VOCAB)}


def encode(text: str):
    return [char_to_idx[c] for c in text.upper()]


def decode(indices):
    return "".join(idx_to_char[i] for i in indices if i != BLANK)
