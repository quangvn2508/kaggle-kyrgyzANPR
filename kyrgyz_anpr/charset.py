VOCAB = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

BLANK = 0

char_to_idx = {c: i + 1 for i, c in enumerate(VOCAB)}
idx_to_char = {i + 1: c for i, c in enumerate(VOCAB)}


def encode(text: str):
    return [char_to_idx[c] for c in text.upper()]


def decode(indices):
    decoded = []
    previous = None
    for index in indices:
        index = int(index)
        if index == BLANK or index not in idx_to_char:
            continue
        if index == previous:
            continue
        decoded.append(idx_to_char[index])
        previous = index
    return "".join(decoded)
