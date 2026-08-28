VOCAB = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KG_TOKEN = "<KG>"
TOKENS = (*tuple(VOCAB), KG_TOKEN)

BLANK = 0

char_to_idx = {token: i + 1 for i, token in enumerate(TOKENS)}
idx_to_token = {i + 1: token for i, token in enumerate(TOKENS)}


def encode(text: str):
    text = text.upper()
    encoded = []
    position = 0
    while position < len(text):
        if text.startswith(KG_TOKEN, position):
            encoded.append(char_to_idx[KG_TOKEN])
            position += len(KG_TOKEN)
        else:
            encoded.append(char_to_idx[text[position]])
            position += 1
    return encoded


def decode(indices):
    decoded = []
    previous = None
    for index in indices:
        index = int(index)
        if index == BLANK or index not in idx_to_token:
            continue
        if index == previous:
            continue
        decoded.append(idx_to_token[index])
        previous = index
    return "".join(decoded)
