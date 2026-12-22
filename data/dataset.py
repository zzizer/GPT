import torch

from tokenizer import BPETokenizer, CharTokenizer


def load_dataset(text=None, files=None, tokenizer="char", vocab_size=512, val_fraction=0.1):
    if text is None:
        if not files:
            raise ValueError("give text= or files=")
        text = "".join(open(f, encoding="utf-8").read() for f in files)

    if tokenizer == "char":
        tok = CharTokenizer.train(text)
    elif tokenizer == "bpe":
        tok = BPETokenizer.train(text, vocab_size)
    else:
        raise ValueError(f"unknown tokenizer {tokenizer!r}: use 'char' or 'bpe'")

    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(len(ids) * (1 - val_fraction))
    return tok, ids[:split], ids[split:]


def get_batch(ids, block_size, batch_size, device="cpu"):
    starts = torch.randint(0, len(ids) - block_size - 1, (batch_size,))
    x = torch.stack([ids[s:s + block_size] for s in starts])
    y = torch.stack([ids[s + 1:s + 1 + block_size] for s in starts])
    return x.to(device), y.to(device)
