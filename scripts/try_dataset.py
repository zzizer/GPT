"""Check data/dataset.py: print the sizes and one batch, as ids and as text.

    python scripts/try_dataset.py
    python scripts/try_dataset.py --tokenizer bpe --vocab_size 300
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import get_batch, load_dataset

text = """Amara took the goat to the market. At the market, the goat found a red ball. Amara was happy, and they went home.

Okello took the dog to the river. At the river, the dog found some bread. Okello was tired, and they went home.

Q: What is the capital of Kenya?
A: Nairobi

Q: What is the capital of Uganda?
A: Kampala

47+38=85

90-12=78

""" * 20  

p = argparse.ArgumentParser()
p.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
p.add_argument("--vocab_size", type=int, default=300, help="BPE only")
args = p.parse_args()

torch.manual_seed(1)
tok, train_ids, val_ids = load_dataset(text=text, tokenizer=args.tokenizer,
                                       vocab_size=args.vocab_size)
print(f"vocab size: {tok.vocab_size}  train tokens: {len(train_ids):,}  "
      f"val tokens: {len(val_ids):,}")

x, y = get_batch(train_ids, block_size=16, batch_size=4)
print("x shape:", tuple(x.shape), " y shape:", tuple(y.shape))
print("x[0]:", x[0].tolist())
print("y[0]:", y[0].tolist())
print("as text  x:", repr(tok.decode(x[0].tolist())))
print("as text  y:", repr(tok.decode(y[0].tolist())))
