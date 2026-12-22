import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import get_batch, load_dataset
from model.gpt import GPT, GPTConfig

torch.manual_seed(1337)
tok, train, val = load_dataset(files=["data/raw/all.txt"])
cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=128, n_layer=4, n_head=4, n_embd=128)
model = GPT(cfg)

x, y = get_batch(train, cfg.block_size, 8)
logits, loss = model(x, y)
print("parameters:", f"{model.num_params():,}")
print("input:", tuple(x.shape), "-> logits:", tuple(logits.shape))
print(f"starting loss {loss.item():.3f}   pure guessing would be ln({cfg.vocab_size}) = "
      f"{math.log(cfg.vocab_size):.3f}")

prompt = torch.tensor([tok.encode("Q: What is the capital of Kenya?\nA:")])
out = model.generate(prompt, max_new_tokens=30)
print("untrained model writes:", repr(tok.decode(out[0, prompt.size(1):].tolist())))
