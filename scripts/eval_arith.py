import argparse
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.gpt import GPT, GPTConfig
from tokenizer import from_dict

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/local_cpu/ckpt.pt")
p.add_argument("--n", type=int, default=200)
args = p.parse_args()

ckpt = torch.load(args.ckpt, map_location="cpu")
model = GPT(GPTConfig(**ckpt["model_args"]))
model.load_state_dict(ckpt["model"])
model.eval()
tok = from_dict(ckpt["tokenizer"])

rng = random.Random(0)
torch.manual_seed(0)
correct = 0
for i in range(args.n):
    a, b = rng.randint(0, 99), rng.randint(0, 99)
    if rng.random() < 0.5:
        prompt, answer = f"\n\n{a}+{b}=", a + b
    else:
        a, b = max(a, b), min(a, b)
        prompt, answer = f"\n\n{a}-{b}=", a - b
    idx = torch.tensor([tok.encode(prompt)])
    out = model.generate(idx, max_new_tokens=4, top_k=1)
    got = tok.decode(out[0, idx.size(1):].tolist()).split("\n")[0]
    correct += got == str(answer)
    if i < 5:
        print(f"{prompt.strip():8} model says {got!r:6} answer {answer}")
print(f"accuracy: {correct}/{args.n} = {correct / args.n:.0%}")
