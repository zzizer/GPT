import argparse

import torch

from model.gpt import GPT, GPTConfig
from tokenizer import from_dict

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="out/local_cpu/ckpt.pt")
p.add_argument("--prompt", default="\n")
p.add_argument("--max_new_tokens", type=int, default=200)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=None)
p.add_argument("--num_samples", type=int, default=1)
p.add_argument("--seed", type=int, default=1337)
p.add_argument("--device", default="cpu")
args = p.parse_args()

torch.manual_seed(args.seed)
ckpt = torch.load(args.ckpt, map_location=args.device)
model = GPT(GPTConfig(**ckpt["model_args"])).to(args.device)
model.load_state_dict(ckpt["model"])
model.eval()
tok = from_dict(ckpt["tokenizer"])

idx = torch.tensor([tok.encode(args.prompt)], device=args.device)
for _ in range(args.num_samples):
    out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k)
    print(tok.decode(out[0].tolist()))
    print("-" * 40)
