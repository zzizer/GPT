import argparse
import contextlib
import math
import os
import time

import torch
import yaml

from data.dataset import get_batch, load_dataset
from model.gpt import GPT, GPTConfig


def load_config():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    args, overrides = p.parse_known_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.lstrip("-").split("=", 1)
        assert key in cfg, f"unknown setting {key}"
        cfg[key] = type(cfg[key])(value) if not isinstance(cfg[key], bool) else value == "true"
    cfg["resume"] = args.resume
    return cfg


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_lr(it, cfg):
    if it < cfg["warmup_iters"]:
        return cfg["learning_rate"] * (it + 1) / cfg["warmup_iters"]
    progress = (it - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"])
    coeff = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return cfg["min_lr"] + coeff * (cfg["learning_rate"] - cfg["min_lr"])


cfg = load_config()
torch.manual_seed(cfg["seed"])
device = pick_device(cfg["device"])
os.makedirs(cfg["out_dir"], exist_ok=True)

tok, train_data, val_data = load_dataset(files=cfg["data_files"].split(","),
                                         tokenizer=cfg["tokenizer"], vocab_size=cfg["vocab_size"])
tokenizer = tok.to_dict()

model_args = dict(vocab_size=tok.vocab_size, block_size=cfg["block_size"],
                  n_layer=cfg["n_layer"], n_head=cfg["n_head"],
                  n_embd=cfg["n_embd"], dropout=cfg["dropout"])
model = GPT(GPTConfig(**model_args)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                              betas=(0.9, 0.95), weight_decay=cfg["weight_decay"])

start_iter, best_val = 0, float("inf")
ckpt_path = os.path.join(cfg["out_dir"], "ckpt.pt")
if cfg["resume"]:
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val"]
    print(f"resumed from {ckpt_path} at iter {start_iter}")

use_cuda = device == "cuda"
amp = (torch.autocast("cuda", dtype=torch.bfloat16)
       if use_cuda and torch.cuda.is_bf16_supported(including_emulation=False) else contextlib.nullcontext())
raw_model = model
if cfg["compile"] and use_cuda:
    model = torch.compile(model)

print(f"device {device}  parameters {raw_model.num_params():,}  vocab {tok.vocab_size}")


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            x, y = get_batch(data, cfg["block_size"], cfg["batch_size"], device)
            with amp:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(it):
    torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                "model_args": model_args, "iter": it, "best_val": best_val,
                "config": cfg, "tokenizer": tokenizer}, ckpt_path)


log = open(os.path.join(cfg["out_dir"], "log.csv"), "a")
t0 = time.time()
for it in range(start_iter, cfg["max_iters"] + 1):
    lr = get_lr(it, cfg)
    for group in optimizer.param_groups:
        group["lr"] = lr

    if it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]:
        losses = estimate_loss()
        print(f"iter {it:5}  train {losses['train']:.4f}  val {losses['val']:.4f}  "
              f"lr {lr:.2e}  {time.time() - t0:.0f}s")
        log.write(f"{it},{losses['train']:.4f},{losses['val']:.4f}\n")
        log.flush()
        if losses["val"] < best_val:
            best_val = losses["val"]
        save_checkpoint(it)

    if it == cfg["max_iters"]:
        break

    x, y = get_batch(train_data, cfg["block_size"], cfg["batch_size"], device)
    with amp:
        _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
    optimizer.step()

print(f"done. best val loss {best_val:.4f}, checkpoint in {ckpt_path}")
