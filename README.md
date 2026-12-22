# GPT

A small GPT language model built from scratch in PyTorch. It trains on generated text with its own tokenizers, and the same code runs on a laptop CPU and on a cloud GPU: only the config changes.

Built step by step with the guide [Build your GPT](https://claude.ai/artifact/1TQjyyd1uC8vcjqb28dYm4).

## Setup

Python 3.10 or newer.

```bash
python -m venv venv
make install-cpu     # laptop, no NVIDIA GPU
make install-gpu     # Linux machine with an NVIDIA GPU
```

| File | Contents |
| --- | --- |
| `requirements.txt` | Shared: numpy, pyyaml |
| `requirements-cpu.txt` | torch 2.14.1 CPU build + shared |
| `requirements-gpu.txt` | torch 2.14.1 with CUDA 13 + shared |

The GPU build needs a recent NVIDIA driver. If `nvidia-smi` shows a CUDA version below 13, install torch from the matching index on [pytorch.org](https://pytorch.org/get-started/locally/).

## Commands

| Command | Does |
| --- | --- |
| `make data` | Generate `data/raw/all.txt` (`SIZE=20000 SEED=1337`) |
| `make check` | Run the `scripts/try_*.py` checks |
| `make train` | Train with `CONFIG=configs/local_cpu.yaml` |
| `make resume` | Continue from the last checkpoint |
| `make sample` | Generate text (`PROMPT="..."`, `CKPT=...`) |
| `make eval` | Grade 200 sums exactly |
| `make cloud` | Full setup and training on a GPU machine |
| `make clean` | Delete checkpoints in `out/` |

Extra settings go through `ARGS`, for example `make train ARGS="--max_iters=3000"`.

## Training on a cloud GPU

### Google Colab

1. Open a new notebook at colab.research.google.com, then **Runtime → Change runtime type → T4 GPU → Save**.
2. Run this cell. Allow access when Colab asks to mount Google Drive: checkpoints go there, so they survive the session.

   ```python
   !git clone https://github.com/zzizer/GPT.git
   %cd GPT
   from google.colab import drive
   drive.mount('/content/drive')
   !make cloud ARGS="--out_dir=/content/drive/MyDrive/gpt-out"
   ```

   If the clone fails with an authentication error, the repo is private: clone with a personal access token, `https://<token>@github.com/zzizer/GPT.git`.
3. Check the output: `nvidia-smi` shows a Tesla T4 and the CUDA check prints `cuda: True`. If it prints `False`, stop and recheck the runtime type. A loss line follows every 500 steps, up to 5,000.
4. When it finishes, grade it in a new cell. The number to beat is the laptop's 1–2% on sums.

   ```python
   !make eval CKPT=/content/drive/MyDrive/gpt-out/ckpt.pt
   !make sample CKPT=/content/drive/MyDrive/gpt-out/ckpt.pt PROMPT="47+38="
   ```

If the session ends partway through, open a new T4 notebook and continue from the checkpoint on Drive. `SIZE=200000` makes the data the same as in the first session.

```python
!git clone https://github.com/zzizer/GPT.git
%cd GPT
from google.colab import drive
drive.mount('/content/drive')
!make resume CONFIG=configs/cloud_gpu.yaml SIZE=200000 ARGS="--out_dir=/content/drive/MyDrive/gpt-out"
```

### Rented GPU

Connect over SSH, then run inside `tmux` so training survives a disconnect:

```bash
git clone https://github.com/zzizer/GPT.git && cd GPT
make cloud
```

### Bring the model home

Download `ckpt.pt` (from Drive's `gpt-out` folder, or with `scp`) into `out/cloud_gpu/` on the laptop. It runs offline on the CPU:

```bash
make sample CKPT=out/cloud_gpu/ckpt.pt
make eval CKPT=out/cloud_gpu/ckpt.pt
```

## Project layout

```text
configs/
  local_cpu.yaml     817K-parameter model, 1,000 steps, for the laptop
  cloud_gpu.yaml     10.7M-parameter model, 5,000 steps, for a GPU
data/
  generate.py        synthetic text: arithmetic, mini-stories, Q&A
  dataset.py         load_dataset (text -> tokenizer -> train/val ids), get_batch
tokenizer/
  char.py            one id per character
  bpe.py             byte-level BPE, trained from scratch
model/
  gpt.py             attention, transformer block, GPT, generate()
scripts/
  try_tokenizer.py   checks the tokenizers
  try_dataset.py     checks loading and batches
  try_model.py       checks shapes, starting loss and generation
  eval_arith.py      grades 200 sums
train.py             AdamW, warmup + cosine LR, grad clipping, eval, checkpoints, --resume
sample.py            generate from a checkpoint on any device
Makefile             every command above
```

Generated data (`data/raw/`) and checkpoints (`out/`) are not committed: `make data` rebuilds the data, and a checkpoint holds the weights, optimizer state, config and tokenizer.

## Results so far

| Run | Hardware | Parameters | Data | Steps | Time | Val loss | Arithmetic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| local_cpu | Laptop CPU | 817K | 20,000 examples | 1,000 | 136 s | 0.25 | 2% |
| local_cpu, resumed | Laptop CPU | 817K | 20,000 examples | 1,300 | +45 s | 0.23 | 1% |
| cloud_gpu | Colab T4 (float32) | 10.7M | 200,000 examples | 5,000 | 43 min | 0.179 | 100% |

The laptop model gets facts and the story format right, but not the sums, and it swaps names partway through a story. The cloud model gets all 200 test sums right, answers the facts, and keeps a name consistent through a whole story. The cloud checkpoint also scores 100% when run on the laptop CPU.

The 100% does not mean it can add. The test uses numbers up to 99, like the training data, and 200,000 examples cover nearly every such sum, so the model may have memorised them. A sum it has never seen fails:

```text
123+456=69        (should be 579)
```

Next experiment: hold out some sums from training, use bigger numbers and write answers with their digits reversed, so the model has to learn how to add rather than recall.
