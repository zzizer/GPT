#!/usr/bin/env bash
set -euo pipefail

nvidia-smi || echo "warning: no NVIDIA GPU found, training will be slow"

python -c "import torch" 2>/dev/null || pip install -r requirements-gpu.txt
pip install -r requirements.txt

python data/generate.py --kind all --size 200000 --seed 1337

python -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
python train.py --config configs/cloud_gpu.yaml "$@"
