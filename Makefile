PY ?= $(if $(wildcard venv/bin/python),venv/bin/python,python)
CONFIG ?= configs/local_cpu.yaml
CKPT ?= out/local_cpu/ckpt.pt
SIZE ?= 20000
SEED ?= 1337
PROMPT ?= Q: What is the capital of Kenya?
ARGS ?=

.PHONY: help install-cpu install-gpu data check train resume sample eval cloud clean

help:
	@echo "make install-cpu   install torch (CPU build) and requirements"
	@echo "make install-gpu   install torch (CUDA build) and requirements"
	@echo "make data          generate data/raw/all.txt   (SIZE=$(SIZE) SEED=$(SEED))"
	@echo "make check         run the try_* check scripts"
	@echo "make train         train with CONFIG=$(CONFIG)   (extra settings: ARGS=\"--max_iters=3000\")"
	@echo "make resume        continue training from the last checkpoint"
	@echo "make sample        generate text   (PROMPT=\"...\" CKPT=$(CKPT))"
	@echo "make eval          grade 200 sums   (CKPT=$(CKPT))"
	@echo "make cloud         full setup and training on a GPU machine"
	@echo "make clean         delete checkpoints in out/"

install-cpu:
	$(PY) -m pip install -r requirements-cpu.txt

install-gpu:
	$(PY) -m pip install -r requirements-gpu.txt

data:
	$(PY) data/generate.py --kind all --size $(SIZE) --seed $(SEED)

data/raw/all.txt:
	$(PY) data/generate.py --kind all --size $(SIZE) --seed $(SEED)

check: | data/raw/all.txt
	$(PY) scripts/try_tokenizer.py
	$(PY) scripts/try_dataset.py
	$(PY) scripts/try_model.py

train: | data/raw/all.txt
	$(PY) train.py --config $(CONFIG) $(ARGS)

resume: | data/raw/all.txt
	$(PY) train.py --config $(CONFIG) --resume $(ARGS)

sample:
	$(PY) sample.py --ckpt $(CKPT) --prompt "$(PROMPT)" $(ARGS)

eval:
	$(PY) scripts/eval_arith.py --ckpt $(CKPT)

cloud:
	nvidia-smi || echo "warning: no NVIDIA GPU found, training will be slow"
	$(PY) -c "import torch" 2>/dev/null || $(PY) -m pip install -r requirements-gpu.txt
	$(PY) -m pip install -r requirements.txt
	$(MAKE) data SIZE=200000
	$(PY) -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"
	$(MAKE) train CONFIG=configs/cloud_gpu.yaml

clean:
	rm -rf out
