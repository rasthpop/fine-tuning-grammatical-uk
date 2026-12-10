SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

UV := $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
export HF_HOME ?= $(CURDIR)/.hf-cache

.PHONY: all pull setup check train train-bg log

all: pull setup train

pull:
	git pull --ff-only

setup:
	test -x $(UV) || curl -LsSf https://astral.sh/uv/install.sh | sh
	$(UV) sync --locked

check:
	nvidia-smi
	$(UV) run python -c "import torch; assert torch.cuda.is_available(), torch.version.cuda; print(torch.cuda.get_device_name(0))"

train: check
	$(UV) run python finetuning_qwen.py 2>&1 | tee train.log

train-bg: check
	nohup $(UV) run python finetuning_qwen.py > train.log 2>&1 &
	@echo "running in background, follow with: make log"

log:
	tail -f train.log
