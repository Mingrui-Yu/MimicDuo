UV_RUN ?= uv run
MOTRIXGRAD_DIST ?= wheels
BONES_PT ?=
MMAP_DIR ?=
PRIOR_TABLES ?=
ALLOW_NO_PRIORS ?= 0
OUT_DIR ?= runs/mimicduo_s0
SEED ?= 0
DEVICE ?= cuda:0
CKPT ?=

.PHONY: sync clean build test train eval

sync:
	uv sync

clean:
	find mimicduo tests scripts -type d -name __pycache__ -exec rm -rf {} +

build:
	@if [ -n "$(MOTRIXGRAD_DIST)" ]; then \
		uv pip install --reinstall --no-deps "$(MOTRIXGRAD_DIST)"/motrixgrad-*.whl "$(MOTRIXGRAD_DIST)"/motrixgrad_g1_*.whl; \
	fi
	UV_NO_SYNC=1 $(UV_RUN) python -c "import motrixgrad, motrixgrad.g1 as g1; print('motrixgrad ready:', motrixgrad.__file__, 'assets:', g1.DEFAULT_BAKED, g1.DEFAULT_CAPSULE_BIN)"

test:
	PYTHONPATH=$(CURDIR) $(UV_RUN) pytest -v tests/

train:
	UV_RUN="$(UV_RUN)" MMAP_DIR="$(MMAP_DIR)" BONES_PT="$(BONES_PT)" PRIOR_TABLES="$(PRIOR_TABLES)" \
	ALLOW_NO_PRIORS="$(ALLOW_NO_PRIORS)" OUT_DIR="$(OUT_DIR)" SEED="$(SEED)" DEVICE="$(DEVICE)" \
	bash configs/train.sh

eval:
	UV_RUN="$(UV_RUN)" CKPT="$(CKPT)" BONES_PT="$(BONES_PT)" OUT_DIR="$(OUT_DIR)" DEVICE="$(DEVICE)" \
	bash configs/eval.sh
