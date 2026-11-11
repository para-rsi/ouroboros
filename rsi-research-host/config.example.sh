# Source after replacing paths for this deployment. No credentials belong here.
export RSI_CLAUDE_BIN=/absolute/path/to/claude
export RSI_CLAUDE_ROOT=/absolute/path/to/claude-installation
export RSI_HOST_ENV=/absolute/path/to/research-host/.venv
export RSI_TRAINING_ENV=/absolute/path/to/training/.venv
export RSI_CUDA_PYTHON=/absolute/path/to/training/.venv/bin/python
export RSI_UV_BIN=/absolute/path/to/uv
export RSI_MODEL=deepseek-v4.1-flash-1017
export RSI_MODEL_BASE_URL=https://cloud.phanthy.com/phanrouter
# Supply RSI_MODEL_API_KEY from the approved credential store, or point to a file:
# export RSI_KAGGLE_PROVIDER_KEY_FILE=/private/path/to/provider.env
export RSI_WORKSPACE_STORE=/absolute/path/to/local-experiment-storage
export RSI_DATA_ROOT=/absolute/path/to/official-kaggle-data
export RSI_DEPS_SOURCE=/absolute/path/to/prepared-software/artifacts
# Optional remote GPU/3LC. No connection is made by reading this file.
# export RSI_GPU_REMOTE_HOST=user@your-gpu-host
# export RSI_REMOTE_LOCAL_BASE=/local/shared/remote-runtime
# export RSI_REMOTE_BASE=/remote/shared/remote-runtime
# export RSI_3LC_SETUP=/absolute/path/to/existing-3lc-setup
# export RSI_KAGGLE_READ_PYTHON=/absolute/path/to/playwright-env/bin/python
# export KAGGLE_READ_CHROMIUM=/absolute/path/to/chromium

# Every controller in one managed GPU pool must use these SAME explicit paths.
# export GPU_SCHED_STATE=/absolute/path/to/shared-pool/ledger.json
# export RSI_GPU_EVIDENCE_ROOT=/absolute/path/to/shared-pool/evidence
# Set gpu_avoid_shared=true in a new task binding for a cooperative whole-card lease.
