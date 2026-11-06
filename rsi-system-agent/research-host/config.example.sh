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

# Search and HF tooling. Point to the approved store; never put keys here.
# export RSI_SEARCH_PROVIDER_FILE=/private/path/to/search-provider.env
# export HF_CLI=/absolute/path/to/research-host/.venv/bin/hf
# export HF_ENDPOINT=https://hf-mirror.com

# Restrict the scan to the authorized remote pool when local GPUs are not allowed.
# export RSI_GPU_REMOTE_LABEL=gpu-main
# export RSI_GPU_SCAN_HOSTS=gpu-main
# export RSI_GPU_ALLOWED_INDICES=0,1
# Optional login user differs from the SSH transport account; use its login shell.
# export RSI_GPU_LOGIN_USER=research
# Shared workspace mode requires identical absolute paths on both machines.
# export RSI_GPU_SHARED_WORKSPACE=1
# export GPU_SCHED_STATE=/private/path/to/gpu-reservations.json
# export RSI_GPU_EVIDENCE_ROOT=/private/path/to/gpu-evidence
# If data mounts differ between the two hosts, provide both prefixes explicitly.
# export RSI_GPU_LOCAL_DATA_PREFIX=/local/data
# export RSI_GPU_REMOTE_DATA_PREFIX=/remote/data

# Explicit owner is useful when token authentication does not expose a username.
# export RSI_KAGGLE_OWNER=your-kaggle-owner
# Isolated model transport and public downloads use separate HTTP proxies.
# export RSI_PUBLIC_PROXY=http://127.0.0.1:18080
# export RSI_CODEX_PROXY=http://127.0.0.1:18082
