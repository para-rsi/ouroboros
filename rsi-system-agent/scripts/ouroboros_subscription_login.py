#!/usr/bin/env python3
"""Start Pi 1.10.0 login on GPU16 with a throwaway agent directory."""
import argparse, os, subprocess, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]
from integrations.ouroboros_ops._host import read_object
from integrations.ouroboros_ops.control_plane import gpu16_only
from integrations.ouroboros_ops.proxy_guard import download_environment
from integrations.ouroboros_ops.subscription_auth import TOKEN_STORE, TokenStore
from integrations.ouroboros_core.boundary import local_private, resolve_pi_runtime
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--browser", action="store_true")
    a = ap.parse_args()
    gpu16_only()
    local_private(TOKEN_STORE)
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="gen2-pi-login-") as d:
        env = {**download_environment(), "PI_CODING_AGENT_DIR": d, "PI_OFFLINE": "1", "NODE_USE_ENV_PROXY": "1"}
        subprocess.run([str(resolve_pi_runtime() / "bin/pi"), "auth", "login", "openai-codex", *([] if a.browser else ["--no-browser"])], env=env, check=True)
        TokenStore().save_login(read_object(Path(d) / "auth.json", "isolated Pi login")["openai-codex"])
    print("Saved the dedicated GPU16 subscription login.")
if __name__ == "__main__":
    main()
