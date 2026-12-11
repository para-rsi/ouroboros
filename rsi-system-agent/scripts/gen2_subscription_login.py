#!/usr/bin/env python3
"""Start Pi 1.8.0 login on GPU16 with a throwaway agent directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_ops._host import read_object
from integrations.gen2_ops.control_plane import gpu16_only
from integrations.gen2_ops.proxy_guard import download_environment
from integrations.gen2_ops.subscription_auth import TOKEN_STORE, TokenStore
from integrations.gen2_thin.boundary import PI, local_private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true", help="Open a browser from this GPU16 terminal")
    args = parser.parse_args()
    gpu16_only()
    local_private(TOKEN_STORE)
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="gen2-pi-login-") as folder:
        env = {**download_environment(), "PI_CODING_AGENT_DIR": folder, "PI_OFFLINE": "1",
               "NODE_USE_ENV_PROXY": "1"}
        command = [str(PI / "bin/pi"), "auth", "login", "openai-codex"]
        subprocess.run([*command, *([] if args.browser else ["--no-browser"])], env=env, check=True)
        row = read_object(Path(folder) / "auth.json", "isolated Pi login")["openai-codex"]
        TokenStore().save_login(row)
    print("Saved the dedicated GPU16 subscription login.")


if __name__ == "__main__":
    main()
