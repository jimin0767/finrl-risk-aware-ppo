"""
Download the official FinRL Contest 2025 GitHub repository.

This script clones:
https://github.com/Open-Finance-Lab/FinRL_Contest_2025.git

Expected result:

finrl_actual_env_competition/
  official_repo_here/
    FinRL_Contest_2025/
      Task_1_FinRL_DeepSeek_Stock/
        env_stocktrading.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def main():
    target_parent = Path("official_repo_here")
    target_parent.mkdir(exist_ok=True)

    repo_dir = target_parent / "FinRL_Contest_2025"

    if repo_dir.exists():
        print(f"Official repo already exists: {repo_dir}")
        return

    cmd = [
        "git",
        "clone",
        "https://github.com/Open-Finance-Lab/FinRL_Contest_2025.git",
        str(repo_dir),
    ]

    print("Cloning official FinRL Contest 2025 repo...")
    print(" ".join(cmd))
    subprocess.check_call(cmd)

    env_file = repo_dir / "Task_1_FinRL_DeepSeek_Stock" / "env_stocktrading.py"
    if not env_file.exists():
        raise FileNotFoundError(f"Could not find official env file: {env_file}")

    print("Done.")
    print(f"Official env found at: {env_file}")


if __name__ == "__main__":
    main()
