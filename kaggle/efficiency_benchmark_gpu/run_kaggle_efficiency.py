from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

REPO_URL = "https://github.com/Zh0416/pv-2m-dinov3sat-fewshot.git"
REPO_BRANCH = "clean-core-v1"
REPO_DIR = Path("/tmp/pv-2m-dinov3sat-fewshot")
OUT_DIR = Path("/kaggle/working")


def ensure_pkg(module: str, package: str) -> None:
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)


def main() -> None:
    ensure_pkg("rasterio", "rasterio")
    ensure_pkg("timm", "timm")
    ensure_pkg("transformers", "transformers")
    if (REPO_DIR / ".git").is_dir():
        subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", REPO_BRANCH], check=True)
        subprocess.run(["git", "-C", str(REPO_DIR), "reset", "--hard", f"origin/{REPO_BRANCH}"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-b", REPO_BRANCH, REPO_URL, str(REPO_DIR)], check=True)

    rev = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()
    print(f"Running Efficiency & Per-Module Overhead Benchmark at commit: {rev}", flush=True)

    sys.path.insert(0, str(REPO_DIR))
    from scripts.run_efficiency_benchmark import run_efficiency_benchmark

    run_efficiency_benchmark(
        split_json=REPO_DIR / "configs" / "pv663_split_lock.json",
        episodes_json=REPO_DIR / "configs" / "pv663_episodes_lock.json",
        source_dir=Path("/tmp/dinov3-source"),
        sam_cache_dir=Path("/tmp/sam_weights"),
        output_dir=OUT_DIR,
        n_bench_imgs=50,
        device="cuda",
        num_workers=4,
    )
    print("Efficiency benchmark complete!", flush=True)


if __name__ == "__main__":
    main()
