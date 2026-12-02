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


def find_dev_cache_pt() -> Path:
    for p in (
        Path("/kaggle/input/pv-2m-dinov3-sat-dev-cache/dev_features_v1.pt"),
        Path("/kaggle/input/notebooks/zh0416/pv-2m-dinov3-sat-dev-cache/dev_features_v1.pt"),
    ):
        if p.is_file():
            return p
    matches = list(Path("/kaggle/input").rglob("dev_features_v1.pt"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not locate dev_features_v1.pt under /kaggle/input: {matches}")


def main() -> None:
    ensure_pkg("rasterio", "rasterio")
    # Try pydensecrf softly (Python 3.13 may not compile Cython; eval_postprocessing falls back to exact Mean-Field)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/lucasb-eyer/pydensecrf.git"], check=False)

    if (REPO_DIR / ".git").is_dir():
        subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", REPO_BRANCH], check=True)
        subprocess.run(["git", "-C", str(REPO_DIR), "reset", "--hard", f"origin/{REPO_BRANCH}"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-b", REPO_BRANCH, REPO_URL, str(REPO_DIR)], check=True)

    rev = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()
    print(f"Running Dual-Resolution Post-Processing Baseline Benchmark at commit: {rev}", flush=True)

    sys.path.insert(0, str(REPO_DIR))
    from scripts.eval_postprocessing import run_postproc_benchmark

    run_postproc_benchmark(
        pv100_split_dir=REPO_DIR / "configs" / "locked_split",
        pv100_dev_cache_pt=find_dev_cache_pt(),
        pv663_split_json=REPO_DIR / "configs" / "pv663_split_lock.json",
        pv663_episodes_json=REPO_DIR / "configs" / "pv663_episodes_lock.json",
        source_dir=Path("/tmp/dinov3-source"),
        pv663_dino_dir=Path("/tmp/pv663_postproc_dino"),
        output_dir=OUT_DIR,
        device="cuda",
    )
    print("Dual-Resolution Post-Processing Benchmark complete!", flush=True)


if __name__ == "__main__":
    main()
