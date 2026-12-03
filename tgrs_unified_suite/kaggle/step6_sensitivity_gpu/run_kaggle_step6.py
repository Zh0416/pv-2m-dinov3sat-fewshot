from __future__ import annotations

from pathlib import Path
import subprocess
import sys

REPO_URL = "https://github.com/Zh0416/pv-2m-dinov3sat-fewshot.git"
REPO_DIR = Path("/tmp/pv-dinov3sat-clean-core")
OUT_DIR = Path("/kaggle/working")


def main() -> None:
    if (REPO_DIR / ".git").is_dir():
        subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only", "origin", "clean-core-v1"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-b", "clean-core-v1", REPO_URL, str(REPO_DIR)], check=True)

    sys.path.insert(0, str(REPO_DIR))
    from tgrs_unified_suite.experiments.run_step6_sensitivity import run_step6_sensitivity

    run_step6_sensitivity(
        essd_root=None,
        split_lock_json=None,
        source_dir=Path("/tmp/dinov3_src"),
        feat_cache_dir=Path("/tmp/pv08_4layer_feats"),
        output_dir=OUT_DIR,
        episodes_per_k=5,
        k_shot=5,
        device="cuda",
    )


if __name__ == "__main__":
    main()
