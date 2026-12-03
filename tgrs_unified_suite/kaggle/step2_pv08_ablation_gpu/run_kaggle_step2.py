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

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/lucasb-eyer/pydensecrf.git"], check=False)

    sys.path.insert(0, str(REPO_DIR))
    from tgrs_unified_suite.experiments.run_step2_pv08_ablation import run_step2_pv08_ablation

    run_step2_pv08_ablation(
        essd_root=None,
        split_lock_json=None,
        deform_config_json=REPO_DIR / "configs" / "three_module_exp_m3_deformgrad.json",
        source_dir=Path("/tmp/dinov3_src"),
        feat_cache_dir=Path("/tmp/pv08_ground_4layer_feats"),
        output_dir=OUT_DIR,
        episodes_per_k=5,
        n_boot=10000,
        device="cuda",
    )


if __name__ == "__main__":
    main()
