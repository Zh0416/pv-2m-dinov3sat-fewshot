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

    # Probe optional pydensecrf installation (non-fatal; honest Bilateral_Filter fallback if unavailable)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/lucasb-eyer/pydensecrf.git"], check=False)

    sys.path.insert(0, str(REPO_DIR))
    from tgrs_unified_suite.experiments.run_step1_audit_and_persam import run_step1_audit

    run_step1_audit(
        essd_root=None,
        output_dir=OUT_DIR,
        sam_cache_dir=Path("/tmp/sam_ckpt"),
        sam_embed_dir=Path("/tmp/sam_audit_embeds"),
        device="cuda",
        run_persam_check=True,
        n_persam_cases=5,
    )


if __name__ == "__main__":
    main()
