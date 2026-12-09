"""CorePV-Final evaluation on locked ESSD queries and support episodes."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvfs.dinov3_backbone import DINOV3_REPO_URL, EXPECTED_WEIGHT_SHA_PREFIX, PINNED_COMMIT, resolve_dinov3_weights
from pvfs.io import read_json, sha256_file, sha256_json
from tgrs_unified_suite.core import corepv_final as final
from tgrs_unified_suite.core.metrics_unified import aggregate_episodes_unified, evaluate_episode_unified
from tgrs_unified_suite.experiments import run_cross_res_100q_minimal_v2 as protocol

OUTPUT = protocol.OUTPUTS / "corepv_final"
ANCHOR = protocol.OUTPUTS / "cross_res_100q_gf_closure" / "gf_closure.json"
SCHEMA = "corepv-final-v1"
FINAL = "Full_GF"
ANCHOR_METHOD = "V3_4Layer_GF"
TOLERANCE = 1e-4
METRICS = tuple(protocol.METRICS)
QUALITY = tuple(key for key in METRICS if key != "ms_per_image")
DIAGNOSTICS = ("mu_fg", "mu_bg", "margin", "b", "T", "m2_trigger_percent")
LOCK_SHA = {
    "pv01": "cfea3462a5696fed658bdde4702f6eb769bd56579e54a5c49c3a4d2dc66510b8",
    "pv03": "9a9ff0b6623df1ee85cb69c0e3b5fa84b0a8088d898efbc9b9f9c9d02cd97f59",
    "pv08": "7dd7712af94b877430da38e4a8fb1a8252ef41b540d0a73a731e30789ed07763",
}
SAMPLE_SHA = {
    "pv01": "bdedad9c96f21f288f7b70643aa5775a415ef1a1676abe7cbc321335f5d92289",
    "pv03": "de6ce4ae85c2f71af039b3ac4740bcbaf9ab1db621c94efb924d2c523d0e0020",
    "pv08": "f649e4256106b1d2c54872a70b2485d98c66de1334bea54ebbbb7ed5fc9144b9",
}
SCAN = {
    "omega": (0.50, 0.625, 0.75, 0.875, 1.0),
    "q_b": (0.85, 0.90, 0.95, 0.975, 0.99),
    "lambda_pos": (0.0, 0.20, 0.40, 0.60, 0.80),
    "gf_radius": (4, 6, 8, 10, 12),
}


def methods_for(args: argparse.Namespace) -> dict[str, final.CorePVFinalConfig]:
    base = final.LOCKED_CONFIG
    if args.mode == "ablation":
        methods = {
            "M1_Only": replace(base, enable_m2=False, refiner="none", m3_mode="bilinear"),
            "M1_M2": replace(base, refiner="none", m3_mode="bilinear"),
            FINAL: base,
        }
        if args.include_sa_gf:
            methods["SA_GF_Mid_Mean"] = replace(base, m3_mode="sa_gf", sa_gf_feat="mid_64", sa_gf_agg="mean")
            methods["SA_GF_Mid_Max"] = replace(base, m3_mode="sa_gf", sa_gf_feat="mid_64", sa_gf_agg="max")
            methods["SA_GF_Last_Mean"] = replace(base, m3_mode="sa_gf", sa_gf_feat="last_64", sa_gf_agg="mean")
        if args.include_pbdc:
            methods["PBDC_v2"] = replace(base, refiner="pbdc_v2")
        if args.include_last_layer:
            methods["LastLayer_GF"] = replace(base, feature_mode="last_layer")
        return methods
    methods = {FINAL: base}
    if args.mode == "sensitivity":
        for param in args.sensitivity_params:
            for value in args.values if args.values is not None else SCAN[param]:
                if param == "gf_radius":
                    if not float(value).is_integer():
                        raise ValueError("gf_radius scan values must be integers")
                    value = int(value)
                if value != getattr(base, param):
                    methods[f"{param}={value:g}"] = replace(base, **{param: value})
    return methods


def split_protocol(spec: protocol.Dataset, args: argparse.Namespace, anchor: dict | None) -> tuple:
    lock = getattr(args, f"{spec.key}_lock")
    lock_sha = sha256_file(lock)
    if lock_sha != LOCK_SHA[spec.key]:
        raise ValueError(f"{spec.name}: split lock SHA-256 differs from the archived protocol")
    query, by_id, episodes = protocol.load_protocol(spec, lock)
    manifest = None
    if anchor is not None:
        if spec.key == "pv08":
            subset = args.pv08_subset
            picked = (protocol._locked_pv08(query, episodes, lock, subset) if subset.is_file()
                      else protocol.original.stratified_queries(query))
        else:
            subset = protocol.OUTPUT / f"{spec.key}_100q_subset.json"
            picked = ([by_id[row["id"]] for row in read_json(subset)["queries"]] if subset.is_file()
                      else protocol.sample_queries(query, seed=42))
        manifest = protocol._manifest(spec, picked, query, lock, episodes)
        digest = sha256_json(manifest)
        if (anchor["query_count"] != 100 or anchor["manifest_sha256"] != digest
                or sha256_json(anchor["manifest"]) != digest or digest != SAMPLE_SHA[spec.key]):
            raise ValueError(f"{spec.name}: ordered query and support manifest differs from GF closure")
        query = picked
    return query, by_id, {k: episodes[k] for k in args.shots}, lock_sha, manifest


def pinned_source(path: Path) -> Path:
    """Reuse an exact encoder worktree or populate a new one without switching existing worktrees."""
    local = ROOT.parent / "codex运行文件" / "dinov3"
    if not path.exists() and local.is_dir():
        path = local
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="dinov3_stage_", dir=path.parent) as temporary:
            staged = Path(temporary) / "source"
            try:
                subprocess.run(["git", "init", "--quiet", str(staged)], check=True)
                subprocess.run(["git", "-C", str(staged), "fetch", "--quiet", "--depth=1",
                                DINOV3_REPO_URL, PINNED_COMMIT], check=True)
                subprocess.run(["git", "-C", str(staged), "switch", "--quiet", "--detach", PINNED_COMMIT], check=True)
            except (OSError, subprocess.CalledProcessError) as error:
                raise FileNotFoundError("Provide an existing pinned DINOv3 source with --source-dir or enable "
                                        "access to the encoder repository for feature extraction") from error
            staged.rename(path)
    if not (path / ".git").is_dir() or not (path / "dinov3/hub/backbones.py").is_file():
        raise ValueError(f"Expected a complete DINOv3 worktree at {path}")
    revision = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    if revision != PINNED_COMMIT:
        raise ValueError(f"{path} is at {revision}. Supply a separate source at {PINNED_COMMIT}.")
    return path.resolve()


def feature_files(spec: protocol.Dataset, records: list[dict], args: argparse.Namespace, subset_root: Path,
                  methods: dict) -> tuple[dict[str, Path], dict]:
    keys = {key for cfg in methods.values() for key in final.FEATURE_KEYS[cfg.feature_mode]}
    if any(cfg.refiner == "guided_filter" and cfg.m3_mode == "sa_gf" and cfg.sa_gf_feat == "mid_64"
           for cfg in methods.values()):
        keys.add("mid_64")
    cache = args.cache_root / spec.key
    sources = [*args.cache_source, ANCHOR.parent / "features", protocol.OUTPUT / "features",
               protocol.OUTPUTS / "frontend_closure_100q" / "features", protocol.original.OUTPUT / "features"]
    paths = {}
    missing = []
    for row in records:
        rid = row["id"]
        dest = protocol.feat_file_path(cache, rid)
        candidates = [dest, *(source / part / dest.name for source in sources for part in ("", spec.key, spec.folder))]
        for candidate in dict.fromkeys(candidates):
            if candidate.is_file():
                payload = load_features(candidate)
                if keys <= protocol._valid_features(payload).keys():
                    paths[rid] = candidate
                    break
        else:
            missing.append(row)
    ready = len(paths)
    extraction = {}
    if missing:
        weights = resolve_dinov3_weights(args.weights)
        weights_sha = sha256_file(weights)
        if not weights_sha.startswith(EXPECTED_WEIGHT_SHA_PREFIX):
            raise ValueError(f"Unexpected DINOv3 weights SHA-256 {weights_sha}")
        source = pinned_source(args.source_dir)
        extraction = protocol.stage_features(spec, missing, subset_root, cache, sources,
                                             source, weights, args.device)
        extraction.update(encoder_commit=PINNED_COMMIT, weights_sha256=weights_sha)
        for row in missing:
            paths[row["id"]] = protocol.feat_file_path(cache, row["id"])
    return paths, {"cache_hits": ready, "required_images": len(records), "stage": extraction}


def load_features(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def scene_metrics(spec: protocol.Dataset, records: list[dict], evaluations: list[dict]) -> dict:
    if spec.key == "pv08":
        return {}
    result = aggregate_episodes_unified(evaluations, expected_episodes=len(evaluations))["scenes"]
    if spec.legacy_scene_metrics:
        for scene, row in result.items():
            images = [ep["images"][record["id"]] for ep in evaluations for record in records
                      if record["scene_type"] == scene]
            for metric in ("dice", "iou", "bf1_1px", "boundary_f1"):
                row[metric] = float(np.mean([image[metric] for image in images]))
    return result


def selected_visual_ids(records: list[dict]) -> set[str]:
    groups = {}
    for row in sorted(records, key=lambda row: row["id"]):
        groups.setdefault((row["scene_type"], protocol._small(row)), row["id"])
    return set(groups.values())


def render(path: Path, rgb: np.ndarray, truth: np.ndarray, p1: np.ndarray, p2: np.ndarray, mask: np.ndarray) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(14, 3.9), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 4)
    colors = (("#20e148", "TP"), ("#ff2828", "FP"), ("#2260ff", "FN"))
    overlay = rgb.copy()
    positive = truth > 0
    for region, color in zip((positive & mask, ~positive & mask, positive & ~mask),
                             ((32, 225, 72), (255, 40, 40), (34, 96, 255))):
        overlay[region] = (0.45 * rgb[region] + 0.55 * np.asarray(color)).round().astype(np.uint8)
    axes[0].imshow(rgb)
    if positive.any() and not positive.all():
        axes[0].contour(positive, levels=[0.5], colors=["#39ff14"], linewidths=0.75)
    axes[1].imshow(p1, cmap="inferno", vmin=0, vmax=1)
    axes[2].imshow(p2, cmap="inferno", vmin=0, vmax=1)
    axes[3].imshow(overlay)
    for ax, title in zip(axes, ("RGB + GT", "M1 probability", "M2 probability", "Final mask")):
        ax.set_title(title)
        ax.set_axis_off()
    fig.subplots_adjust(bottom=0.10, top=0.88, wspace=0.04)
    fig.legend(handles=[Patch(color=color, label=name) for color, name in colors],
               loc="lower center", ncol=3, frameon=False)
    fig.savefig(path, dpi=150)
    fig.clear()


@torch.inference_mode()
def evaluate_method(spec: protocol.Dataset, label: str, cfg: final.CorePVFinalConfig, k: int,
                    episodes: list[dict], records: list[dict], paths: dict, rgb: dict, native: dict,
                    args: argparse.Namespace, pool: ThreadPoolExecutor) -> dict:
    pipeline = final.CorePVFinalPipeline(cfg, device=args.device)
    evals, calibration, visuals = [], [], []
    elapsed = 0.0
    query_ids = [row["id"] for row in records]
    visualize = selected_visual_ids(records) if args.save_visuals and label == FINAL else set()
    for ep in episodes:
        sid = ep["support_ids"]
        start = time.perf_counter()
        fitted = pipeline.fit_support([{"features": load_features(paths[rid]), "mask": native[rid]} for rid in sid])
        sync(args.device)
        elapsed += time.perf_counter() - start
        predictions = {}
        triggered = 0
        for first in range(0, len(query_ids), 16):
            batch = query_ids[first:first + 16]
            start = time.perf_counter()
            jobs = []
            frontends = {}
            use_gpu_sa_gf = (
                cfg.refiner == "guided_filter" and cfg.m3_mode == "sa_gf" and args.device == "cuda"
            )
            outputs = []
            for rid in batch:
                feats = load_features(paths[rid])
                semantic, recovered, diagnostic = pipeline.frontend(feats)
                probability = final.probability_512(recovered)
                mid_feat = feats.get("mid_64")
                last_feat = feats.get(final.FEATURE_KEYS[cfg.feature_mode][1])
                triggered += int(diagnostic["m2_triggered"])
                if ep["episode"] == 0 and rid in visualize:
                    frontends[rid] = final.probability_512(semantic), probability
                if use_gpu_sa_gf:
                    outputs.append(
                        final.run_m3_guided_refinement(
                            probability,
                            rgb[rid],
                            cfg,
                            query_mid_64=mid_feat.to(device=args.device) if mid_feat is not None else None,
                            query_last_64=last_feat.to(device=args.device) if last_feat is not None else None,
                        )
                    )
                else:
                    jobs.append((probability, rgb[rid], cfg, mid_feat, last_feat))
            if not use_gpu_sa_gf:
                outputs = list(pool.map(
                    lambda job: final.run_m3_guided_refinement(
                        job[0], job[1], job[2], query_mid_64=job[3], query_last_64=job[4]
                    ),
                    jobs,
                ))
            sync(args.device)
            elapsed += time.perf_counter() - start
            for rid, (probability, mask) in zip(batch, outputs):
                if not np.isfinite(probability).all():
                    raise ValueError(f"{spec.name} {label}: nonfinite probability for {rid}")
                predictions[rid] = mask
                if rid in frontends:
                    path = args.output_dir / "visuals" / spec.key / f"K{k}" / f"{rid}.png"
                    record = records[first + batch.index(rid)]
                    render(path, rgb[rid], record["mask"], *frontends[rid], mask)
                    visuals.append(path.relative_to(args.output_dir).as_posix())
        # The locked seven metrics depend on the binary output. Passing it twice also
        # avoids retaining probability arrays solely for the evaluator's unused max_prob.
        evals.append(evaluate_episode_unified(records, predictions, predictions))
        calibration.append({"episode": ep["episode"], "support_ids": sid, **asdict(fitted),
                            "m2_trigger_percent": 100 * triggered / len(records)})
        print(f"{spec.name} {label}, K={k}, episode {ep['episode']}, {len(records)} queries", flush=True)

    metrics, _ = protocol._aggregate(spec, evals, records, elapsed * 1000 / (len(records) * len(episodes)))
    return {
        "metrics": metrics, "episodes": calibration,
        "diagnostics": {name: float(np.mean([entry[name] for entry in calibration])) for name in DIAGNOSTICS},
        "scenes": scene_metrics(spec, records, evals), "visuals": visuals,
    }


def verify_shot(result: dict, archived: dict) -> dict:
    values = result["metrics"]
    expected = archived["methods"][ANCHOR_METHOD]
    differences = {key: abs(values[key] - expected[key]) for key in QUALITY}
    worst = max(differences.values())
    if not np.isfinite(worst):
        raise ValueError("Regression comparison produced a nonfinite difference")
    return {"status": "passed" if worst <= TOLERANCE else "failed", "max_abs_diff": worst,
            "abs_diffs": differences, "threshold": TOLERANCE,
            "anchor": {key: expected[key] for key in QUALITY}}


def run_dataset(spec: protocol.Dataset, args: argparse.Namespace, methods: dict, essd: Path,
                anchor: dict | None, pool: ThreadPoolExecutor) -> dict:
    picked, by_id, episodes, lock_sha, manifest = split_protocol(spec, args, anchor)
    query_ids = [row["id"] for row in picked]
    support_ids = sorted({rid for eps in episodes.values() for ep in eps for rid in ep["support_ids"]})
    records = [by_id[rid] for rid in query_ids + support_ids]
    subset_root = essd / spec.folder
    missing = [row["id"] for row in records
               if any(not (subset_root / row[key]).is_file() for key in ("image_rel", "label_rel"))]
    base = {
        "schema": SCHEMA, "mode": args.mode, "dataset": spec.key, "name": spec.name, "split_lock_sha256": lock_sha,
        "query_count": len(picked), "site_count": len({row["site"] for row in picked}),
        "small_count": sum(map(protocol._small, picked)), "scene_counts": dict(Counter(row["scene_type"] for row in picked)),
        "manifest_sha256": sha256_json(manifest) if manifest is not None else None,
        "manifest": manifest, "protocol": protocol._metric_protocol(spec),
    }
    if missing:
        message = f"{len(missing)}/{len(records)} locked image/label pairs absent under {subset_root}"
        print(f"{spec.name} pending. {message}", flush=True)
        return {**base, "status": "pending", "reason": message, "missing_ids": missing}
    try:
        paths, features = feature_files(spec, records, args, subset_root, methods)
    except FileNotFoundError as error:
        if args.mode != "verify_100q":
            raise
        return {**base, "status": "pending", "reason": str(error)}
    rgb, masks, native = protocol._geometry(spec, subset_root, records, set(query_ids), set(support_ids))
    evaluation = [{**row, "mask": masks[row["id"]]} for row in picked]
    print(f"{spec.name} lock SHA-256 {lock_sha} | manifest SHA-256 {base['manifest_sha256'] or 'full split'}",
          flush=True)
    shots = {}
    for k, eps in episodes.items():
        grouped = {label: evaluate_method(spec, label, cfg, k, eps, evaluation, paths, rgb, native, args, pool)
                   for label, cfg in methods.items()}
        shots[str(k)] = {"methods": grouped}
        if anchor is not None:
            shots[str(k)]["regression"] = verify_shot(grouped[FINAL], anchor["shots"][str(k)])
    failed = any(row.get("regression", {}).get("status") == "failed" for row in shots.values())
    return {**base, "status": "failed" if failed else "passed" if anchor is not None else "complete",
            "configurations": {label: asdict(cfg) for label, cfg in methods.items()},
            "features": features, "shots": shots}


def table(labels: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(labels) + " |", "| " + " | ".join("---" for _ in labels) + " |",
            *["| " + " | ".join(row) + " |" for row in rows], ""]


def regression_table(results: list[dict]) -> list[str]:
    return table(["Dataset", "K", "Queries", "Max abs diff", "Status"], [
        [data["name"], k, str(data["query_count"]), f"{regression['max_abs_diff']:.9g}", regression["status"]]
        for data in results if data["status"] != "pending"
        for k, shot in data["shots"].items() if (regression := shot.get("regression"))
    ] + [[data["name"], "—", str(data["query_count"]), "—", "Pending assets"] for data in results
         if data["status"] == "pending"])


def save_report(args: argparse.Namespace, report_rows: list[dict], anchor_sha: str | None) -> None:
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
    lines = [f"# CorePV-Final {args.mode}", "",
             f"Device {hardware}. Guided Filter workers {args.num_workers}.",
             "Latency includes synchronized inference, cache reads and support fitting. "
             "It excludes backbone extraction, scoring and optional PNG rendering.", ""]
    if args.mode == "verify_100q":
        lines += [f"GF closure anchor SHA-256 `{anchor_sha}`. Acceptance threshold `{TOLERANCE:g}` "
                  "for each of the seven quality metrics.", "", *regression_table(report_rows)]
    for data in report_rows:
        lines += [f"## {data['name']}", "",
                  f"{data['query_count']} queries, {data['site_count']} sites, {data['small_count']} small targets.",
                  data["protocol"], "", f"Split SHA-256 `{data['split_lock_sha256']}`.", ""]
        if data["manifest_sha256"]:
            lines += [f"Manifest SHA-256 `{data['manifest_sha256']}`.", ""]
        if data["status"] == "pending":
            lines += [f"Pending. {data['reason']}.", ""]
            continue
        lines += table(["K", "Method", *protocol.METRICS.values()], [
            [k, label, *(protocol._format_value(row["metrics"][key], key, False) for key in METRICS)]
            for k, shots in data["shots"].items() for label, row in shots["methods"].items()
        ])
        lines += ["### Calibration and M2 activation", ""]
        lines += table(["K", "Method", "mu_fg", "mu_bg", "Margin", "b", "T", "M2 trigger %"], [
            [k, label, *(f"{row['diagnostics'][key]:.4f}" for key in DIAGNOSTICS)]
            for k, shots in data["shots"].items() for label, row in shots["methods"].items()
        ])
        if data["dataset"] != "pv08":
            lines += ["### Scene breakdown", ""]
            lines += table(["K", "Scene", "Queries", "Sites", "Method", "Dice", "IoU", "BF1@1", "BF1@2"], [
                [k, scene, str(int(stats["count"])), str(int(stats["sites"])), label,
                 *(f"{stats[metric]:.4f}" for metric in ("dice", "iou", "bf1_1px", "boundary_f1"))]
                for k, shots in data["shots"].items() for label, row in shots["methods"].items()
                for scene, stats in row["scenes"].items()
            ])
    protocol._save_report(args.output_dir / "summary_report.md", "\n".join(lines))


def write_metrics(output: Path, result: dict) -> None:
    path = output / f"{result['dataset']}_metrics.json"
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def ensure_output(args: argparse.Namespace) -> None:
    for path in args.output_dir.glob("*_metrics.json"):
        existing = read_json(path)
        if existing.get("schema") != SCHEMA or existing.get("mode") != args.mode:
            raise ValueError(f"Use a separate output directory to preserve {path}")
    report = args.output_dir / "summary_report.md"
    if report.is_file() and not report.read_text(encoding="utf-8").startswith(f"# CorePV-Final {args.mode}\n"):
        raise ValueError(f"Use a separate output directory to preserve {report}")
    candidates = (args.output_dir.resolve(), args.cache_root.resolve(), args.source_dir.resolve())
    root = protocol.OUTPUTS.resolve()
    official = OUTPUT.resolve()
    for path in candidates:
        if path == root:
            raise ValueError(f"Use a dedicated output directory under {root}")
        if path.is_relative_to(root) and not path.is_relative_to(official):
            historical_parent = root / path.relative_to(root).parts[0]
            if historical_parent.exists():
                raise ValueError(f"Use a new output location outside historical assets at {historical_parent}")
    args.output_dir.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    names = tuple(spec.key for spec in protocol.DATASETS)
    parser.add_argument("--datasets", nargs="+", choices=names, default=names)
    parser.add_argument("--shots", nargs="+", type=int, choices=protocol.SHOTS, default=protocol.SHOTS)
    parser.add_argument("--mode", choices=("verify_100q", "full", "ablation", "sensitivity"), default="verify_100q")
    parser.add_argument("--include-pbdc", action="store_true")
    parser.add_argument("--include-last-layer", action="store_true")
    parser.add_argument("--include-sa-gf", action="store_true")
    parser.add_argument("--sensitivity-params", choices=tuple(SCAN), nargs="+", default=tuple(SCAN))
    parser.add_argument("--values", nargs="+", type=float, help="Override the grid for one sensitivity parameter")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-visuals", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--essd-root", type=Path)
    parser.add_argument("--cache-root", type=Path, default=OUTPUT / "features")
    parser.add_argument("--cache-source", type=Path, action="append", default=[])
    parser.add_argument("--source-dir", type=Path, default=OUTPUT / "dinov3_source")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--anchor", type=Path, default=ANCHOR)
    parser.add_argument("--pv01-lock", type=Path, default=protocol.PV01_LOCK)
    parser.add_argument("--pv03-lock", type=Path, default=protocol.PV03_LOCK)
    parser.add_argument("--pv08-lock", type=Path, default=protocol.PV08_LOCK)
    parser.add_argument("--pv08-subset", type=Path, default=protocol.PV08_SUBSET)
    args = parser.parse_args(argv)
    if args.num_workers < 1:
        parser.error("--num-workers must be positive")
    if args.values is not None and (args.mode != "sensitivity" or len(args.sensitivity_params) != 1):
        parser.error("--values requires sensitivity mode and exactly one --sensitivity-params entry")
    if (args.include_pbdc or args.include_last_layer or args.include_sa_gf) and args.mode != "ablation":
        parser.error("--include-pbdc, --include-last-layer, and --include-sa-gf require ablation mode")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a CUDA-enabled runtime or pass --device cpu.")
    args.shots = sorted(set(args.shots))
    torch.set_num_threads(1 if args.device == "cuda" else min(args.num_workers, 8))
    ensure_output(args)
    essd = args.essd_root if args.essd_root is not None else protocol.resolve_essd_root()
    anchor = {}
    anchor_sha = None
    if args.mode == "verify_100q":
        archived = read_json(args.anchor)
        if archived.get("smoke") is not False:
            raise ValueError("Regression requires the full GF closure anchor")
        anchor_sha = sha256_file(args.anchor)
        anchor = {data["dataset"]: data for data in archived["datasets"]}
        if missing := set(args.datasets) - anchor.keys():
            raise ValueError(f"GF closure anchor is missing {', '.join(sorted(missing))}")
    methods = methods_for(args)
    results = []
    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        for spec in protocol.DATASETS:
            if spec.key in args.datasets:
                result = run_dataset(spec, args, methods, essd, anchor[spec.key] if anchor else None, pool)
                result.update(device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                              workers=args.num_workers, gf_anchor_sha256=anchor_sha)
                results.append(result)
                write_metrics(args.output_dir, result)
                save_report(args, results, anchor_sha)
    print(f"Summary saved to {args.output_dir / 'summary_report.md'}", flush=True)
    if args.mode == "verify_100q":
        print("\n".join(regression_table(results)), flush=True)
        return int(any(data["status"] == "failed" for data in results)
                   or not any(data["status"] == "passed" for data in results))
    return int(any(data["status"] != "complete" for data in results))


if __name__ == "__main__":
    raise SystemExit(main())

