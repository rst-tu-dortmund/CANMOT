"""Headless CANMOT demo: the 11 frozen paper configurations on nuScenes-mini.

Inputs (mounted at $CANMOT_DATA, default /data; see docker/fetch_data.sh):
  centerpoint_flip/infos_val_10sweeps_withvelo_filter_True.json  (authors' detector input)
  nuscenes/v1.0-mini/*.json                                      (nuScenes-mini metadata)

The full nuScenes trainval metadata (needed for the paper's complete val set)
requires a nuScenes account and is not used. Instead, the val detections are
restricted to the nuScenes-mini scenes that belong to the official val split
(scene-0103, scene-0553, scene-0796, scene-0916), each experiment is tracked with
the repository's own tracker loop (run.track_sequence) and scored with the
pinned devkit fork's TrackingEval (AMOTA/AMOTP/IDS/FRAG/TP/FP plus ANEES).

Pass criterion (fixed before the first run):
  1. every one of the 11 manifest experiments tracks and evaluates with finite AMOTA;
  2. calibration claim of Table I/II: mANEES of CANMOT-SC is lower than that of
     CANMOT-Opt, local Shared-Opt and global Shared-Opt.
AMOTA/IDS differences on 4 scenes are reported, not judged.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import runpy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CANMOT_DATA", "/data"))
DET_FULL = DATA / "centerpoint_flip" / "infos_val_10sweeps_withvelo_filter_True.json"
NUSC_ROOT = DATA / "nuscenes"
PAPER_VAL_SHA = "4186f748f91e071c1276287244e23a01da5908a373af85ee2dfb08ea935b903e"
SHORT = {
    "paper/local/canmot/sc": "L CANMOT-SC",
    "paper/local/canmot/opt": "L CANMOT-Opt",
    "paper/local/shared": "L Shared-Opt",
    "paper/local/sample/train": "L SC-T",
    "paper/local/sample/val": "L SC-V",
    "paper/local/sample/trainval": "L SC-TV",
    "paper/global/shared": "G Shared-Opt",
    "paper/global/sample/train": "G SC-T",
    "paper/global/sample/val": "G SC-V",
    "paper/global/sample/trainval": "G SC-TV",
    "paper/baseline/poly_mot": "Poly-MOT",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    # importing canmot puts the pinned devkit fork (git submodule) on sys.path
    from canmot.dataloader.cache import CacheLoader
    from canmot.dataloader.nusc_loader import NuScenesloader
    from canmot.reproducibility import load_json, load_manifest
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils import splits
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking.evaluate import TrackingEval

    run_py = runpy.run_path(str(ROOT / "run.py"))
    track_sequence = run_py["track_sequence"]

    for path in (DET_FULL, NUSC_ROOT / "v1.0-mini" / "sample.json"):
        if not path.is_file():
            print(f"[demo] missing input {path}; run docker/fetch_data.sh <data>")
            print("[demo] RESULT: FAIL")
            return 1

    det_sha = sha256(DET_FULL)
    print(f"[demo] detector sha256 {det_sha} "
          f"({'matches' if det_sha == PAPER_VAL_SHA else 'DOES NOT match'} the paper manifest)")

    nusc = NuScenes(version="v1.0-mini", dataroot=str(NUSC_ROOT), verbose=False)
    val_scenes = set(splits.val)
    scenes = [s for s in nusc.scene if s["name"] in val_scenes]
    scenes.sort(key=lambda s: s["name"])
    eval_names = [s["name"] for s in scenes]
    print(f"[demo] nuScenes-mini scenes in the val split: {eval_names}")

    with DET_FULL.open(encoding="utf-8") as stream:
        full = json.load(stream)
    first_table = set(load_json(ROOT / "data/utils/first_token_table/trainval/nusc_first_token.json"))
    ordered: dict[str, list] = {}
    first_tokens = []
    for scene in scenes:
        token = scene["first_sample_token"]
        if token not in first_table:
            raise RuntimeError(f"{scene['name']} first token not in the authors' table")
        first_tokens.append(token)
        while token:
            ordered[token] = full["results"][token]
            token = nusc.get("sample", token)["next"]
    print(f"[demo] {len(ordered)} samples, "
          f"{sum(len(v) for v in ordered.values())} raw detections selected from "
          f"{len(full['results'])} val samples")
    del full

    # Evaluate on the 4 val scenes of nuScenes-mini through the devkit's mini split.
    splits.mini_val[:] = eval_names

    manifest = load_manifest()
    out_root = os.environ.get("CANMOT_DEMO_OUT")
    workdir = Path(out_root) if out_root else Path(tempfile.mkdtemp(prefix="canmot_demo_"))
    workdir.mkdir(parents=True, exist_ok=True)
    det_path = workdir / "centerpoint_val_mini_ordered.json"
    det_path.write_text(json.dumps({"results": ordered, "meta": {}}), encoding="utf-8")
    first_path = workdir / "first_tokens.json"
    first_path.write_text(json.dumps(first_tokens), encoding="utf-8")

    rows = []
    for experiment, entry in manifest["experiments"].items():
        exp_dir = workdir / experiment.replace("/", "_")
        overrides = [
            f"+experiment={experiment}",
            f"environment_cfg.dataset_base_path={DATA}",
            f"environment_cfg.detector_base_path={DATA}",
            f"environment_cfg.logging_base_path={exp_dir}",
            f"environment_cfg.cache_path={exp_dir / 'cache'}",
            "environment_cfg.n_processes=0",
        ]
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            cfg = OmegaConf.to_container(compose(config_name="config", overrides=overrides), resolve=True)
        loader = CacheLoader(NuScenesloader(str(det_path), str(first_path), cfg),
                             cache_path=cfg["environment_cfg"]["cache_path"])
        loader.build_cache(n_processes=0)
        result_dir = exp_dir / "result"
        track_sequence(str(result_dir), 0, 0, loader, cfg.get("limit_classes"))
        metrics = TrackingEval(
            config=config_factory("tracking_nips_2019"),
            result_path=str(result_dir / "results.json"), eval_set="mini_val",
            output_dir=str(exp_dir / "eval"), verbose=False,
            nusc_version="v1.0-mini", nusc_dataroot=str(NUSC_ROOT),
        ).main()
        ref = load_json(ROOT / "reproducibility" / entry["reference"])
        rows.append((experiment, metrics, entry["expected"], ref["nees_mean"]))
        print(f"[demo] {SHORT[experiment]:13s} AMOTA={metrics['amota']:.3f} "
              f"AMOTP={metrics['amotp']:.3f} IDS={int(metrics['ids'])} "
              f"mANEES={metrics['nees_mean']:.4g}", flush=True)

    print("\n[demo] nuScenes-mini val scenes (4)          | paper, full nuScenes val (manifest)")
    print(f"{'config':13s} {'AMOTA':>6s} {'AMOTP':>6s} {'IDS':>4s} {'FRAG':>4s} {'TP':>5s} {'FP':>4s} "
          f"{'mANEES':>9s} | {'AMOTA':>6s} {'IDS':>4s} {'mANEES':>9s}")
    for experiment, m, exp, ref_nees in rows:
        print(f"{SHORT[experiment]:13s} {m['amota']:6.3f} {m['amotp']:6.3f} {int(m['ids']):4d} "
              f"{int(m['frag']):4d} {int(m['tp']):5d} {int(m['fp']):4d} {m['nees_mean']:9.4g} | "
              f"{exp['amota']:6.3f} {int(exp['ids']):4d} {ref_nees:9.4g}")

    by_id = {experiment: m for experiment, m, _, _ in rows}
    finite = all(math.isfinite(float(m["amota"])) for m in by_id.values())
    sc = by_id["paper/local/canmot/sc"]["nees_mean"]
    others = {k: by_id[k]["nees_mean"] for k in
              ("paper/local/canmot/opt", "paper/local/shared", "paper/global/shared")}
    calib = all(sc < value for value in others.values())
    print(f"\n[demo] check 1: {len(rows)}/11 experiments evaluated, finite AMOTA: {finite}")
    print(f"[demo] check 2: mANEES CANMOT-SC {sc:.4g} < "
          + ", ".join(f"{SHORT[k].strip()} {v:.4g}" for k, v in others.items()) + f": {calib}")
    print(f"[demo] outputs in {workdir}")
    passed = finite and len(rows) == 11 and calib
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
