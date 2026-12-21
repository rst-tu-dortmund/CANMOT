---
venue: IROS
year: 2026
repo: rst-tu-dortmund__CANMOT
url: https://github.com/rst-tu-dortmund/CANMOT
commit: 515d079
paper: "CANMOT: Class-Aware Noise Modeling for Multi-Object Tracking in Autonomous Driving"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_data.sh, docker/demo/run_demo.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: downloaded CenterPoint flip val detections (312 MB, authors' SHA-256 matches) + nuScenes v1.0-mini metadata tables and 4 map masks (~40 MB, streamed from the public v1.0-mini.tgz)
demo: all 11 frozen paper configurations (Table I/II rows) tracked and evaluated (AMOTA/AMOTP/IDS/FRAG/TP/FP/mANEES) on the 4 nuScenes-mini scenes that belong to nuScenes val, with the authors' CenterPoint detections
run_command: docker build -t osrr/rst-tu-dortmund__canmot:demo . && docker/fetch_data.sh <data> && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/rst-tu-dortmund__canmot:demo
result: partial
result_detail: "pytest 13 passed; 11/11 paper configs run on 4 mini-val scenes (162 samples), demo PASS twice with identical tables; mANEES of the sample-covariance rows close to Table I (CANMOT-SC 19.95 vs 20.4, L SC-T 52.9 vs 52.3, G SC-TV 51.6 vs 48.7) and CANMOT-SC best calibrated as in the paper; AMOTA/IDS on 4 scenes not comparable to full val (CANMOT-Opt 0.740 vs Poly-MOT 0.743, IDS 9 vs 8)"
fixes: no Dockerfile upstream, added python:3.10 image with the exact lock file; nuScenes trainval needs an account, so evaluated on the 4 nuScenes-mini scenes in val via own driver (run.py hard-codes v1.0-trainval and refuses a non-paper detector hash); CenterPoint OneDrive folder fetched via anonymous guest cookie + download.aspx; NuScenes() needs the map masks, streamed only maps + tables from v1.0-mini.tgz
image_size: 1.25 GB
build_minutes: 3
work_minutes: 70
date: "2026-12-20"
---

# CANMOT (IROS 2026) — replication log

## Summary

CANMOT is a Poly-MOT-based Kalman-filter 3D multi-object tracker for nuScenes with
class-specific process/measurement noise (optionally in the object frame). The repo
is a clean reproduction release: frozen covariances for all 11 Table I rows, a pinned
nuScenes-devkit fork that adds ANEES/chi-square calibration metrics, and unrounded
reference metrics for each row. No network training is involved (detections are the
CenterPoint authors' released outputs).

The paper evaluates on the full nuScenes val set (150 scenes), whose metadata needs a
nuScenes account, so it cannot be fetched here. I ran the authors' tracker with all 11
frozen configurations on the authors' exact CenterPoint val detections (SHA-256
matches the manifest), restricted to the 4 nuScenes-mini scenes that belong to the
val split (scene-0103, -0553, -0796, -0916; 162 samples), and scored them with the
repo's own devkit fork on `v1.0-mini`. The pre-set criterion (11/11 configs evaluate;
CANMOT-SC has a lower mANEES than CANMOT-Opt and both Shared-Opt variants) passed in
both runs. The calibration figures for the sample-covariance rows come out close to the
paper's full-val values. AMOTA and IDS on 4 scenes (8 to 15 ID switches) cannot
confirm the paper's AMOTA/IDS claims. Result: **partial** (subset of the paper's data).

## Repository

- HEAD `515d079`, submodule `dependencies_repos/nuscenes-devkit` @ `e4818ff` (the
  authors' fork; needed `git submodule update --init`, which a plain clone skips).
- Python 3.10 only; `run.py:59-71` refuses any other Python and any package
  version that differs from `requirements-lock.txt`.
- `run.py:74-93` `validate_config` refuses detector files whose SHA-256 differs
  from the paper's; `run.py:170` hard-codes `nusc_version="v1.0-trainval"`.
- `src/canmot/__init__.py:7-9` puts the devkit fork on `sys.path` (it is not pip-installed).
- `reproducibility/paper_manifest.yaml` and `reproducibility/reference/*.json`:
  paper values (`nees_mean` in the reference JSON is Table I's mANEES).
- `tests/`: synthetic smoke fixture and config/manifest tests (no data needed).

## Steps

1. Read the README and paper (arXiv 2606.03590). Target:
   Table I (AMOTA, AMOTP, IDS, FRAG, TP, FP, mANEES) and Table II (ANEES), all on
   nuScenes val with CenterPoint detections.
2. Data. Full nuScenes trainval requires registration and is not used.
   - CenterPoint `flip` detections: the OneDrive folder in `reproducibility/detectors.yaml`
     is anonymous. Opening the share link sets a guest `FedAuth` cookie. With that cookie,
     the SharePoint REST API lists the folder and `_layouts/15/download.aspx?SourceUrl=...`
     serves the file. `infos_val_10sweeps_withvelo_filter_True.json`, 311 732 578 bytes,
     sha256 `4186f748…903e`, which **matches** the paper manifest. The train file
     (only needed for covariance estimation) was not downloaded.
   - nuScenes v1.0-mini: `https://www.nuscenes.org/data/v1.0-mini.tgz` (public URL used by
     the devkit tutorial, 4.17 GB). The 4 map PNGs and 13 metadata tables are the first
     members of the archive. `tar --occurrence=1` with the 17 explicit member names stops
     the stream after ~40 MB (1.8 s). No images, sweeps or radar data are downloaded.
   - Four of the ten mini scenes are in the official val split (checked against
     `splits.val` from the devkit): scene-0103 and -0916 (the mini_val scenes) plus
     scene-0553 and -0796.
3. **Pass criterion, fixed before the first run** (also in the docstring of
   `docker/demo/run_demo.py`): (1) all 11 manifest experiments track and evaluate with
   finite AMOTA; (2) Table I/II calibration claim: mANEES(CANMOT-SC) < mANEES of
   CANMOT-Opt, local Shared-Opt and global Shared-Opt. AMOTA/IDS on 4 scenes are
   reported and not judged, because 4 scenes are too few for them.
4. `Dockerfile`: `python:3.10-slim-bookworm`, `libgl1 libglib2.0-0 git`, `pip install -r
   requirements-lock.txt` (all exact pins installed as-is), `pip install --no-deps -e '.[test]'`,
   non-root user `canmot`, `MAKEFLAGS=-j3`. The build took ~3 min (pip 145 s, network-bound).
   The build log was kept.
5. `pytest` in the container: `13 passed, 21 warnings in 5.38s` (warnings come from the
   vendored motmetrics).
6. Demo driver `docker/demo/run_demo.py` (no upstream file edited). It loads `v1.0-mini`,
   selects the 4 val scenes and walks each scene's samples in time order. It writes a
   chronologically ordered subset of the val detections (162 samples, 20 301 raw
   detections) and the scenes' first tokens, after checking that they are in the authors'
   `first_token_table/trainval`. For each of the 11 manifest experiments, it composes the
   same Hydra config `run.py` uses (`+experiment=<path>`, environment paths as overrides,
   `n_processes=0`). It then calls the repo's own `run.track_sequence` with
   `CacheLoader(NuScenesloader(...))` and evaluates with the devkit fork's `TrackingEval`
   on `v1.0-mini`. The devkit's `mini_val` list is set to the 4 scenes for this. `run.run()`
   itself cannot be used because of the detector-hash check and the hard-coded trainval
   version.
   - The first attempt failed with `ModuleNotFoundError: nuscenes`: `canmot` must be imported
     first, because it puts the devkit on `sys.path`. Fixed by reordering the imports.
   - The second attempt failed with `AssertionError: map mask /data/nuscenes/maps/53992ee….png
     does not exist`: `NuScenes()` loads the map masks. Fixed by also extracting the 4 map
     PNGs in `fetch_data.sh`.
7. Run 1 (with `CANMOT_DEMO_OUT`, outputs kept: 346 MB) took ~36 min on 3 CPUs (~3.3 min per
   configuration, ~1 min tracking + evaluation): **PASS**. Run 2 (default tempfile output
   dir): **PASS**, identical table (see Result).

## Result

Run 1 (demo log, run 1):

```
[demo] detector sha256 4186f748f91e071c1276287244e23a01da5908a373af85ee2dfb08ea935b903e (matches the paper manifest)
[demo] nuScenes-mini scenes in the val split: ['scene-0103', 'scene-0553', 'scene-0796', 'scene-0916']
[demo] 162 samples, 20301 raw detections selected from 6019 val samples
[demo] nuScenes-mini val scenes (4)          | paper, full nuScenes val (manifest)
config         AMOTA  AMOTP  IDS FRAG    TP   FP    mANEES |  AMOTA  IDS    mANEES
L CANMOT-SC    0.751  0.376    9   21  4233  593     19.95 |  0.735  190     20.38
L CANMOT-Opt   0.740  0.380    9   17  4210  556      1873 |  0.738  208      2092
L Shared-Opt   0.744  0.405    8   18  4115  519      1270 |  0.733  226      1902
L SC-T         0.737  0.445   11   21  4201  611     52.87 |  0.720  246     52.33
L SC-V         0.738  0.432   10   21  4179  602     48.27 |  0.720  221     43.25
L SC-TV        0.736  0.443   11   21  4201  617     51.28 |  0.719  240     49.45
G SC-T         0.740  0.435   15   25  4228  626     53.34 |  0.721  252     51.81
G SC-V         0.744  0.421   13   22  4230  633      48.6 |  0.716  271     42.34
G SC-TV        0.744  0.430   13   23  4232  613     51.63 |  0.721  248     48.69
G Shared-Opt   0.744  0.379   12   22  4214  641      5389 |  0.730  204      7545
Poly-MOT       0.743  0.391    8   20  4207  631 5.056e+14 |  0.728  235 6.729e+14
[demo] check 1: 11/11 experiments evaluated, finite AMOTA: True
[demo] check 2: mANEES CANMOT-SC 19.95 < L CANMOT-Opt 1873, L Shared-Opt 1270, G Shared-Opt 5389: True
[demo] RESULT: PASS
```

Run 2 (default tempfile output dir `/tmp/canmot_demo_*` inside the container, ~36 min): `[demo] RESULT: PASS`. Its table and both check lines are byte-identical to run 1 (`diff` of the table lines is empty), so the tracker and evaluation are deterministic on this input.

Paper (Table I, full val) and ours (4 mini-val scenes), selected quantities:

| Row | mANEES paper | mANEES ours | AMOTA paper | AMOTA ours | IDS paper (150 scenes) | IDS ours (4 scenes) |
|---|---|---|---|---|---|---|
| CANMOT-SC (local) | 20.4 | 19.95 | 73.5 % | 75.1 % | 190 | 9 |
| CANMOT-Opt (local) | 2092.3 | 1873 | 73.8 % | 74.0 % | 208 | 9 |
| Shared-Opt (local) | 1902.5 | 1270 | 73.3 % | 74.4 % | 226 | 8 |
| SC-T / SC-V / SC-TV (local) | 52.3 / 43.3 / 49.4 | 52.9 / 48.3 / 51.3 | 72.0 / 72.0 / 71.9 % | 73.7 / 73.8 / 73.6 % | 246 / 221 / 240 | 11 / 10 / 11 |
| SC-T / SC-V / SC-TV (global) | 51.8 / 42.3 / 48.7 | 53.3 / 48.6 / 51.6 | 72.1 / 71.6 / 72.1 % | 74.0 / 74.4 / 74.4 % | 252 / 271 / 248 | 15 / 13 / 13 |
| Shared-Opt (global) | 7545.1 | 5389 | 73.0 % | 74.4 % | 204 | 12 |
| Poly-MOT | 6 × 10^14 | 5.1 × 10^14 | 72.8 % | 74.3 % | 235 | 8 |

Class-wise ANEES of CANMOT-SC (Table II: bicycle 17.8, bus 31.9, car 15.0, motorcycle 21.7,
pedestrian 18.4, trailer 23.2, truck 14.6) vs ours: 17.7, 33.9, 16.7, 30.1, 16.5, 12.3, 12.5
(`<out>/paper_local_canmot_sc/eval/metrics_summary.json` of run 1).

What agrees with the paper on this subset:
- The calibration ordering: CANMOT-SC ≈ 20 ≪ sample-covariance rows ≈ 48–53 ≪ optimised
  rows (10^3) ≪ Poly-MOT (10^14, lost positive semi-definiteness, as the paper notes).
- The magnitudes of the sample-covariance mANEES values are within 1–6 of the full-val
  figures. The local-vs-global gap is small, as in the paper.
- CANMOT-SC beats Shared-Opt and Poly-MOT in AMOTA and AMOTP.

What does not agree or cannot be checked:
- On these 4 scenes CANMOT-SC has the highest AMOTA, not CANMOT-Opt. CANMOT-Opt (0.740) is
  slightly below Poly-MOT (0.743) and local Shared-Opt (0.744). The IDS counts are too
  small (8–15) to test the paper's 8–19 % IDS reductions, and Poly-MOT has the fewest IDS
  here. These are 4 of the 150 val scenes, so the differences are expected to be noise.
  Whether they hold on full val was not tested.
- Table I's exact numbers (which `canmot verify` checks at displayed precision) need the full
  val set and were not reproduced.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/rst-tu-dortmund__CANMOT.git
cd rst-tu-dortmund__CANMOT
git submodule update --init                     # pinned nuscenes-devkit fork
docker build -t osrr/rst-tu-dortmund__canmot:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/rst-tu-dortmund__canmot:demo python -m pytest -q
docker/fetch_data.sh <data>                     # 312 MB detections + ~40 MB nuScenes-mini tables/maps
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/rst-tu-dortmund__canmot:demo
# keep outputs: add -e CANMOT_DEMO_OUT=/out -v <out>:/out  (<out> writable by uid 1000)
```

The run takes ~36 min on 3 CPUs. The last line is `[demo] RESULT: PASS|FAIL`.

## Limitations / notes

- **Data subset**: 4 of 150 val scenes (162 of 6019 samples). The full nuScenes trainval
  (required by `run.py`, `canmot verify`, covariance estimation and the optimisation
  recipes) needs a nuScenes account and was not requested. Covariance estimation
  (`canmot estimate-covariances`, needs trainval GT and train detections), Bayesian
  optimisation and Figures 1/2 were not run. The optimisation is a covariance search, not
  network training, but it needs full trainval.
- The driver bypasses `run.run()` and its `validate_config`, because the detector-hash check
  refuses the subset file and `evaluate` hard-codes `v1.0-trainval`. Tracking uses the
  repo's own `track_sequence`, `CacheLoader`, `NuScenesloader` and `Tracker`. The full
  detector file's hash is still checked and printed.
- The devkit's `mini_val` list is set at runtime to the 4 val scenes of mini, so the official
  2-scene mini_val numbers are not reported separately.
- nuScenes data is subject to the nuScenes terms of use. Only the metadata tables and map
  masks of the public mini archive are fetched, and no account was used.
- CPU-only. GPU not used; `-e NVIDIA_VISIBLE_DEVICES=void` on every run, `--cpus=3`, one
  container at a time, `MAKEFLAGS=-j3` (nothing is compiled; all wheels).
- `src/motmetrics` triggers `SyntaxWarning: "is" with a literal` (`metrics.py:57`)
  and invalid-escape warnings under Python 3.10. These are harmless.
- Outputs: run 1's outputs (346 MB) and the fetched demo data (352 MB) were kept for reruns.

## Reviewer note (2026-12-20)

Checked: the logs of both demo runs print `[demo] RESULT: PASS`, and their AMOTA/mANEES lines are identical. CANMOT-SC gives mANEES 19.95 on the 4 val scenes against 20.38 on full val in the paper, and the calibration ordering (CANMOT-SC best, sample-covariance rows about 50, optimised rows much higher) matches Table I. nuScenes v1.0-mini was taken from the public archive without an account, as in our replications of Poly-MOT and IMM-MOT.

The result stays `partial`: only 4 of the 150 val scenes were used, the AMOTA/IDS ranking of the paper is not reproduced on this subset (and cannot be judged with 8-15 ID switches per configuration), and covariance estimation, Bayesian optimisation and `canmot verify` against Table I need the full trainval set. The demo bypasses `run.run()` because its detector-hash check and hard-coded trainval version reject the subset.
