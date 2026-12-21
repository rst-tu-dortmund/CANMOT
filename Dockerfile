# CANMOT (IROS 2026) -- class-aware Kalman-filter noise modelling for 3D MOT on nuScenes.
#
# CPU only. Python 3.10 with the authors' exact requirements-lock.txt and the
# pinned nuScenes-devkit fork (git submodule dependencies_repos/nuscenes-devkit).
#
# Build (clone with --recurse-submodules, or run `git submodule update --init` first):
#   docker build -t osrr/rst-tu-dortmund__canmot:demo .
#
# Unit tests / synthetic smoke fixture (no data needed):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#       osrr/rst-tu-dortmund__canmot:demo python -m pytest -q
#
# Demo: all 11 frozen paper configurations (Table I/II rows) on the nuScenes-mini
# scenes that belong to nuScenes val, using the authors' CenterPoint val detections.
#   1) fetch data once (~312 MB detections + streams the 4.2 GB v1.0-mini.tgz,
#      keeping only its ~40 MB v1.0-mini/ metadata tables):
#        docker/fetch_data.sh <data>
#   2) run:
#        docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#            -v <data>:/data:ro osrr/rst-tu-dortmund__canmot:demo
#   The demo prints a Table-I/II style summary and `[demo] RESULT: PASS|FAIL`.
#   Optional: -e CANMOT_DEMO_OUT=/out -v <out>:/out keeps the result/metric JSONs.
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MAKEFLAGS=-j3 \
    OMP_NUM_THREADS=3 \
    NUMBA_NUM_THREADS=3

# opencv-python (pulled in by the lock file) needs libGL/libglib at import time;
# git is used by run.py/cli.py to record revisions.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/canmot
COPY requirements-lock.txt pyproject.toml ./
RUN python -m pip install -r requirements-lock.txt

COPY . .
RUN test -f dependencies_repos/nuscenes-devkit/python-sdk/nuscenes/__init__.py \
      || { echo "nuscenes-devkit submodule missing: run git submodule update --init" >&2; exit 1; } \
 && python -m pip install --no-deps -e '.[test]' \
 && useradd --create-home --uid 1000 canmot \
 && chown -R canmot:canmot /opt/canmot \
 && git config --system --add safe.directory '*'

USER canmot
CMD ["python", "docker/demo/run_demo.py"]
