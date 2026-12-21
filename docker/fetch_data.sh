#!/usr/bin/env bash
# Fetch the public inputs of the CANMOT demo into <data>:
#   <data>/centerpoint_flip/infos_val_10sweeps_withvelo_filter_True.json
#       CenterPoint "flip" val detections (312 MB) from the public OneDrive folder
#       linked in CenterPoint issue #249 (see reproducibility/detectors.yaml);
#       checked against the SHA-256 the paper manifest records.
#   <data>/nuscenes/v1.0-mini/*.json
#   <data>/nuscenes/maps/*.png
#       nuScenes v1.0-mini metadata tables (13 files, ~33 MB) and the 4 map masks
#       (~6 MB) that NuScenes() loads. The public v1.0-mini.tgz (4.2 GB) is
#       streamed only until these 17 files are extracted; no camera images, lidar
#       sweeps or radar data are written. Use of nuScenes is subject to its terms.
# Usage: docker/fetch_data.sh <data>
set -euo pipefail
DATA=${1:?usage: $0 <data>}
mkdir -p "$DATA/centerpoint_flip" "$DATA/nuscenes"

SHARE='https://mitprod-my.sharepoint.com/:f:/g/personal/tianweiy_mit_edu/Eip_tOTYSk5JhdVtVzlXlyABDPnGx9vsnwdo5SRK7bsh8w?e=vSdija'
FILE='/personal/tianweiy_mit_edu/Documents/CenterPoint/NUSC_MODELS/nusc_results_flip/infos_val_10sweeps_withvelo_filter_True.json'
SHA='4186f748f91e071c1276287244e23a01da5908a373af85ee2dfb08ea935b903e'
DET="$DATA/centerpoint_flip/infos_val_10sweeps_withvelo_filter_True.json"

if ! echo "$SHA  $DET" | sha256sum -c --status 2>/dev/null; then
  JAR=$(mktemp)
  trap 'rm -f "$JAR"' EXIT
  # Opening the anonymous share link sets the guest cookie needed for download.aspx.
  curl -fsSL -c "$JAR" -o /dev/null "$SHARE"
  curl -fL -b "$JAR" -C - -o "$DET" \
    "https://mitprod-my.sharepoint.com/personal/tianweiy_mit_edu/_layouts/15/download.aspx?SourceUrl=$FILE"
  echo "$SHA  $DET" | sha256sum -c
fi

TABLES="attribute calibrated_sensor category ego_pose instance log map sample
        sample_annotation sample_data scene sensor visibility"
# The 4 map masks are required by NuScenes() at load time, not by the tracker.
MAPS="93406b464a165eaba6d9de76ca09f5da 53992ee3023e5494b90c316c183be829
      37819e65e09e5547b8a3ceaefba56bb2 36092f0b03a857c6a3403e25b4b7aab3"
if [ ! -f "$DATA/nuscenes/v1.0-mini/visibility.json" ] || [ ! -d "$DATA/nuscenes/maps" ]; then
  MEMBERS=()
  for m in $MAPS; do MEMBERS+=("maps/$m.png"); done
  for t in $TABLES; do MEMBERS+=("v1.0-mini/$t.json"); done
  # Maps and tables sit at the start of the archive: --occurrence makes tar stop as
  # soon as all 17 members are extracted, so only ~40 MB are actually transferred.
  # curl then ends with a broken pipe, which is expected.
  curl -sSL https://www.nuscenes.org/data/v1.0-mini.tgz \
    | tar -xz -C "$DATA/nuscenes" --occurrence=1 "${MEMBERS[@]}" || true
fi
for t in $TABLES; do
  python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$DATA/nuscenes/v1.0-mini/$t.json"
done
ls -la "$DATA/centerpoint_flip" "$DATA/nuscenes/maps" "$DATA/nuscenes/v1.0-mini"
