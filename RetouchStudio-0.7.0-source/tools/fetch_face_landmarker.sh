#!/bin/sh
# Fetch the official Google MediaPipe Face Landmarker task bundle and verify its digest.
set -eu
ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
MODEL="$ROOT/models/face_landmarker.task"
URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
mkdir -p "$ROOT/models"
if [ -f "$MODEL" ]; then
    printf '%s  %s\n' "$SHA256" "$MODEL" | sha256sum -c -
    exit 0
fi
TMP="$MODEL.tmp"
trap 'rm -f "$TMP"' EXIT HUP INT TERM
curl -fL --retry 3 "$URL" -o "$TMP"
printf '%s  %s\n' "$SHA256" "$TMP" | sha256sum -c -
mv "$TMP" "$MODEL"
echo "Verified MediaPipe Face Landmarker model: $MODEL"
