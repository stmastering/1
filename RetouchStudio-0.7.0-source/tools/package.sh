#!/bin/sh
# Упаковка дистрибутива: Windows-EXE + runtime DLL + MediaPipe Face Landmarker + лицензии + исходники.
# Используется рантайм ONNX Runtime 1.23.2 (MIT).
set -eu
ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "${1:?usage: tools/package.sh OUTPUT_DIR}"
OUT=$(CDPATH='' cd -- "$1" && pwd)
VERSION=0.7.0
RUNTIME=1.23.2
EXE="${RETOUCH_EXE:-$ROOT/target/x86_64-pc-windows-gnu/release/retouch.exe}"
TMP=$(mktemp -d)
trap 'rm -rf -- "$TMP"' EXIT HUP INT TERM
mkdir -p "$TMP/dist/licenses" "$TMP/dist/models"
sh "$ROOT/tools/fetch_face_landmarker.sh"
sh "$ROOT/tools/fetch_mediapipe_runtime.sh"
if [ -n "${ORT_NUPKG:-}" ]; then
    NUPKG=$ORT_NUPKG
else
    NUPKG="$TMP/ort.nupkg"
    curl -fsSL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$RUNTIME/microsoft.ml.onnxruntime.$RUNTIME.nupkg" -o "$NUPKG"
fi
cp "$EXE" "$TMP/dist/RetouchStudio.exe"
cp "$ROOT/libmediapipe.dll" "$TMP/dist/libmediapipe.dll"
cp "$ROOT/tools/RetouchStudio-OpenGL.cmd" "$TMP/dist/"
cp "$ROOT/README.txt" "$TMP/dist/README.txt"
cp "$ROOT/AUDIT_RU.md" "$TMP/dist/AUDIT_RU.md"
cp "$ROOT/models/MediaPipe-LICENSE.txt" "$ROOT/models/MediaPipe-NOTICE.txt" "$ROOT/models/MediaPipe-Rust-NOTICE.txt" "$TMP/dist/licenses/"
cp "$ROOT/models/face_landmarker.task" "$TMP/dist/models/face_landmarker.task"
for lib in onnxruntime.dll onnxruntime_providers_shared.dll; do
    unzip -p "$NUPKG" "runtimes/win-x64/native/$lib" > "$TMP/dist/$lib"
done
unzip -p "$NUPKG" LICENSE > "$TMP/dist/licenses/ONNX-Runtime-LICENSE.txt"
unzip -p "$NUPKG" ThirdPartyNotices.txt > "$TMP/dist/licenses/ONNX-Runtime-ThirdPartyNotices.txt"
(cd "$TMP/dist" && zip -qr "$TMP/RetouchStudio-$VERSION-windows-x64.zip" .)
(cd "$ROOT" && zip -qr "$TMP/RetouchStudio-$VERSION-source.zip" src models tools .cargo Cargo.toml Cargo.lock README.txt AUDIT_RU.md -x '*/__pycache__/*' '*.pyc')
mv "$TMP"/RetouchStudio-*.zip "$OUT/"
ls -la "$OUT"
