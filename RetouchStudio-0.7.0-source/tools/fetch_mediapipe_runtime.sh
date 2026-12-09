#!/bin/sh
# Fetch the official MediaPipe 0.10.35 Windows x64 PyPI wheel and extract only its native DLL.
set -eu
ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
DLL="$ROOT/libmediapipe.dll"
URL="https://files.pythonhosted.org/packages/5b/f6/763477e9aeed98accc984ed6ee3f11a21a0c5fd1d1c6586b8d07067748ff/mediapipe-0.10.35-py3-none-win_amd64.whl"
SHA256="b08f001cf3c3cd0d88d9ed68f3368dc8a4913f568281a93117f083115aa672ba"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT HUP INT TERM
if [ -f "$DLL" ]; then
    echo "Using existing MediaPipe runtime: $DLL"
    exit 0
fi
WHEEL="$TMP/mediapipe.whl"
curl -fL --retry 3 "$URL" -o "$WHEEL"
printf '%s  %s\n' "$SHA256" "$WHEEL" | sha256sum -c -
LIB_PATH=$(unzip -Z1 "$WHEEL" | grep 'libmediapipe\.dll$' | head -n 1)
if [ -z "$LIB_PATH" ]; then
    echo "The pinned MediaPipe wheel contains no libmediapipe.dll" >&2
    exit 1
fi
unzip -p "$WHEEL" "$LIB_PATH" > "$DLL.tmp"
test -s "$DLL.tmp"
mv "$DLL.tmp" "$DLL"
echo "Verified MediaPipe runtime: $DLL"
