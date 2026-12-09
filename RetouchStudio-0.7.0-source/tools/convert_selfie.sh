#!/bin/sh
# In an activated Python environment with tensorflow==2.20.0 tf2onnx==1.17.0:
# sh tools/convert_selfie.sh path/to/selfie_multiclass_256x256.tflite output.onnx
set -eu
IN=${1:?missing input TFLite}
OUT=${2:?missing output ONNX}
EXPECTED=c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0
ACTUAL=$(sha256sum < "$IN" | cut -d' ' -f1)
[ "$ACTUAL" = "$EXPECTED" ] || { echo 'Unexpected TFLite SHA256' >&2; exit 1; }
TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 python -m tf2onnx.convert --tflite "$IN" --opset 17 --output "$OUT"
python -c 'import onnx, sys; onnx.checker.check_model(sys.argv[1])' "$OUT"
