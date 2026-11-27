#!/bin/bash
# Erzeugt alle Modelle fuer die iPhone-App in models-out/. Wird von .github/workflows/ios.yml auf Linux aufgerufen.
set -euo pipefail
cd "$(dirname "$0")/.."

# feste Versionen, die zusammen mit coremltools funktionieren
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install torch==2.7.1 torchvision==0.22.1 ultralytics open_clip_torch onnx onnxruntime \
  opencv-python-headless pillow "numpy<2.3" "coremltools==9.0"

cd auto_hud
# cars.json und text_emb.bin (die ONNX-Dateien braucht das iPhone nicht)
python export_mobile.py --out ../models-out
rm -f ../models-out/*.onnx ../models-out/*.onnx.data
# YOLO und CLIP als Core ML
python ../AutoHudIOS/export_coreml.py --out ../models-out
ls -la ../models-out
