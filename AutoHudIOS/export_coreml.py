#!/usr/bin/env python3
"""
Wandelt YOLO und den Bildteil von CLIP in Core-ML-Modelle fuer die iPhone-App um.
Laeuft in GitHub Actions (siehe models.sh). cars.json und text_emb.bin kommen weiter aus export_mobile.py.

Erzeugt:  yolo.mlpackage  und  clip_visual.mlpackage
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

AUTO_HUD = Path(__file__).resolve().parent.parent / "auto_hud"
sys.path.insert(0, str(AUTO_HUD))
import hud  # noqa: E402

import coremltools as ct  # noqa: E402


def quantize(m):
    """Gewichte auf int8 verkleinern (halbiert die Groesse), wenn es klappt."""
    try:
        from coremltools.optimize.coreml import (OpLinearQuantizerConfig, OptimizationConfig,
                                                 linear_quantize_weights)
        cfg = OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric"))
        return linear_quantize_weights(m, config=cfg)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] int8 hat nicht geklappt, nehme fp16: {e}")
        return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", choices=list(hud.CLIP_PRESETS), default="schnell")
    ap.add_argument("--yolo", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:  # schnelle Attention-Variante laesst sich nicht nach Core ML umwandeln
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:  # noqa: BLE001
        pass

    # 1) YOLO: erst TorchScript, dann Core ML. Ausgabe [1, 84, Kandidaten] wie bei ONNX.
    from ultralytics import YOLO
    print("[1/2] YOLO -> Core ML ...")
    ts_path = YOLO(args.yolo).export(format="torchscript", imgsz=args.imgsz)
    traced = torch.jit.load(ts_path)
    m = ct.convert(traced,
                   inputs=[ct.TensorType(name="images", shape=(1, 3, args.imgsz, args.imgsz), dtype=np.float32)],
                   outputs=[ct.TensorType(name="output", dtype=np.float32)],
                   convert_to="mlprogram",
                   minimum_deployment_target=ct.target.iOS16)
    m.save(str(out / "yolo.mlpackage"))

    # 2) CLIP-Bildteil
    import open_clip
    arch, weights, _ = hud.CLIP_PRESETS[args.clip]
    print(f"[2/2] CLIP '{args.clip}' ({arch}) -> Core ML ...")
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=weights)
    model.eval()

    class Visual(torch.nn.Module):
        def __init__(self, mm):
            super().__init__()
            self.m = mm

        def forward(self, x):
            f = self.m.encode_image(x)
            return f / f.norm(dim=-1, keepdim=True)

    with torch.no_grad():
        traced = torch.jit.trace(Visual(model).eval(), torch.rand(1, 3, 224, 224))
    m = ct.convert(traced,
                   inputs=[ct.TensorType(name="image", shape=(1, 3, 224, 224), dtype=np.float32)],
                   outputs=[ct.TensorType(name="emb", dtype=np.float32)],
                   convert_to="mlprogram",
                   minimum_deployment_target=ct.target.iOS16)
    m = quantize(m)
    m.save(str(out / "clip_visual.mlpackage"))
    print("[fertig]")


if __name__ == "__main__":
    main()
