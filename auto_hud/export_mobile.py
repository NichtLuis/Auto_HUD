#!/usr/bin/env python3
"""
Bereitet die Modelle fuer die Android-App vor (einmal am PC ausfuehren).

Erzeugt im assets-Ordner der App:
  yolo.onnx          Autos finden
  clip_visual.onnx   Bildteil von CLIP (int8, ca. 90 MB)
  text_emb.bin       vorberechnete Beschreibungen aller Modelle aus cars.csv
  cars.json          Namen, Anzeige-Texte und Schriftzuege

Der Textteil von CLIP laeuft also nur hier am PC, auf dem Handy reicht der Bildteil.
Nach jeder Aenderung an cars.csv / badges.csv einfach nochmal ausfuehren.

Benoetigt zusaetzlich:  pip install onnx onnxruntime
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import hud

BASE = Path(__file__).resolve().parent


def export_onnx(torch, module, dummy, path):
    kw = dict(input_names=["image"], output_names=["emb"], opset_version=17,
              dynamic_axes={"image": {0: "n"}, "emb": {0: "n"}})
    try:
        torch.onnx.export(module, dummy, str(path), dynamo=False, **kw)
    except TypeError:  # aeltere PyTorch-Versionen kennen "dynamo" nicht
        torch.onnx.export(module, dummy, str(path), **kw)


def main():
    ap = argparse.ArgumentParser(description="Modelle fuer die Auto-HUD Android-App exportieren")
    ap.add_argument("--clip", choices=list(hud.CLIP_PRESETS), default="schnell",
                    help="schnell (empfohlen fuers Handy) oder mittel (genauer, ca. 4x langsamer)")
    ap.add_argument("--yolo", default="yolo11n.pt", help="yolo11n.pt ist fuers Handy am besten")
    ap.add_argument("--imgsz", type=int, default=416, help="Eingabegroesse fuer YOLO (Vielfaches von 32)")
    ap.add_argument("--out", default=str(BASE.parent / "AutoHudApp" / "app" / "src" / "main" / "assets"),
                    help="assets-Ordner der Android-App")
    ap.add_argument("--no-quant", action="store_true", help="CLIP nicht auf int8 verkleinern (ca. 350 MB)")
    args = ap.parse_args()

    import open_clip
    import torch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cars, badges = hud.load_db()
    print(f"[info] {len(cars)} Modelle, {len(badges)} Schriftzuege -> {out}")

    # 1) YOLO
    from ultralytics import YOLO
    print("[1/4] YOLO -> ONNX ...")
    onnx_path = YOLO(args.yolo).export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=False)
    shutil.copy(onnx_path, out / "yolo.onnx")

    # 2) CLIP laden
    arch, weights, size = hud.CLIP_PRESETS[args.clip]
    print(f"[2/4] Lade CLIP '{args.clip}' ({arch}) ...")
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=weights)
    model.eval()
    tokenizer = open_clip.get_tokenizer(arch)

    # 3) Text-Embeddings fuer alle Modelle (gleich wie in hud.py)
    print("[3/4] Berechne Text-Embeddings ...")
    feats = []
    with torch.no_grad():
        for c in cars:
            tokens = tokenizer([t.format(c["clip_name"]) for t in hud.TEMPLATES])
            e = model.encode_text(tokens)
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            feats.append(e / e.norm())
    emb = torch.stack(feats).float().numpy().astype("<f4")
    emb.tofile(out / "text_emb.bin")

    meta = {
        "dim": int(emb.shape[1]),
        "clip": args.clip,
        "yolo_imgsz": args.imgsz,
        "cars": [{"name": c["name"], "make": c["make"], "model": c["model"], "line": hud.lane_text(c)}
                 for c in cars],
        "badges": {k: {"make": b["make"], "name": b["name"], "line": hud.lane_text(b)}
                   for k, b in badges.items()},
    }
    with open(out / "cars.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    # 4) Bildteil von CLIP -> ONNX
    print("[4/4] CLIP-Bildteil -> ONNX ...")

    class Visual(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            f = self.m.encode_image(x)
            return f / f.norm(dim=-1, keepdim=True)

    visual = Visual(model).eval()
    dummy = torch.randn(1, 3, 224, 224)
    fp32 = out / "clip_visual_fp32.onnx"
    export_onnx(torch, visual, dummy, fp32)

    final = out / "clip_visual.onnx"
    if args.no_quant:
        fp32.replace(final)
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        print("      verkleinere auf int8 ...")
        quantize_dynamic(str(fp32), str(final), weight_type=QuantType.QUInt8)
        fp32.unlink()
        for extra in out.glob("clip_visual_fp32.onnx*"):  # evtl. ausgelagerte Gewichte
            extra.unlink()

    # Kontrolle: liefert das ONNX-Modell das gleiche wie PyTorch?
    import onnxruntime as ort
    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    x = torch.rand(2, 3, 224, 224) * 2 - 1
    with torch.no_grad():
        ref = visual(x).numpy()
    got = sess.run(None, {"image": x.numpy()})[0]
    cos = float((ref * got).sum(axis=1).mean())
    print(f"[check] Aehnlichkeit PyTorch vs. ONNX: {cos:.3f} (gut ist > 0.95)")

    for name in ("yolo.onnx", "clip_visual.onnx", "text_emb.bin", "cars.json"):
        print(f"  {name:18s} {(out / name).stat().st_size / 1e6:7.1f} MB")
    print("[fertig] Jetzt das Projekt AutoHudApp in Android Studio oeffnen und auf dem Handy starten.")


if __name__ == "__main__":
    main()
