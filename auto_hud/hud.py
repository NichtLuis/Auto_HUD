#!/usr/bin/env python3
"""
Auto-HUD Testversion

Pipeline:
  YOLO (Autos finden + Tracking)
  -> CLIP (Marke/Modell erkennen, ohne eigenes Training)
  -> optional OCR (Heck-Schriftzug wie RS6, M2, GTI)
  -> cars.csv / badges.csv (PS nachschlagen)
  -> Anzeige als Overlay oder als HUD (Text auf Schwarz, spiegelbar)

Beispiele:
  python hud.py fahrt.mp4
  python hud.py 0 --hud --mirror v --fullscreen
  python hud.py foto.jpg --ocr --save ergebnis.jpg
"""
import argparse
import csv
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COCO_CAR = 2  # Klasse "car" im COCO-Datensatz, auf dem YOLO trainiert ist
GREEN = (80, 255, 80)
NUM_COLS = ("ps_min", "ps_max", "kg_min", "kg_max", "vmax_min", "vmax_max")

# Mehrere Formulierungen pro Modell machen CLIP stabiler.
# "a type of car" ist die Formulierung, mit der CLIP auf Auto-Datensaetzen am besten abschneidet.
TEMPLATES = [
    "a photo of a {}, a type of car.",
    "a photo of the {}, a type of car.",
    "a photo of the rear of a {}, a type of car.",
    "a dashcam photo of a {} driving on the road.",
]

# --clip schnell / mittel / genau  (genau ist deutlich besser, braucht aber eine Grafikkarte)
CLIP_PRESETS = {
    "schnell": ("ViT-B-32", "laion2b_s34b_b79k", "ca. 600 MB"),
    "mittel": ("ViT-B-16", "laion2b_s34b_b88k", "ca. 600 MB"),
    "genau": ("ViT-L-14", "laion2b_s32b_b82k", "ca. 1,7 GB"),
}


# ---------------------------------------------------------------- Datenbank

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith("#")]
    return list(csv.DictReader(lines))


def load_db():
    cars = read_csv(BASE / "cars.csv")
    for c in cars:
        for k in NUM_COLS:
            c[k] = int(c[k])
        c["name"] = f"{c['make']} {c['model']} {c['gen']}".strip()
    badges = {}
    for b in read_csv(BASE / "badges.csv"):
        for k in NUM_COLS:
            b[k] = int(b[k])
        b["name"] = f"{b['make']} {b['label']}"
        badges[b["badge"].upper()] = b
    return cars, badges


def span(lo, hi, fmt="{}"):
    a, b = fmt.format(lo), fmt.format(hi)
    return a if a == b else f"{a}-{b}"


def ps_per_kg(e):
    # schwaechste Version ist meist auch die leichteste, staerkste die schwerste
    a, b = e["ps_min"] / e["kg_min"], e["ps_max"] / e["kg_max"]
    return span(min(a, b), max(a, b), "{:.2f}")


def stats_lines(e):
    """Liefert (kleine Zeile, grosse Zeile) fuer einen Eintrag aus cars.csv oder badges.csv."""
    small = f"{e['name']}  ({span(e['ps_min'], e['ps_max'])} PS)"
    big = f"{ps_per_kg(e)} PS/kg   Vmax {span(e['vmax_min'], e['vmax_max'])} km/h"
    return small, big


def lane_text(e):
    """Eine Zeile fuers Spur-HUD: Modell, PS/kg, Vmax."""
    return f"{e['name']}   {ps_per_kg(e)} PS/kg   {span(e['vmax_min'], e['vmax_max'])} km/h"


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------- Erkennung

class CarClassifier:
    """Zero-Shot: vergleicht den Bildausschnitt mit Textbeschreibungen aller Modelle aus cars.csv."""

    def __init__(self, cars, device, arch, weights):
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        # auf der Grafikkarte mit halber Genauigkeit rechnen: ca. doppelt so schnell, kaum schlechter
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=weights, device=device,
            precision="fp16" if device == "cuda" else "fp32")
        self.model.eval()
        tokenizer = open_clip.get_tokenizer(arch)

        feats = []
        with torch.no_grad():
            for c in cars:
                tokens = tokenizer([t.format(c["clip_name"]) for t in TEMPLATES]).to(device)
                e = self.model.encode_text(tokens)
                e = e / e.norm(dim=-1, keepdim=True)
                e = e.mean(0)
                feats.append(e / e.norm())
        self.text = torch.stack(feats)

    def __call__(self, crops):
        from PIL import Image
        torch = self.torch
        batch = torch.stack([
            self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops
        ]).to(self.device, dtype=self.dtype)
        with torch.no_grad():
            f = self.model.encode_image(batch)
            f = f / f.norm(dim=-1, keepdim=True)
            probs = (100.0 * f @ self.text.T).softmax(dim=-1)
        return probs.float().cpu().numpy()


class BadgeReader:
    """Liest Schriftzuege am Heck (RS6, M2, GTI ...) per OCR."""

    ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "

    def __init__(self, badges, gpu):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.badges = badges

    def __call__(self, crop):
        h, w = crop.shape[:2]
        roi = crop[int(h * 0.25):, :]  # Schriftzuege sitzen meist in der unteren Haelfte
        if w < 400:
            roi = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        found = []
        for text in self.reader.readtext(roi, detail=0, allowlist=self.ALLOW):
            t = text.upper()
            for tok in [t.replace(" ", "")] + t.split():
                if tok in self.badges:
                    found.append(self.badges[tok])
        return found


class Track:
    """Merkt sich pro Auto die gesammelten Ergebnisse ueber mehrere Frames."""

    def __init__(self, n_classes):
        self.prob_sum = np.zeros(n_classes, np.float32)
        self.weight = 0.0  # grosse (nahe) Ausschnitte zaehlen mehr als kleine
        self.votes = 0
        self.last_cls = -10**9
        self.last_ocr = -10**9
        self.last_seen = 0
        self.badge = None
        self.box = None

    def best(self, thr, min_votes):
        if self.votes < min_votes:
            return None, 0.0
        mean = self.prob_sum / self.weight
        i = int(mean.argmax())
        return (i if mean[i] >= thr else None), float(mean[i])


# ---------------------------------------------------------------- Pipeline

class Pipeline:
    def __init__(self, args):
        from ultralytics import YOLO

        self.args = args
        self.cars, self.badges = load_db()
        device = pick_device()
        print(f"[info] Geraet: {device}, {len(self.cars)} Modelle, {len(self.badges)} Schriftzuege")
        self.yolo = YOLO(args.yolo)
        arch, weights, size = CLIP_PRESETS[args.clip]
        print(f"[info] Lade CLIP '{args.clip}' ({arch}, beim ersten Mal {size} Download) ...")
        if device == "cpu" and args.clip == "genau":
            print("[info] Hinweis: 'genau' auf der CPU ist langsam. Mit NVIDIA-Karte CUDA-PyTorch installieren.")
        self.clf = CarClassifier(self.cars, device, arch, weights)
        self.half = device == "cuda"
        self.ocr = None
        self.ocr_last_start = 0.0
        self.ocr_job = None  # (track_id, future): OCR laeuft im Hintergrund und bremst das Video nicht
        if args.ocr:
            from concurrent.futures import ThreadPoolExecutor
            print("[info] Lade OCR ...")
            self.ocr = BadgeReader(self.badges, gpu=(device == "cuda"))
            self.ocr_pool = ThreadPoolExecutor(max_workers=1)
        self.tracks = {}
        self.frame_no = 0
        self.timing = {}

    def _poll_ocr(self, min_votes):
        """Holt ein fertiges OCR-Ergebnis ab und uebernimmt den Schriftzug, wenn die Marke passt."""
        if self.ocr_job is None or not self.ocr_job[1].done():
            return
        tid, fut = self.ocr_job
        self.ocr_job = None
        t = self.tracks.get(tid)
        if t is None or t.badge is not None:
            return
        try:
            found = fut.result()
        except Exception as e:
            print(f"[warn] OCR-Fehler: {e}")
            return
        idx, _ = t.best(self.args.thr, min_votes)
        car = self.cars[idx] if idx is not None else None
        for b in found:
            if car is None or b["make"].lower() == car["make"].lower():
                t.badge = b
                break

    def describe(self, t, min_votes):
        idx, conf = t.best(self.args.thr, min_votes)
        car = self.cars[idx] if idx is not None else None
        b = t.badge
        # Schriftzug gewinnt, ausser CLIP kennt schon genau dieses Modell (z.B. "M2 G87" ist genauer als "M2")
        if b is not None and not (car is not None and car["model"].upper() == b["badge"]):
            return (*stats_lines(b), conf, b)
        if car is not None:
            return (*stats_lines(car), conf, car)
        return "erkenne...", "", conf, None

    def step(self, frame, single_image=False):
        a = self.args
        self.frame_no += 1
        fn = self.frame_no
        H, W = frame.shape[:2]
        min_votes = 1 if single_image else 2

        t0 = time.perf_counter()
        if single_image:
            r = self.yolo.predict(frame, classes=[COCO_CAR], conf=0.35, verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy().astype(int)
            pairs = list(enumerate(boxes))
        else:
            r = self.yolo.track(frame, persist=True, classes=[COCO_CAR], conf=0.35, verbose=False)[0]
            if r.boxes.id is None:
                pairs = []
            else:
                pairs = list(zip(r.boxes.id.cpu().numpy().astype(int),
                                 r.boxes.xyxy.cpu().numpy().astype(int)))
        self.timing["YOLO"] = time.perf_counter() - t0

        if self.ocr is not None:
            self._poll_ocr(min_votes)

        due_ids, due_crops = [], []
        ocr_candidates = []
        for tid, (x1, y1, x2, y2) in pairs:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            t = self.tracks.setdefault(int(tid), Track(len(self.cars)))
            t.last_seen = fn
            t.box = (x1, y1, x2, y2)
            w, h = x2 - x1, y2 - y1
            crop = frame[y1:y2, x1:x2]

            if w >= a.min_px and fn - t.last_cls >= a.every:
                # etwas Rand dazunehmen, YOLO schneidet oft Spiegel/Stossstange ab
                px, py = int(w * 0.08), int(h * 0.08)
                padded = frame[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)]
                due_ids.append(int(tid))
                due_crops.append(padded)

            if self.ocr is not None and t.badge is None and w >= 160 and fn - t.last_ocr >= a.every * 3:
                ocr_candidates.append((w, int(tid), crop))

        # immer nur ein OCR-Auftrag gleichzeitig, das groesste (naechste) Auto zuerst
        if ocr_candidates:
            _, tid, crop = max(ocr_candidates, key=lambda c: c[0])
            if single_image:
                self.ocr_job = (tid, self.ocr_pool.submit(self.ocr, crop.copy()))
                self.ocr_job[1].result()
                self._poll_ocr(min_votes)
            elif self.ocr_job is None and time.perf_counter() - self.ocr_last_start > 0.5:
                # hoechstens 2 OCR-Auftraege pro Sekunde, sonst nimmt die OCR dem Rest Rechenzeit weg
                self.ocr_last_start = time.perf_counter()
                self.tracks[tid].last_ocr = fn
                self.ocr_job = (tid, self.ocr_pool.submit(self.ocr, crop.copy()))

        t0 = time.perf_counter()
        if due_crops:
            probs = self.clf(due_crops)
            for tid, p in zip(due_ids, probs):
                t = self.tracks[tid]
                wgt = min((t.box[2] - t.box[0]) / 250.0, 1.5)
                t.prob_sum += wgt * p
                t.weight += wgt
                t.votes += 1
                t.last_cls = fn
        self.timing["CLIP"] = time.perf_counter() - t0

        # alte Tracks aufraeumen
        for tid in [k for k, t in self.tracks.items() if fn - t.last_seen > 60]:
            del self.tracks[tid]

        items = []
        for t in self.tracks.values():
            if t.last_seen != fn:
                continue
            small, big, conf, entry = self.describe(t, min_votes)
            items.append((t.box, small, big, conf, entry))
        items.sort(key=lambda it: (it[0][2] - it[0][0]) * (it[0][3] - it[0][1]), reverse=True)
        return items


# ---------------------------------------------------------------- Anzeige

def put(img, text, org, scale, thickness, outline=True):
    # Text nicht rechts aus dem Bild laufen lassen
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = int(max(5, min(org[0], img.shape[1] - tw - 5)))
    org = (x, int(org[1]))
    if outline:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, GREEN, thickness, cv2.LINE_AA)


LANES = (-1, 0, 1)  # links, eigene Spur, rechts
DIM = (40, 110, 40)


def lane_geometry(W, H, args):
    """Einfaches Perspektiv-Modell: Spuren laufen zum Fluchtpunkt in der Bildmitte am Horizont zusammen."""
    vx = args.lane_center * W
    hy = args.horizon * H
    return vx, hy


def lane_of(box, W, H, args):
    """Ordnet ein Auto anhand seiner Position einer Spur zu: -1 links, 0 eigene, 1 rechts, None = weiter weg."""
    x1, y1, x2, y2 = box
    vx, hy = lane_geometry(W, H, args)
    if y2 <= hy + 2:
        return None, 0.0
    lane_w = args.lane_width * W * (y2 - hy) / (H - hy)  # Spurbreite in Pixeln auf Hoehe der Radunterkante
    off = ((x1 + x2) / 2 - vx) / lane_w
    if abs(off) >= 1.5:
        return None, off
    return (-1 if off < -0.5 else 1 if off > 0.5 else 0), off


def assign_lanes(items, W, H, args):
    """Pro Spur das naechste Auto (unterste Boxkante = am naechsten dran)."""
    lanes = {k: None for k in LANES}
    for it in items:
        lane, _ = lane_of(it[0], W, H, args)
        if lane is None:
            continue
        if lanes[lane] is None or it[0][3] > lanes[lane][0][3]:
            lanes[lane] = it
    return lanes


def draw_lane_arrow(img, cx, cy, size, direction, color, th):
    """direction: -1 = schraeg links, 0 = geradeaus, 1 = schraeg rechts"""
    dx = 0.55 * direction * size
    p1 = (int(cx - dx / 2), int(cy + size / 2))
    p2 = (int(cx + dx / 2), int(cy - size / 2))
    cv2.arrowedLine(img, p1, p2, color, th, cv2.LINE_AA, tipLength=0.35)


def draw_lane_panel(canvas, lanes, args, x0, y0, scale):
    """Drei Zeilen: Pfeil + Infos zum naechsten Auto auf der jeweiligen Spur."""
    row_h = int(70 * scale)
    outline = not args.hud
    for r, lane in enumerate(LANES):
        cy = y0 + r * row_h
        it = lanes[lane]
        if it is None:
            text, color = "-", DIM
        elif it[4] is None:
            text, color = "erkenne...", DIM
        else:
            text, color = lane_text(it[4]), GREEN
        draw_lane_arrow(canvas, x0 + int(22 * scale), cy, int(44 * scale), lane, color, max(2, int(4 * scale)))
        tx, ty = x0 + int(60 * scale), cy + int(12 * scale)
        if outline:
            cv2.putText(canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (0, 0, 0),
                        max(1, int(2 * scale)) + 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, color,
                    max(1, int(2 * scale)), cv2.LINE_AA)


def draw_lane_guides(canvas, args):
    """Hilfslinien zum Einstellen von --horizon, --lane-width und --lane-center."""
    H, W = canvas.shape[:2]
    vx, hy = lane_geometry(W, H, args)
    lw = args.lane_width * W
    cv2.line(canvas, (0, int(hy)), (W, int(hy)), (0, 200, 255), 1, cv2.LINE_AA)
    for k in (-1.5, -0.5, 0.5, 1.5):
        cv2.line(canvas, (int(vx), int(hy)), (int(vx + k * lw), H), (0, 200, 255), 1, cv2.LINE_AA)


def render(frame, items, args, fps=None, timing=None):
    canvas = np.zeros_like(frame) if args.hud else frame.copy()
    H, W = canvas.shape[:2]
    lanes = assign_lanes(items, W, H, args)
    scale = W / 1280.0

    if args.hud:
        # nur die drei Spur-Zeilen, vertikal mittig
        draw_lane_panel(canvas, lanes, args, int(30 * scale), H // 2 - int(70 * scale), scale)
    else:
        if args.debug:
            draw_lane_guides(canvas, args)
        names = {-1: "L", 0: "M", 1: "R"}
        for (x1, y1, x2, y2), small, big, conf, _ in items:
            lane, _ = lane_of((x1, y1, x2, y2), W, H, args)
            nearest = lane is not None and lanes[lane] is not None and lanes[lane][0] == (x1, y1, x2, y2)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), GREEN if nearest else DIM, 3 if nearest else 1)
            label = names.get(lane, "-")
            if args.debug:
                label += f" {conf:.2f}"
            put(canvas, label, (x1, max(y1 - 8, 20)), 0.6, 2)
        # Spur-Panel oben links auf halbtransparentem Hintergrund
        ph = int(230 * scale)
        roi = canvas[:ph, :int(W * 0.62)]
        roi[:] = (roi * 0.45).astype(np.uint8)
        draw_lane_panel(canvas, lanes, args, int(20 * scale), int(45 * scale), scale)
        info = f"{fps:.1f} FPS" if fps is not None else ""
        if args.debug and timing:
            info += "   " + "   ".join(f"{k} {v}" for k, v in timing.items())
        if info:
            put(canvas, info.strip(), (10, H - 15), 0.6, 2)

    if args.mirror == "h":
        canvas = cv2.flip(canvas, 1)
    elif args.mirror == "v":
        canvas = cv2.flip(canvas, 0)
    return canvas


# ---------------------------------------------------------------- Main

def run_image(pipe, args):
    frame = cv2.imread(args.source)
    if frame is None:
        raise SystemExit(f"Bild nicht lesbar: {args.source}")
    frame = shrink(frame, args.max_width)
    items = pipe.step(frame, single_image=True)
    for _, small, big, conf, _ in items:
        print(f"  {small:42s} {big:38s} (Sicherheit {conf:.2f})")
    out = render(frame, items, args)
    if args.save:
        cv2.imwrite(args.save, out)
        print(f"[info] gespeichert: {args.save}")
    if not args.no_show:
        cv2.imshow("Auto-HUD", out)
        cv2.waitKey(0)


def open_capture(src):
    """Oeffnet Video oder Webcam. Bei Dateien wird Hardware-Dekodierung (Grafikkarte) versucht."""
    if isinstance(src, str):
        try:
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
            if cap.isOpened():
                hw = int(cap.get(cv2.CAP_PROP_HW_ACCELERATION))
                print(f"[info] Hardware-Dekodierung: {'an' if hw > 0 else 'aus'}")
                return cap
        except Exception:
            pass
    return cv2.VideoCapture(src)


class FrameReader(threading.Thread):
    """Liest Frames in einem eigenen Thread, waehrend die Erkennung laeuft.
    Es wird immer nur das neueste Frame bereitgehalten. Bei Dateien wird im Originaltempo gelesen."""

    def __init__(self, cap, fps, pace):
        super().__init__(daemon=True)
        self.cap, self.fps, self.pace = cap, fps, pace
        self.lock = threading.Lock()
        self.frame, self.idx = None, -1
        self.done = False
        self.stop = False
        self.decode_s = 0.0

    def run(self):
        t0 = time.perf_counter()
        i = 0
        while not self.stop:
            if self.pace:
                ahead = i / self.fps - (time.perf_counter() - t0)
                if ahead > 0:
                    time.sleep(ahead)
            ts = time.perf_counter()
            ok, f = self.cap.read()
            self.decode_s = 0.9 * self.decode_s + 0.1 * (time.perf_counter() - ts)
            if not ok:
                break
            with self.lock:
                self.frame, self.idx = f, i
            i += 1
        self.done = True

    def latest(self):
        with self.lock:
            return self.frame, self.idx


class ScreenReader(threading.Thread):
    """Nimmt den Bildschirm (oder einen Ausschnitt) auf und haelt immer das neueste Bild bereit."""

    def __init__(self, monitor, region, max_fps):
        super().__init__(daemon=True)
        self.monitor, self.region, self.max_fps = monitor, region, max_fps
        self.lock = threading.Lock()
        self.frame, self.idx = None, -1
        self.done = False
        self.stop = False
        self.decode_s = 0.0
        self.error = None
        self.size = None
        self.ready = threading.Event()

    def run(self):
        try:
            import mss
        except ImportError:
            self.error = "Fuer die Bildschirmaufnahme fehlt mss:  pip install mss"
            self.done = True
            self.ready.set()
            return
        with mss.mss() as sct:
            mons = sct.monitors  # [0] = alle Monitore zusammen, [1], [2] ... = einzelne
            if self.monitor >= len(mons):
                self.error = f"Bildschirm {self.monitor} gibt es nicht (vorhanden: 1 bis {len(mons) - 1}, 0 = alle)"
                self.done = True
                self.ready.set()
                return
            m = dict(mons[self.monitor])
            if self.region:
                x, y, w, h = self.region
                m = {"left": m["left"] + x, "top": m["top"] + y, "width": w, "height": h}
            self.size = (m["width"], m["height"])
            self.ready.set()
            i = 0
            min_dt = 1.0 / max(self.max_fps, 1)
            while not self.stop:
                ts = time.perf_counter()
                img = np.ascontiguousarray(np.asarray(sct.grab(m))[:, :, :3])  # BGRA -> BGR
                self.decode_s = 0.9 * self.decode_s + 0.1 * (time.perf_counter() - ts)
                with self.lock:
                    self.frame, self.idx = img, i
                i += 1
                rest = min_dt - (time.perf_counter() - ts)
                if rest > 0:
                    time.sleep(rest)
        self.done = True

    def latest(self):
        with self.lock:
            return self.frame, self.idx


def hide_from_capture(title):
    """Windows 10 (2004) und neuer: Fenster taucht in Bildschirmaufnahmen nicht auf,
    sonst wuerde das HUD sich selbst scannen."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, title)
        if not hwnd:
            return False
        WDA_EXCLUDEFROMCAPTURE = 0x11
        return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def shrink(frame, max_w):
    if max_w and frame.shape[1] > max_w:
        f = max_w / frame.shape[1]
        frame = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return frame


def run_video(pipe, args):
    cap = None
    is_screen = args.source.lower().startswith("screen")
    if is_screen:
        mon = int(args.source[6:] or 1)
        region = tuple(int(v) for v in args.region.split(",")) if args.region else None
        reader = ScreenReader(mon, region, args.screen_fps)
        reader.start()
        reader.ready.wait(10)
        if reader.error:
            raise SystemExit(reader.error)
        src_fps = args.screen_fps
        realtime = True
        print(f"[info] Quelle: Bildschirm {mon} {reader.size[0]}x{reader.size[1]}, max. {src_fps} FPS")
    else:
        src = int(args.source) if args.source.isdigit() else args.source
        cap = open_capture(src)
        if not cap.isOpened():
            raise SystemExit(f"Quelle nicht oeffnbar: {args.source}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Echtzeit: Video laeuft im Originaltempo, die Erkennung nimmt sich immer das neueste Frame.
        # Beim Speichern (--save) oder mit --no-realtime wird jedes Frame verarbeitet.
        realtime = not args.save and not args.no_realtime
        print(f"[info] Quelle: {w0}x{h0} @ {src_fps:.0f} FPS, Echtzeit-Modus {'an' if realtime else 'aus'}")
        reader = None
        if realtime:
            reader = FrameReader(cap, src_fps, pace=isinstance(src, str))
            reader.start()

    if not args.no_show:
        cv2.namedWindow("Auto-HUD", cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty("Auto-HUD", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    hidden = False

    writer = None
    last_idx, skipped = -1, 0
    fps, t_prev = None, time.perf_counter()
    t_log = time.perf_counter()
    try:
        while True:
            if reader is not None:
                frame, idx = reader.latest()
                if idx == last_idx:
                    if reader.done:
                        break
                    if not args.no_show and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                    time.sleep(0.001)
                    continue
                skipped += max(0, idx - last_idx - 1)
                last_idx = idx
                decode_s = reader.decode_s
            else:
                ts = time.perf_counter()
                ok, frame = cap.read()
                decode_s = time.perf_counter() - ts
                if not ok:
                    break

            frame = shrink(frame, args.max_width)
            items = pipe.step(frame)
            now = time.perf_counter()
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps = inst if fps is None else 0.9 * fps + 0.1 * inst
            t_prev = now

            timing = {("Aufnahme" if is_screen else "Dekodieren"): f"{decode_s * 1000:.0f} ms"}
            timing.update({k: f"{v * 1000:.0f} ms" for k, v in pipe.timing.items()})
            if realtime:
                timing["uebersprungen"] = str(skipped)
            out = render(frame, items, args, fps, timing)

            if args.debug and now - t_log > 2:
                t_log = now
                print("[debug] " + f"{fps:.1f} FPS   " + "   ".join(f"{k} {v}" for k, v in timing.items()))

            if args.save:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                writer.write(out)
            if not args.no_show:
                cv2.imshow("Auto-HUD", out)
                if is_screen and not hidden:
                    hidden = True
                    cv2.waitKey(1)
                    if hide_from_capture("Auto-HUD"):
                        print("[info] HUD-Fenster wird bei der Bildschirmaufnahme ausgeblendet")
                    else:
                        print("[warn] Fenster konnte nicht ausgeblendet werden. Schieb es auf einen anderen "
                              "Monitor oder nutze --region, sonst scannt es sich selbst.")
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        if reader is not None:
            reader.stop = True
            reader.join(timeout=1)
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
            print(f"[info] gespeichert: {args.save}")
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Auto-HUD Testversion: erkennt Autos und zeigt geschaetzte PS an.")
    ap.add_argument("source", help="Videodatei, Bild, Webcam-Nummer (z.B. 0) oder screen / screen2 fuer den Bildschirm")
    ap.add_argument("--region", help="nur einen Bildschirm-Ausschnitt scannen: x,y,breite,hoehe (z.B. 0,0,1920,1080)")
    ap.add_argument("--screen-fps", type=int, default=30, help="max. Aufnahmerate fuer den Bildschirm")
    ap.add_argument("--hud", action="store_true", help="nur gruener Text auf Schwarz (fuer Spiegelung in der Scheibe)")
    ap.add_argument("--mirror", choices=["none", "h", "v"], default="none", help="Bild spiegeln: h = horizontal, v = vertikal")
    ap.add_argument("--fullscreen", action="store_true", help="Fenster im Vollbild")
    ap.add_argument("--ocr", action="store_true", help="Heck-Schriftzuege lesen (braucht easyocr)")
    ap.add_argument("--save", help="Ergebnis speichern, z.B. out.mp4 oder out.jpg")
    ap.add_argument("--no-show", action="store_true", help="kein Fenster anzeigen")
    ap.add_argument("--every", type=int, default=6, help="jedes Auto nur alle N Frames klassifizieren")
    ap.add_argument("--min-px", type=int, default=100, help="Mindestbreite eines Autos in Pixeln")
    ap.add_argument("--thr", type=float, default=0.2, help="Mindest-Sicherheit fuer eine Modellanzeige (0-1)")
    ap.add_argument("--horizon", type=float, default=0.5,
                    help="Hoehe des Horizonts im Bild (0 = oben, 1 = unten), mit --debug einstellen")
    ap.add_argument("--lane-width", type=float, default=0.8,
                    help="Spurbreite am unteren Bildrand als Anteil der Bildbreite, mit --debug einstellen")
    ap.add_argument("--lane-center", type=float, default=0.5,
                    help="Mitte der eigenen Spur (0.5 = Bildmitte), falls die Kamera nicht mittig sitzt")
    ap.add_argument("--clip", choices=list(CLIP_PRESETS), default="mittel",
                    help="Erkennungsmodell: schnell, mittel oder genau (genau braucht eine Grafikkarte)")
    ap.add_argument("--yolo", default="yolo11n.pt", help="YOLO-Gewichte (yolo11s.pt ist genauer, aber langsamer)")
    ap.add_argument("--max-width", type=int, default=1920,
                    help="groessere Videos (z.B. 4K) vorher auf diese Breite verkleinern, 0 = aus")
    ap.add_argument("--no-realtime", action="store_true",
                    help="jedes Frame verarbeiten, auch wenn das Video dadurch langsamer laeuft")
    ap.add_argument("--debug", action="store_true", help="Sicherheitswerte und Rechenzeiten anzeigen")
    args = ap.parse_args()

    pipe = Pipeline(args)
    if Path(args.source).suffix.lower() in IMAGE_EXT:
        run_image(pipe, args)
    else:
        run_video(pipe, args)


if __name__ == "__main__":
    main()
