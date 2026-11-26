# Auto-HUD Android-App

Handy quer in die Halterung, Rückkamera nach vorne. Die App zeigt drei Zeilen mit Pfeil (linke Spur, eigene Spur, rechte Spur) mit Modell, PS/kg und Vmax des jeweils nächsten Autos.

## 1. Modelle am PC vorbereiten (einmalig)

Im Ordner `auto_hud`:

```
pip install onnx onnxruntime
python export_mobile.py
```

Das legt `yolo.onnx`, `clip_visual.onnx`, `text_emb.bin` und `cars.json` direkt in `AutoHudApp/app/src/main/assets`. Beide Ordner müssen dafür nebeneinander liegen, sonst den Zielordner mit `--out` angeben.

Nach jeder Änderung an `cars.csv` oder `badges.csv` nochmal ausführen und die App neu installieren.

## 2. App bauen

1. Android Studio installieren und `AutoHudApp` öffnen (File > Open).
2. Gradle-Sync abwarten. Falls Android Studio ein Update für das Android-Gradle-Plugin anbietet, kannst du es annehmen.
3. Am Handy Entwickleroptionen und USB-Debugging einschalten, Handy per USB anschließen.
4. Oben auf den grünen Play-Knopf drücken.

## Bedienung

- **Tippen** auf den Bildschirm: zwischen schwarzem HUD und Kamerabild wechseln.
- **⚙ oben rechts**: Einstellungen. Dabei wird das Kamerabild mit gelben Hilfslinien gezeigt. Schieb Horizont, Spurbreite und Spurmitte so, dass die Linien auf den echten Spuren liegen. Die Werte werden gespeichert.
- Schriftzug-Erkennung (RS6, M2, GTI ...) lässt sich dort ein- und ausschalten.

## Aufbau

| Datei | Aufgabe |
|---|---|
| `MainActivity.kt` | Kamera, Oberfläche, Einstellungen |
| `Engine.kt` | Ablauf: YOLO jedes Bild, CLIP und Texterkennung im Hintergrund |
| `Detector.kt` | YOLO, findet Autos |
| `ClipClassifier.kt` | CLIP-Bildteil, vergleicht mit den vorberechneten Modellen |
| `Tracker.kt` | verfolgt Autos über mehrere Bilder und sammelt die Ergebnisse |
| `Geometry.kt` | Spur-Zuordnung, Hilfsfunktionen |
| `OverlayView.kt` | zeichnet das HUD |
| `CarDb.kt` | lädt `cars.json` und `text_emb.bin` |

Fehlermeldungen findest du in Android Studio unter **Logcat**, Filter `AutoHud`.
