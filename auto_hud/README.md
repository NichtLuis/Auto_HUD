# Auto-HUD Testversion

Erkennt Autos im Kamerabild, schätzt Marke und Modell und zeigt darüber Modell, PS, PS/kg und Vmax an.

## Installation (PC, Python 3.10+)

```
pip install -r requirements.txt
pip install easyocr          # optional, für --ocr
```

Mit NVIDIA-Grafikkarte vorher PyTorch mit CUDA installieren (pytorch.org), sonst läuft alles auf der CPU. Das geht auch, ist aber langsamer.

Beim ersten Start werden die YOLO-Gewichte (~6 MB) und CLIP (600 MB bis 1,7 GB je nach `--clip`) automatisch geladen.

## Benutzen

```
python hud.py fahrt.mp4                       # Video mit Boxen und PS
python hud.py fahrt.mp4 --ocr --debug         # + Heck-Schriftzüge lesen, Sicherheit anzeigen
python hud.py foto.jpg --save ergebnis.jpg    # einzelnes Foto
python hud.py 0                               # Webcam
python hud.py fahrt.mp4 --clip genau          # bessere Erkennung (Grafikkarte empfohlen)
python hud.py screen                          # Bildschirm 1 live scannen
python hud.py screen2 --region 0,0,1280,720   # nur einen Ausschnitt von Bildschirm 2
python hud.py 0 --hud --mirror v --fullscreen # HUD-Modus: grüner Text auf Schwarz, gespiegelt
```

Beenden mit `q` oder `Esc`.

Videos laufen in Originalgeschwindigkeit: Kommt die Erkennung nicht hinterher, werden Frames übersprungen. Mit `--no-realtime` wird jedes Frame verarbeitet (dann läuft das Video langsamer). Beim Speichern mit `--save` wird immer jedes Frame verarbeitet. Videos größer als Full HD werden automatisch verkleinert (`--max-width`). Mit `--debug` siehst du oben links und alle 2 Sekunden in der Konsole, wie viele Millisekunden Dekodieren, YOLO und CLIP brauchen und wie viele Frames übersprungen wurden.

## So funktioniert es

1. **YOLO** findet Autos und gibt jedem eine feste ID (Tracking).
2. **CLIP** vergleicht jedes Auto mit den Beschreibungen aus `cars.csv`. Das funktioniert ohne Training. Pro Auto wird über mehrere Frames gemittelt, damit die Anzeige nicht springt.
3. **OCR** (optional) liest Schriftzüge wie RS6, M2 oder GTI. Passt die Marke, wird die genaue PS-Zahl aus `badges.csv` genommen.

## Spur-HUD

Im HUD-Modus (`--hud`) gibt es drei Zeilen mit Pfeil: linke Spur, eigene Spur, rechte Spur. Pro Spur wird das nächste Auto mit Modell, PS/kg und Vmax angezeigt. Ohne `--hud` siehst du das gleiche Panel oben links über dem Video.

Die Spuren werden über ein einfaches Perspektiv-Modell geschätzt. Mit `--debug` werden gelbe Hilfslinien eingeblendet, die stellst du so ein, dass sie zu den echten Spuren passen:

- `--horizon 0.5`: Höhe der waagerechten Linie (Horizont), 0 = oben, 1 = unten
- `--lane-width 0.8`: Spurbreite am unteren Bildrand im Verhältnis zur Bildbreite
- `--lane-center 0.5`: wo die Mitte deiner Spur liegt, falls die Kamera nicht mittig sitzt

## Bildschirm scannen

Braucht `pip install mss`. `screen` ist Bildschirm 1, `screen2` Bildschirm 2, `screen0` alle zusammen. Das HUD-Fenster wird unter Windows 10/11 automatisch aus der Aufnahme ausgeblendet, damit es sich nicht selbst scannt. Klappt das nicht, schieb das Fenster auf einen anderen Monitor oder nutze `--region`.

## Erkennungsmodelle (`--clip`)

- `schnell`: ViT-B-32, läuft gut auf der CPU, erkennt am schlechtesten.
- `mittel` (Standard): ViT-B-16, etwas langsamer, merklich besser.
- `genau`: ViT-L-14, deutlich besser bei ähnlichen Modellen, auf der CPU aber sehr langsam.

## Anpassen

- Neue Modelle: Zeile in `cars.csv` anhängen (PS, Leergewicht in kg und Vmax jeweils als Spanne von der schwächsten bis zur stärksten Version). `clip_name` am besten auf Englisch und so, wie man das Auto im Internet suchen würde.
- PS, Gewicht und Vmax sind gerundete Beispielwerte. Bitte prüfen, bevor du dich darauf verlässt.
- `--thr` höher setzen, wenn zu oft falsche Modelle kommen. Niedriger, wenn zu oft „erkenne...“ bleibt.
- `--yolo yolo11s.pt` erkennt weiter entfernte Autos besser, ist aber langsamer.

## Grenzen

- CLIP kennt bekannte Modelle gut, verwechselt aber Generationen und ähnliche Modelle (A4/A6, 3er/5er). Für mehr Genauigkeit später einen eigenen Klassifikator trainieren.
- Von hinten sieht man die Motorisierung nicht. Ohne Schriftzug gibt es deshalb nur eine Spanne.
- Nachts und bei Gegenlicht wird es deutlich schlechter.

## Im Auto

Wenn du nichts speicherst (`--save` weglassen), wird das Bild nur live verarbeitet. Die Anzeige darf nicht ablenken, also nur im HUD-Modus mit wenigen Autos benutzen und nichts während der Fahrt einstellen.
