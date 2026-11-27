# Auto-HUD für das iPhone

Gleiche App wie `AutoHudApp`, nur für iOS (Swift). YOLO und CLIP laufen über Core ML (Apples KI-System, nutzt die Neural Engine), statt ML Kit nimmt die App Apples Texterkennung (Vision). `cars.json` und `text_emb.bin` kommen wie bei Android aus `export_mobile.py`, die Core-ML-Modelle aus `export_coreml.py`.

## 1. App bauen lassen (GitHub)

1. Änderungen pushen (GitHub Desktop: Commit, dann Push).
2. Auf github.com im Repository auf **Actions** gehen. Der Lauf **iPhone-App bauen** startet von selbst (oder links auswählen und **Run workflow** drücken).
3. Er dauert ca. 20 bis 30 Minuten (erst Modelle auf Linux, dann App auf einem Mac).
4. Wenn er grün ist: Lauf anklicken, unten unter **Artifacts** „AutoHud-iPhone“ herunterladen und entpacken. Darin liegt `AutoHud.ipa`.

Wenn er rot ist, unter Artifacts „build-log“ herunterladen und mir schicken.

## 2. Aufs iPhone installieren (Sideloadly, Windows)

Einmalig:
1. **iTunes** und **iCloud** direkt von apple.com installieren (nicht die Versionen aus dem Microsoft Store).
2. **Sideloadly** von sideloadly.io installieren.
3. iPhone per Kabel anschließen und „Diesem Computer vertrauen“ bestätigen.
4. Am iPhone: Einstellungen > Datenschutz & Sicherheit > **Entwicklermodus** einschalten (iPhone startet neu).

Installieren:
1. Sideloadly öffnen, `AutoHud.ipa` ins Fenster ziehen.
2. Oben deine Apple-ID eintragen, **Start** drücken, Passwort eingeben.
3. Am iPhone: Einstellungen > Allgemein > VPN & Geräteverwaltung > deine Apple-ID > **Vertrauen**.
4. App öffnen, Kamera erlauben.

Mit einer kostenlosen Apple-ID läuft die App **7 Tage**. Danach einfach Schritt 1 bis 2 nochmal machen.

## Bedienung

Wie bei Android: iPhone quer (Lautstärketasten oben), Rückkamera nach vorne.
- **Tippen**: zwischen schwarzem HUD und Kamerabild wechseln
- **⚙ oben rechts**: Spuren, Zoom und Schriftzug-Erkennung einstellen

## Aufbau

| Datei | Aufgabe |
|---|---|
| `ViewController.swift` | Kamera, Oberfläche, Einstellungen |
| `Engine.swift` | Ablauf: YOLO jedes Bild, CLIP und Texterkennung im Hintergrund |
| `Detector.swift` | YOLO, findet Autos |
| `ClipClassifier.swift` | CLIP-Bildteil, vergleicht mit den vorberechneten Modellen |
| `Tracker.swift` | verfolgt Autos über mehrere Bilder |
| `Geometry.swift` | Spur-Zuordnung, Bild in Tensor umwandeln |
| `OverlayView.swift` | zeichnet das HUD |
| `CarDb.swift` | lädt `cars.json` und `text_emb.bin` |
| `CoreMLUtil.swift` | Core-ML-Modelle laden und ausführen |
| `models.sh`, `export_coreml.py` | Modelle erzeugen (GitHub Actions, Linux) |
| `build.sh` | App bauen (GitHub Actions, Mac) |
| `project.yml` | daraus baut XcodeGen das Xcode-Projekt |
