# Auto-HUD

- `auto_hud/` Python-Programm für den PC (Video, Webcam, Bildschirm) und `export_mobile.py`
- `AutoHudApp/` Android-App
- `.github/workflows/apk.yml` baut die APK automatisch auf GitHub

## APK über GitHub bauen lassen

1. Auf github.com ein neues Repository anlegen (privat geht auch).
2. Den Inhalt dieses Ordners hochladen (mit `.github`). Am einfachsten mit GitHub Desktop oder:
   ```
   git init
   git add .
   git commit -m "Auto-HUD"
   git branch -M main
   git remote add origin https://github.com/DEINNAME/auto-hud.git
   git push -u origin main
   ```
3. Im Repository auf **Actions** gehen. Der Lauf „APK bauen“ startet von selbst und dauert ca. 10 bis 15 Minuten.
4. Wenn er grün ist: Lauf anklicken, unten unter **Artifacts** „AutoHud-APK“ herunterladen. Darin liegt `app-debug.apk`.
5. APK aufs Handy kopieren und öffnen. Android fragt, ob die Installation aus dieser Quelle erlaubt ist, einmal bestätigen.

Bei jeder Änderung (z. B. neue Autos in `cars.csv`) einfach wieder pushen, dann kommt eine neue APK.
