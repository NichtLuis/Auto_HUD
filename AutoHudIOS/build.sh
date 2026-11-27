#!/bin/bash
# Baut AutoHud.ipa (unsigniert). Wird von .github/workflows/ios.yml auf einem Mac aufgerufen.
set -euo pipefail
cd "$(dirname "$0")"

echo "== Core-ML-Modelle kompilieren =="
for m in yolo clip_visual; do
  if [ -d "Models/$m.mlpackage" ]; then
    rm -rf "Models/$m.mlmodelc"
    xcrun coremlcompiler compile "Models/$m.mlpackage" Models/
    rm -rf "Models/$m.mlpackage"
  fi
  test -d "Models/$m.mlmodelc" || { echo "Models/$m.mlmodelc fehlt"; exit 1; }
done
ls -la Models

echo "== Xcode-Projekt erzeugen =="
brew list xcodegen >/dev/null 2>&1 || brew install xcodegen
xcodegen generate

echo "== App bauen =="
set +e
xcodebuild -project AutoHud.xcodeproj -scheme AutoHud -configuration Release \
  -sdk iphoneos -destination "generic/platform=iOS" -derivedDataPath build \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" \
  build > build.log 2>&1
status=$?
set -e
grep -E "error:|BUILD (SUCCEEDED|FAILED)" build.log || true
[ $status -eq 0 ] || exit $status

echo "== IPA packen =="
rm -rf Payload AutoHud.ipa
mkdir -p Payload
cp -R build/Build/Products/Release-iphoneos/AutoHud.app Payload/
ls Payload/AutoHud.app/Models
zip -qry AutoHud.ipa Payload
ls -lh AutoHud.ipa
