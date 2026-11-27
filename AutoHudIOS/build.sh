#!/bin/bash
# Baut AutoHud.ipa (unsigniert). Wird von .github/workflows/ios.yml auf einem Mac aufgerufen.
set -euo pipefail
cd "$(dirname "$0")"

brew list xcodegen >/dev/null 2>&1 || brew install xcodegen
xcodegen generate

# Systemeigenes git benutzen und keine Anmeldedaten verlangen (oeffentliche Pakete)
export GIT_TERMINAL_PROMPT=0
git config --global --unset-all http.https://github.com/.extraheader || true

echo "== Pakete laden =="
xcodebuild -resolvePackageDependencies -project AutoHud.xcodeproj -scheme AutoHud \
  -scmProvider system -clonedSourcePackagesDirPath build/SourcePackages 2>&1 | tee resolve.log

echo "== App bauen =="
set +e
xcodebuild -project AutoHud.xcodeproj -scheme AutoHud -configuration Release \
  -sdk iphoneos -destination "generic/platform=iOS" -derivedDataPath build \
  -scmProvider system -clonedSourcePackagesDirPath build/SourcePackages \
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
zip -qry AutoHud.ipa Payload
ls -lh AutoHud.ipa
