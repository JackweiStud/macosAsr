#!/usr/bin/env bash
# Build standalone release artifacts: dist/macosAsr.app, .zip, .dmg, SHA256SUMS.txt
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION_TAG="${1:-v2.0.0}"
SHORT_VERSION="${VERSION_TAG#v}"
APP_NAME="macosAsr"
BIN_NAME="macosAsrApp"
DIST_DIR="$ROOT/dist"
APP="$DIST_DIR/${APP_NAME}.app"
SRC="$ROOT/MacApp/macosAsrApp"

rm -rf "$DIST_DIR"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/python"

# Expand Info.plist BEFORE swiftc so __TEXT,__info_plist matches the final release bundle metadata.
APP_PLIST="$APP/Contents/Info.plist"
cp "$SRC/Info.plist" "$APP_PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleExecutable $BIN_NAME" "$APP_PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier com.macosasr.app" "$APP_PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleName $APP_NAME" "$APP_PLIST"
/usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string $APP_NAME" "$APP_PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName $APP_NAME" "$APP_PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $SHORT_VERSION" "$APP_PLIST"
/usr/libexec/PlistBuddy -c "Set :LSMinimumSystemVersion 15.0" "$APP_PLIST"
/usr/libexec/PlistBuddy -c "Add :CFBundleIconFile string AppIcon" "$APP_PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Set :CFBundleIconFile AppIcon" "$APP_PLIST"

echo "== [release] Compiling ${APP_NAME} (${VERSION_TAG}) =="
swiftc -O -whole-module-optimization \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  -framework ApplicationServices \
  -framework Carbon \
  -framework CoreAudio \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$APP_PLIST" \
  "$SRC/main.swift" \
  "$SRC/AppConfig.swift" \
  "$SRC/ConfigManager.swift" \
  "$SRC/ScreenContextReader.swift" \
  "$SRC/SystemAudioMuter.swift" \
  "$SRC/FloatingHUDController.swift" \
  "$SRC/SettingsWindowController.swift" \
  "$SRC/AppLogger.swift" \
  "$SRC/ProjectPaths.swift" \
  "$SRC/TextInjector.swift" \
  "$SRC/InjectionStateMachine.swift" \
  "$SRC/DaemonClient.swift" \
  "$SRC/SessionLifecycle.swift" \
  "$SRC/DaemonManager.swift" \
  "$SRC/LiveDictationController.swift" \
  "$SRC/GlobalHotkeyMonitor.swift" \
  "$SRC/AppDelegate.swift" \
  -o "$APP/Contents/MacOS/$BIN_NAME"

if [[ ! -f "$ROOT/MacApp/Assets/AppIcon.icns" || "$ROOT/MacApp/Assets/AppIcon.png" -nt "$ROOT/MacApp/Assets/AppIcon.icns" ]]; then
  "$ROOT/scripts/build_icon.sh"
fi
cp "$ROOT/MacApp/Assets/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
cp "$ROOT/scripts/bootstrap_runtime.sh" "$APP/Contents/Resources/bootstrap_runtime.sh"
chmod +x "$APP/Contents/Resources/bootstrap_runtime.sh"
cp "$ROOT/requirements.txt" "$APP/Contents/Resources/python/requirements.txt"
cp "$ROOT/LICENSE" "$APP/Contents/Resources/LICENSE"
cp "$ROOT/NOTICE" "$APP/Contents/Resources/NOTICE"

rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='phonetics.py' "$ROOT/asr/" "$APP/Contents/Resources/python/asr/"
rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='cli_client.py' "$ROOT/asr_daemon/" "$APP/Contents/Resources/python/asr_daemon/"

chmod +x "$APP/Contents/MacOS/$BIN_NAME"

echo "== [release] Signing bundle (portable ad-hoc) =="
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

ZIP_NAME="${APP_NAME}-${VERSION_TAG}-arm64.zip"
DMG_NAME="${APP_NAME}-${VERSION_TAG}-arm64.dmg"

echo "== [release] Packaging ${ZIP_NAME} =="
ditto -c -k --sequesterRsrc --keepParent "$APP" "$DIST_DIR/$ZIP_NAME"

echo "== [release] Packaging ${DMG_NAME} =="
DMG_STAGE="$(mktemp -d)"
trap 'rm -rf "$DMG_STAGE"' EXIT
cp -R "$APP" "$DMG_STAGE/${APP_NAME}.app"
ln -s /Applications "$DMG_STAGE/Applications"
hdiutil create -volname "$APP_NAME" -srcfolder "$DMG_STAGE" -ov -format UDZO "$DIST_DIR/$DMG_NAME" >/dev/null

(
  cd "$DIST_DIR"
  shasum -a 256 "$DMG_NAME" "$ZIP_NAME" > SHA256SUMS.txt
)

echo ""
echo "== [release] Done =="
ls -lh "$DIST_DIR/$DMG_NAME" "$DIST_DIR/$ZIP_NAME" "$DIST_DIR/SHA256SUMS.txt"
cat "$DIST_DIR/SHA256SUMS.txt"
