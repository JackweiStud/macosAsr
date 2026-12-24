#!/usr/bin/env bash
# Build macosAsrApp.app (swiftc + bundle layout; Command Line Tools only).
# Stages into a temporary directory and atomically replaces the previous bundle
# only after compilation and signing succeed, so failed builds never destroy
# the last working app.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MACOSASR_ROOT="$ROOT"
APP_NAME="macosAsrApp"
BUILD_DIR="$ROOT/MacApp/build"
APP="$BUILD_DIR/$APP_NAME.app"
SRC="$ROOT/MacApp/macosAsrApp"

mkdir -p "$BUILD_DIR"
STAGE_DIR="$(mktemp -d "$BUILD_DIR/.stage-${APP_NAME}-XXXXXX")"
BACKUP_DIR=""
BACKUP_APP=""
INSTALLED=0

restore_backup_if_needed() {
  if [[ "$INSTALLED" -eq 0 && -n "$BACKUP_APP" && -e "$BACKUP_APP" ]]; then
    if [[ ! -e "$APP" ]]; then
      if mv "$BACKUP_APP" "$APP"; then
        echo "[info] restored previous bundle to $APP" >&2
        BACKUP_APP=""
        if [[ -n "$BACKUP_DIR" && -d "$BACKUP_DIR" ]]; then
          rmdir "$BACKUP_DIR" 2>/dev/null || true
          BACKUP_DIR=""
        fi
      else
        echo "[error] failed to restore previous bundle; recoverable backup preserved at: $BACKUP_APP" >&2
      fi
    else
      echo "[warn] preserving previous bundle backup at: $BACKUP_APP" >&2
    fi
  fi
}

cleanup() {
  local rc=$?
  set +e
  trap '' INT TERM HUP
  restore_backup_if_needed
  if [[ "$INSTALLED" -eq 1 && -n "$BACKUP_DIR" && -d "$BACKUP_DIR" ]]; then
    rm -rf "$BACKUP_DIR"
  elif [[ -n "$BACKUP_DIR" && -d "$BACKUP_DIR" ]]; then
    rmdir "$BACKUP_DIR" 2>/dev/null || true
  fi
  if [[ -n "${STAGE_DIR:-}" && -d "$STAGE_DIR" ]]; then
    rm -rf "$STAGE_DIR"
  fi
  exit "$rc"
}

on_signal() {
  local sig="$1"
  local code="$2"
  trap - INT TERM HUP
  echo "[error] build interrupted by SIG${sig}" >&2
  exit "$code"
}

trap cleanup EXIT
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'on_signal HUP 129' HUP

STAGED_APP="$STAGE_DIR/$APP_NAME.app"
mkdir -p "$STAGED_APP/Contents/MacOS" "$STAGED_APP/Contents/Resources"

# Expand Info.plist BEFORE swiftc so __TEXT,__info_plist matches the final bundle metadata.
PLIST="$STAGED_APP/Contents/Info.plist"
cp "$SRC/Info.plist" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleExecutable $APP_NAME" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier com.macosasr.app" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleName $APP_NAME" "$PLIST"
/usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string macosAsr" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName macosAsr" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :LSMinimumSystemVersion 15.0" "$PLIST"
/usr/libexec/PlistBuddy -c "Add :CFBundleIconFile string AppIcon" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Set :CFBundleIconFile AppIcon" "$PLIST"

swiftc -O -whole-module-optimization \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  -framework ApplicationServices \
  -framework Carbon \
  -framework CoreAudio \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$PLIST" \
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
  -o "$STAGED_APP/Contents/MacOS/$APP_NAME"

if [[ ! -f "$ROOT/MacApp/Assets/AppIcon.icns" || "$ROOT/MacApp/Assets/AppIcon.png" -nt "$ROOT/MacApp/Assets/AppIcon.icns" ]]; then
  "$ROOT/scripts/build_icon.sh"
fi
cp "$ROOT/MacApp/Assets/AppIcon.icns" "$STAGED_APP/Contents/Resources/AppIcon.icns"
chmod +x "$STAGED_APP/Contents/MacOS/$APP_NAME"

# 优先用稳定证书 macosAsr Local（rebuild 后辅助功能授权不失效）
# 没有时 fallback 到 ad-hoc（首次或新机器）
SIGN_IDENTITY="macosAsr Local"
sign_with_timeout() {
  local target="$1"
  local pid
  codesign --force --deep --sign "$SIGN_IDENTITY" "$target" 2>&1 &
  pid=$!
  local i=0
  while kill -0 "$pid" 2>/dev/null; do
    i=$((i + 1))
    if [ "$i" -gt 20 ]; then
      kill -TERM "$pid" 2>/dev/null || true
      sleep 0.3
      kill -KILL "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      echo "[warn] codesign hung >10s (likely keychain ACL prompt)" >&2
      return 124
    fi
    sleep 0.5
  done
  wait "$pid"
  return $?
}

if ! command -v codesign >/dev/null 2>&1; then
  echo "[error] codesign tool not found; refusing to install unsigned bundle" >&2
  exit 1
fi

if command -v security >/dev/null 2>&1 && security find-certificate -c "$SIGN_IDENTITY" >/dev/null 2>&1; then
  if sign_with_timeout "$STAGED_APP"; then
    echo "Signed with: $SIGN_IDENTITY"
  else
    echo "[warn] fallback to ad-hoc — run ./scripts/create_codesign_cert.sh first" >&2
    echo "       to set keychain ACL once and avoid this" >&2
    rc=0
    codesign --force --deep --sign - "$STAGED_APP" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
      echo "[error] ad-hoc codesign failed (exit $rc); keeping previous bundle untouched" >&2
      exit "$rc"
    fi
  fi
else
  echo "[info] cert '$SIGN_IDENTITY' not found, using ad-hoc"
  echo "[hint] run ./scripts/create_codesign_cert.sh to create stable cert"
  rc=0
  codesign --force --deep --sign - "$STAGED_APP" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    echo "[error] ad-hoc codesign failed (exit $rc); keeping previous bundle untouched" >&2
    exit "$rc"
  fi
fi

rc=0
codesign --verify --deep --strict "$STAGED_APP" || rc=$?
if [[ "$rc" -ne 0 ]]; then
  echo "[error] codesign strict verification failed (exit $rc); keeping previous bundle untouched" >&2
  exit "$rc"
fi

# Atomically swap staged bundle into place; keep backup outside STAGE_DIR so rollback
# failures or signals between moves never destroy the previous working bundle.
if [[ -e "$APP" ]]; then
  BACKUP_DIR="$(mktemp -d "$BUILD_DIR/.backup-${APP_NAME}-XXXXXX")"
  BACKUP_APP="$BACKUP_DIR/$APP_NAME.app"
  mv "$APP" "$BACKUP_APP"
fi
rc=0
mv "$STAGED_APP" "$APP" || rc=$?
if [[ "$rc" -ne 0 ]]; then
  echo "[error] failed to install built bundle at $APP (exit $rc)" >&2
  exit "$rc"
fi
INSTALLED=1
rm -f "$BUILD_DIR/$APP_NAME"

echo "Built: $APP"
echo "Run: open --env MACOSASR_ROOT=$ROOT \"$APP\""
