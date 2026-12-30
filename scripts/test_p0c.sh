#!/usr/bin/env bash
# P0c automated checks before asking user to验收 in Notes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MACOSASR_ROOT="$ROOT"
cd "$ROOT"

SWIFT_SOURCES=(
  MacApp/macosAsrApp/AppConfig.swift
  MacApp/macosAsrApp/ConfigManager.swift
  MacApp/macosAsrApp/ScreenContextReader.swift
  MacApp/macosAsrApp/SystemAudioMuter.swift
  MacApp/macosAsrApp/FloatingHUDController.swift
  MacApp/macosAsrApp/SettingsWindowController.swift
  MacApp/macosAsrApp/AppLogger.swift
  MacApp/macosAsrApp/ProjectPaths.swift
  MacApp/macosAsrApp/TextInjector.swift
  MacApp/macosAsrApp/InjectionStateMachine.swift
  MacApp/macosAsrApp/DaemonClient.swift
  MacApp/macosAsrApp/SessionLifecycle.swift
  MacApp/macosAsrApp/DaemonManager.swift
  MacApp/macosAsrApp/LiveDictationController.swift
  MacApp/macosAsrApp/GlobalHotkeyMonitor.swift
  MacApp/macosAsrApp/AppDelegate.swift
  MacApp/macosAsrApp/main.swift
)

echo "== P0c-1: swiftc compile MacApp sources =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  -framework ApplicationServices \
  -framework Carbon \
  -framework CoreAudio \
  "${SWIFT_SOURCES[@]}" \
  -o /tmp/macosAsrApp_build_check
echo "PASS compile"

echo "== P0c-2: production DaemonClient Unix socket & UTF-8/ping self-test =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Foundation \
  MacApp/macosAsrApp/DaemonClient.swift \
  MacApp/Tools/daemon_client_selftest.swift \
  -o /tmp/macosAsr_daemon_client_selftest
/tmp/macosAsr_daemon_client_selftest

echo "== P0c-3: production AppLogger async rotation self-test =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Foundation \
  MacApp/macosAsrApp/ProjectPaths.swift \
  MacApp/macosAsrApp/AppLogger.swift \
  MacApp/Tools/app_logger_selftest.swift \
  -o /tmp/macosAsr_app_logger_selftest
/tmp/macosAsr_app_logger_selftest

echo "== P2-3: production injection queue self-test =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  -framework ApplicationServices \
  -framework Carbon \
  MacApp/macosAsrApp/ProjectPaths.swift \
  MacApp/macosAsrApp/AppLogger.swift \
  MacApp/macosAsrApp/TextInjector.swift \
  MacApp/macosAsrApp/InjectionStateMachine.swift \
  MacApp/macosAsrApp/GlobalHotkeyMonitor.swift \
  MacApp/Tools/RecordingInjector.swift \
  MacApp/Tools/injection_queue_selftest.swift \
  -o /tmp/macosAsr_injection_queue_selftest
/tmp/macosAsr_injection_queue_selftest

echo "== P2-4: production session lifecycle self-test =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  -framework ApplicationServices \
  -framework Carbon \
  MacApp/macosAsrApp/ProjectPaths.swift \
  MacApp/macosAsrApp/AppLogger.swift \
  MacApp/macosAsrApp/TextInjector.swift \
  MacApp/macosAsrApp/InjectionStateMachine.swift \
  MacApp/macosAsrApp/SessionLifecycle.swift \
  MacApp/Tools/RecordingInjector.swift \
  MacApp/Tools/session_lifecycle_selftest.swift \
  -o /tmp/macosAsr_session_lifecycle_selftest
/tmp/macosAsr_session_lifecycle_selftest

echo "== HUD-1: multi-display HUD anchor & cross-display drag self-test =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  MacApp/macosAsrApp/ProjectPaths.swift \
  MacApp/macosAsrApp/AppLogger.swift \
  MacApp/macosAsrApp/AppConfig.swift \
  MacApp/macosAsrApp/ConfigManager.swift \
  MacApp/macosAsrApp/FloatingHUDController.swift \
  MacApp/Tools/hud_multiscreen_selftest.swift \
  -o /tmp/macosAsr_hud_multiscreen_selftest
/tmp/macosAsr_hud_multiscreen_selftest

echo "== 1B: SystemAudioMuter CoreAudio guardrails & config compatibility self-test =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  -framework CoreAudio \
  MacApp/macosAsrApp/ProjectPaths.swift \
  MacApp/macosAsrApp/AppLogger.swift \
  MacApp/macosAsrApp/AppConfig.swift \
  MacApp/macosAsrApp/SystemAudioMuter.swift \
  MacApp/Tools/system_audio_muter_selftest.swift \
  -o /tmp/macosAsr_system_audio_muter_selftest
/tmp/macosAsr_system_audio_muter_selftest

echo "== Settings-1: hotwords EditablePlainTextView shortcuts & in-process injection self-test =="
swiftc -Onone \
  -target arm64-apple-macosx15.0 \
  -framework Cocoa \
  -framework ApplicationServices \
  -framework Carbon \
  MacApp/macosAsrApp/ProjectPaths.swift \
  MacApp/macosAsrApp/AppLogger.swift \
  MacApp/macosAsrApp/AppConfig.swift \
  MacApp/macosAsrApp/ConfigManager.swift \
  MacApp/macosAsrApp/FloatingHUDController.swift \
  MacApp/macosAsrApp/SettingsWindowController.swift \
  MacApp/macosAsrApp/ScreenContextReader.swift \
  MacApp/macosAsrApp/TextInjector.swift \
  MacApp/macosAsrApp/InjectionStateMachine.swift \
  MacApp/Tools/settings_editor_selftest.swift \
  -o /tmp/macosAsr_settings_editor_selftest
/tmp/macosAsr_settings_editor_selftest

echo ""
echo "All automated P0c checks passed."
echo "Build .app: ./scripts/build_macapp.sh"
echo "Manual: open MacApp/build/macosAsrApp.app → Accessibility → Notes → Live Dictation"
