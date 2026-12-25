import Cocoa

// Minimal stub so SettingsWindowController compiles standalone without IPC/DaemonClient.
final class DaemonManager {
    static let shared = DaemonManager()
    private(set) var pushes = 0
    func pushRuntimeDictationSettings() { pushes += 1 }
}

private func check(_ condition: @autoclosure () -> Bool, _ message: String) {
    if !condition() {
        fputs("FAIL: \(message)\n", stderr)
        exit(1)
    }
}

private final class DirtyTracker: NSObject, NSTextViewDelegate {
    var changeCount = 0
    func textDidChange(_ notification: Notification) {
        changeCount += 1
    }
}

private func keyEvent(
    chars: String,
    ignoringModifiers: String? = nil,
    modifiers: NSEvent.ModifierFlags,
    keyCode: UInt16
) -> NSEvent {
    guard let ev = NSEvent.keyEvent(
        with: .keyDown,
        location: .zero,
        modifierFlags: modifiers,
        timestamp: ProcessInfo.processInfo.systemUptime,
        windowNumber: 0,
        context: nil,
        characters: chars,
        charactersIgnoringModifiers: ignoringModifiers ?? chars,
        isARepeat: false,
        keyCode: keyCode
    ) else {
        fatalError("failed to synthesize NSEvent")
    }
    return ev
}

@main
struct SettingsEditorSelfTest {
    static func main() {
        _ = NSApplication.shared
        let legacy = try! JSONDecoder().decode(AppConfig.self, from: Data("{}".utf8))
        check(legacy.unitNormalizationEnabled && AppConfig.defaults.unitNormalizationEnabled, "unit defaults")
        var changed = legacy
        changed.unitNormalizationEnabled = false
        let saved = try! JSONEncoder().encode(changed)
        let restored = try! JSONDecoder().decode(AppConfig.self, from: saved)
        check(restored == changed, "unit opt-out did not persist")
        // Exercise the real settings action without touching the user's preferences.
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: temp) }
        setenv("MACOSASR_APP_SUPPORT_DIR", temp.path, 1)
        check(ProjectPaths.appSupportDir.path == temp.path, "settings test needs an isolated config")
        let root = SettingsWindowController.shared.window!.contentView!
        root.layoutSubtreeIfNeeded()
        func unitButton(_ view: NSView) -> NSButton? {
            if let button = view as? NSButton, button.title.hasPrefix("Format technical units") {
                return button
            }
            for child in view.subviews {
                if let found = unitButton(child) { return found }
            }
            return nil
        }
        guard let button = unitButton(root) else { fatalError("missing unit setting") }
        check(button.state == .on && !button.isHidden && button.frame.width >= button.intrinsicContentSize.width,
              "unit checkbox should default on and fit the settings window")
        for expected in [false, true] {
            button.performClick(nil)
            let data = try! Data(contentsOf: temp.appendingPathComponent("config.json"))
            let config = try! JSONDecoder().decode(AppConfig.self, from: data)
            check(config.unitNormalizationEnabled == expected && !config.oralPolishEnabled,
                  "unit checkbox should save independently")
        }
        check(DaemonManager.shared.pushes == 2, "each click must push runtime settings")
        print("PASS: Technical unit checkbox, legacy defaults, persistence and runtime update requests")
        let pb = NSPasteboard.withUniqueName()
        defer { pb.releaseGlobally() }

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 480, height: 160),
            styleMask: [.titled],
            backing: .buffered,
            defer: false
        )
        let editor = EditablePlainTextView(frame: NSRect(x: 0, y: 0, width: 440, height: 80))
        editor.isEditable = true
        editor.isSelectable = true
        editor.isRichText = false
        editor.allowsUndo = true
        editor.pasteboardForTesting = pb
        let tracker = DirtyTracker()
        editor.delegate = tracker
        window.contentView?.addSubview(editor)
        check(window.makeFirstResponder(editor), "could not focus EditablePlainTextView")

        func press(_ ev: NSEvent) -> Bool {
            let handled = window.performKeyEquivalent(with: ev)
            // Let UndoManager close the per-event undo group just like real NSApp event dispatch.
            RunLoop.current.run(until: Date().addingTimeInterval(0.005))
            return handled
        }

        // 1. Standard ⌘V paste inserts plain text and fires textDidChange.
        pb.clearContents()
        pb.setString("macosAsr, Qwen3-ASR, 示波器", forType: .string)
        check(press(keyEvent(chars: "v", modifiers: .command, keyCode: 9)),
              "⌘V was not handled by EditablePlainTextView")
        check(editor.string == "macosAsr, Qwen3-ASR, 示波器", "⌘V content mismatch: \(editor.string)")
        check(tracker.changeCount == 1, "⌘V did not trigger textDidChange")

        // 2. Non-ASCII IME charactersIgnoringModifiers still resolves physical keyCode=9 (V).
        pb.clearContents()
        pb.setString(", Obsidian", forType: .string)
        check(
            press(keyEvent(chars: "粘贴", ignoringModifiers: "粘贴", modifiers: .command, keyCode: 9)),
            "IME fallback ⌘V was not handled"
        )
        check(editor.string == "macosAsr, Qwen3-ASR, 示波器, Obsidian", "IME ⌘V mismatch: \(editor.string)")
        check(tracker.changeCount == 2, "IME ⌘V did not trigger textDidChange")

        // 3. ⌘A (Select All) + ⌘C (Copy).
        pb.clearContents()
        check(press(keyEvent(chars: "a", modifiers: .command, keyCode: 0)), "⌘A failed")
        check(press(keyEvent(chars: "c", modifiers: .command, keyCode: 8)), "⌘C failed")
        check(pb.string(forType: .string) == "macosAsr, Qwen3-ASR, 示波器, Obsidian", "⌘C pasteboard mismatch")

        // 4. ⌘X (Cut).
        pb.clearContents()
        check(press(keyEvent(chars: "x", modifiers: .command, keyCode: 7)), "⌘X failed")
        check(editor.string.isEmpty, "⌘X did not cut selected text")
        check(pb.string(forType: .string) == "macosAsr, Qwen3-ASR, 示波器, Obsidian", "⌘X did not copy cut text")

        // 5. ⌘Z (Undo) + ⌘⇧Z (Redo).
        check(press(keyEvent(chars: "z", modifiers: .command, keyCode: 6)), "⌘Z failed")
        check(editor.string == "macosAsr, Qwen3-ASR, 示波器, Obsidian", "⌘Z did not restore cut text: \(editor.string)")
        check(
            press(keyEvent(chars: "Z", ignoringModifiers: "z", modifiers: [.command, .shift], keyCode: 6)),
            "⌘⇧Z failed"
        )
        check(editor.string.isEmpty, "⌘⇧Z did not redo cut")

        // 6. ⌘⌥⇧V (Paste and Match Style).
        pb.clearContents()
        pb.setString("FastAPI, MLX", forType: .string)
        check(
            press(keyEvent(chars: "v", modifiers: [.command, .option, .shift], keyCode: 9)),
            "⌘⌥⇧V failed"
        )
        check(editor.string == "FastAPI, MLX", "⌘⌥⇧V content mismatch: \(editor.string)")

        // 7. Unfocused editor must not intercept key equivalents.
        _ = window.makeFirstResponder(nil)
        check(
            !editor.performKeyEquivalent(with: keyEvent(chars: "v", modifiers: .command, keyCode: 9)),
            "unfocused editor intercepted ⌘V"
        )

        print("PASS: Settings hotwords EditablePlainTextView ⌘V/⌘C/⌘X/⌘A/⌘Z/⌘⇧Z self-test (7 cases)")
    }
}
