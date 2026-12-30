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
        defer {
            AppLogger.flush()
            AppLogger.configureForTesting(logFile: nil)
            try? FileManager.default.removeItem(at: temp)
        }
        setenv("MACOSASR_APP_SUPPORT_DIR", temp.path, 1)
        AppLogger.configureForTesting(logFile: temp.appendingPathComponent("settings_editor_selftest.log"))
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

        testInProcessDictationAndConcurrentLayoutDeadlockRegression()
    }

    private static func pumpMainRunLoop(until condition: () -> Bool, timeout: TimeInterval = 5.0) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() && Date() < deadline {
            RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.005))
        }
        return condition()
    }

    private static func testInProcessDictationAndConcurrentLayoutDeadlockRegression() {
        let ownPID = ProcessInfo.processInfo.processIdentifier

        // 1. ScreenContextReader must skip own PID even when bundle ID is not com.macosasr.app.
        check(ScreenContextReader.capture(from: NSRunningApplication.current) == nil,
              "ScreenContextReader must skip own process by PID")

        // 2. Build a real Settings-like window with EditablePlainTextView + button + secure field.
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 520, height: 220),
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false
        )
        let scroll = NSScrollView(frame: NSRect(x: 16, y: 80, width: 488, height: 110))
        let editor = EditablePlainTextView(frame: NSRect(x: 0, y: 0, width: 488, height: 110))
        editor.isEditable = true
        editor.isSelectable = true
        editor.isRichText = false
        editor.allowsUndo = true
        editor.string = "macosAsr, "
        editor.setSelectedRange(NSRange(location: (editor.string as NSString).length, length: 0))
        let tracker = DirtyTracker()
        editor.delegate = tracker
        scroll.documentView = editor
        window.contentView?.addSubview(scroll)

        let button = NSButton(title: "Reset Defaults", target: nil, action: nil)
        button.frame = NSRect(x: 16, y: 40, width: 120, height: 24)
        window.contentView?.addSubview(button)

        let secureField = NSSecureTextField(frame: NSRect(x: 160, y: 40, width: 200, height: 24))
        window.contentView?.addSubview(secureField)

        check(window.makeFirstResponder(editor), "failed to focus EditablePlainTextView")

        let frontPIDLock = NSLock()
        var frontPID: pid_t = ownPID
        let backend = SystemTextInjectionBackend(
            ownPID: ownPID,
            frontmostAppProvider: {
                frontPIDLock.lock()
                defer { frontPIDLock.unlock() }
                return (frontPID, "com.macosasr.app")
            },
            keyWindowProvider: { window },
            mainThreadTimeout: 0.5
        )
        let injector = TextInjector(backend: backend)
        let state = InjectionStateMachine(injector: injector)

        // 3. Probe on main thread must return inProcessTextView (NEVER axElement), non-web, verified.
        guard case let .ready(token) = injector.probeTarget() else {
            fatalError("FAIL: expected ready target for focused own-process EditablePlainTextView")
        }
        if case .inProcessTextView = token.element {
            // Expected non-AX in-process identity.
        } else {
            fatalError("FAIL: own-process target must use .inProcessTextView, never .axElement")
        }
        check(token.supportsVerifiedAX && token.acceptsText && !token.isWebEditor,
              "own-process EditablePlainTextView token capabilities mismatch")
        check(!state.prefersHUDDraftForCurrentTarget(),
              "focused own-process EditablePlainTextView should support verified live writes without HUD downgrade")

        // 4. Stress test the exact AB-BA deadlock scenario:
        //    Background `injectionQueue` executes rapid partial + final + filtered + translate writes
        //    while Main Thread continuously triggers NSWindow/NSTextView layout passes!
        state.onSessionStarted("s-self-live")
        var settledCount = 0
        state.onFinalSettledPreview = { committed, _ in
            if committed != nil {
                DispatchQueue.main.async { settledCount += 1 }
            }
        }

        let utterances: [(Int, [String], String)] = [
            (1, ["Qwen", "Qwen3-ASR"], "Qwen3-ASR, "),
            (2, ["热词", "热词测试"], "热词测试 🚀 "),
            (3, ["Docker", "Docker, K8s"], "Docker, Kubernetes"),
        ]
        for (idx, partials, finalText) in utterances {
            let u = DictationUtterance(sessionID: "s-self-live", utteranceID: idx, startedAt: Double(100 + idx))
            for p in partials {
                state.onPartial(p, utterance: u)
            }
            state.onFinal(finalText, utterance: u, translating: idx == 3)
        }
        // Pump the main runloop while aggressively forcing NSWindow & NSTextView layout (acquiring
        // NSViewHierarchyLock + NSTextContentStorage) — would permanently deadlock if own-PID AX ran off-main.
        let completed = pumpMainRunLoop(until: {
            window.layoutIfNeeded()
            editor.layoutSubtreeIfNeeded()
            _ = state.prefersHUDDraftForCurrentTarget()
            return settledCount == 3
        }, timeout: 5.0)
        check(completed, "in-process dictation deadlocked or timed out under concurrent layout stress")
        check(editor.string == "macosAsr, Qwen3-ASR, 热词测试 🚀 Docker, Kubernetes",
              "in-process dictated text mismatch: \(editor.string)")
        check(tracker.changeCount > 0, "in-process dictation did not fire NSTextViewDelegate.textDidChange")

        // 5. Filtered draft removal deletes only its own verified draft on Main Thread.
        let uFiltered = DictationUtterance(sessionID: "s-self-live", utteranceID: 4, startedAt: 104)
        var cleanupResult: FilteredDraftCleanupOutcome?
        state.onPartial("嗯嗯", utterance: uFiltered)
        state.onFiltered(utterance: uFiltered) { outcome in
            DispatchQueue.main.async { cleanupResult = outcome }
        }
        check(pumpMainRunLoop(until: { cleanupResult != nil }, timeout: 2.0), "filtered cleanup timed out")
        check(cleanupResult == .draftRemoved, "filtered draft was not cleanly removed: \(String(describing: cleanupResult))")
        check(editor.string == "macosAsr, Qwen3-ASR, 热词测试 🚀 Docker, Kubernetes",
              "filtered cleanup corrupted prior text: \(editor.string)")

        // 6. Non-empty selection in hotwords box must NEVER be overwritten.
        let beforeSelection = editor.string
        editor.setSelectedRange(NSRange(location: 0, length: 8))
        var blockedOutcome: TextInjectionOutcome?
        state.onProtectedOutcome = { _, _, outcome, _, _ in
            DispatchQueue.main.async { blockedOutcome = outcome }
        }
        let uSel = DictationUtterance(sessionID: "s-self-live", utteranceID: 5, startedAt: 105)
        state.onFinal("OVERWRITE", utterance: uSel)
        check(pumpMainRunLoop(until: { blockedOutcome != nil }, timeout: 2.0), "selection guard timed out")
        check(blockedOutcome == .targetConflict(reason: "non_empty_selection"),
              "expected non_empty_selection conflict, got \(String(describing: blockedOutcome))")
        check(editor.string == beforeSelection, "non-empty selection was overwritten: \(editor.string)")

        // 7. Non-text control (Reset Defaults button) must NOT accept text or receive stray writes.
        check(window.makeFirstResponder(button), "failed to focus button")
        if case .unavailable = injector.probeTarget() {
            // Expected: Settings button is not a text input target.
        } else {
            fatalError("FAIL: non-text button in Settings must return .unavailable")
        }

        // 8. NSSecureTextField in own process must return .blockedSecureInput.
        check(window.makeFirstResponder(secureField), "failed to focus secure field")
        if case .blockedSecureInput = injector.probeTarget() {
            // Expected: secure field blocked.
        } else {
            fatalError("FAIL: NSSecureTextField in own process must return .blockedSecureInput")
        }

        // 9. Read-only NSTextView in own process must return .unavailable.
        editor.isEditable = false
        check(window.makeFirstResponder(editor), "failed to focus read-only editor")
        if case .unavailable = injector.probeTarget() {
            // Expected: read-only text view rejected.
        } else {
            fatalError("FAIL: read-only NSTextView in own process must return .unavailable")
        }
        editor.isEditable = true

        // 10. Bounded main-thread wait: if main thread is synchronously blocked, runOnMain times out
        //     instead of deadlocking and never executes stale work after main resumes.
        let staleLock = NSLock()
        var staleExecuted = false
        let bgDone = DispatchSemaphore(value: 0)
        var timedOutResult: Int? = -1
        DispatchQueue.global().async {
            timedOutResult = SystemTextInjectionBackend.runOnMain(timeout: 0.05) {
                staleLock.lock()
                staleExecuted = true
                staleLock.unlock()
                return 42
            }
            bgDone.signal()
        }
        // Intentionally block main thread without pumping RunLoop so timeout triggers.
        Thread.sleep(forTimeInterval: 0.12)
        check(bgDone.wait(timeout: .now() + 1.0) == .success, "runOnMain deadlocked when main thread was blocked")
        check(timedOutResult == nil, "runOnMain should return nil on timeout")
        // Now pump RunLoop to verify the timed-out block is skipped when drained.
        _ = pumpMainRunLoop(until: { false }, timeout: 0.05)
        staleLock.lock()
        let ranLate = staleExecuted
        staleLock.unlock()
        check(!ranLate, "timed-out runOnMain work executed late on main thread")

        // 11. Switching focus away from own process mid-utterance must block writes to Settings.
        let beforeFocusSwitch = editor.string
        editor.setSelectedRange(NSRange(location: (editor.string as NSString).length, length: 0))
        check(window.makeFirstResponder(editor), "failed to refocus editor")
        var switchOutcome: TextInjectionOutcome?
        state.onProtectedOutcome = { _, _, outcome, _, _ in
            DispatchQueue.main.async { switchOutcome = outcome }
        }
        let uSwitch = DictationUtterance(sessionID: "s-self-live", utteranceID: 6, startedAt: 106)
        state.onPartial("临时", utterance: uSwitch)
        check(
            pumpMainRunLoop(
                until: { editor.string == beforeFocusSwitch + "临时" && state.hasPendingEditorDraft },
                timeout: 2.0
            ),
            "initial partial before focus switch did not settle"
        )
        frontPIDLock.lock()
        frontPID = 0 // Simulate focus leaving own process
        frontPIDLock.unlock()
        state.onFinal("切走后的内容", utterance: uSwitch)
        check(pumpMainRunLoop(until: { switchOutcome != nil }, timeout: 2.0), "focus switch conflict timed out")
        check(switchOutcome == .targetConflict(reason: "no_focused_target"),
              "expected no_focused_target after leaving own process, got \(String(describing: switchOutcome))")
        check(editor.string == beforeFocusSwitch + "临时",
              "text mutated after focus left own process: \(editor.string)")
        frontPIDLock.lock()
        frontPID = ownPID
        frontPIDLock.unlock()

        // 12. Stop session cleans up cleanly without hanging.
        var stopped = false
        state.onSessionStopped("s-self-live") {
            DispatchQueue.main.async { stopped = true }
        }
        check(pumpMainRunLoop(until: { stopped }, timeout: 2.0), "onSessionStopped timed out")

        print("PASS: In-process Settings dictation, concurrent layout deadlock regression & guardrails (12 cases)")
    }
}
