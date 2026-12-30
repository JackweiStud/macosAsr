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

private final class SlowShouldChangeDelegate: NSObject, NSTextViewDelegate {
    let delaySeconds: TimeInterval
    init(delaySeconds: TimeInterval) { self.delaySeconds = delaySeconds }
    func textView(
        _ textView: NSTextView,
        shouldChangeTextIn affectedCharRange: NSRange,
        replacementString: String?
    ) -> Bool {
        Thread.sleep(forTimeInterval: delaySeconds)
        return true
    }
}

private final class MainThreadDeinitTextView: NSTextView {
    static var deinitCount = 0
    static var allDeinitsOnMain = true
    deinit {
        Self.deinitCount += 1
        if !Thread.isMainThread {
            Self.allDeinitsOnMain = false
        }
    }
}

private final class SpyInProcessBackend: TextInjectionBackend {
    let inner: SystemTextInjectionBackend
    var cgEventPosts = 0
    var stallNextTransactionSeconds: TimeInterval = 0
    var beforeTransaction: (() -> Void)?

    var isAccessibilityTrusted: Bool { true }
    func registerForAccessibilityPrompt() {}
    func isSecureEventInputEnabled() -> Bool { false }

    init(_ inner: SystemTextInjectionBackend) { self.inner = inner }

    func captureFocusedTarget() -> FocusedTargetSnapshot? { inner.captureFocusedTarget() }
    func readSelectedRange(for token: InjectionTargetToken) -> CFRange? { inner.readSelectedRange(for: token) }
    func readSuffixBeforeCaret(for token: InjectionTargetToken, caretLocation: Int, utf16Length: Int) -> String? {
        inner.readSuffixBeforeCaret(for: token, caretLocation: caretLocation, utf16Length: utf16Length)
    }
    func setSelectedRange(_ range: CFRange, for token: InjectionTargetToken) -> Bool {
        inner.setSelectedRange(range, for: token)
    }
    func setSelectedText(_ text: String, for token: InjectionTargetToken) -> AXTextWriteResult {
        inner.setSelectedText(text, for: token)
    }
    func replaceInProcessText(
        removedSuffix: String,
        insertText: String,
        target: InjectionTargetToken,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome? {
        if stallNextTransactionSeconds > 0 {
            let delay = stallNextTransactionSeconds
            stallNextTransactionSeconds = 0
            DispatchQueue.main.async { Thread.sleep(forTimeInterval: delay) }
        }
        beforeTransaction?()
        return inner.replaceInProcessText(
            removedSuffix: removedSuffix,
            insertText: insertText,
            target: target,
            shouldContinue: shouldContinue
        )
    }
    func postBackspace(count: Int, shouldContinue: () -> Bool) -> Bool {
        cgEventPosts += 1
        return true
    }
    func postUnicodeText(_ text: String, targetPID: pid_t?, shouldContinue: () -> Bool, beforeNextChunk: () -> Bool) -> Bool {
        cgEventPosts += 1
        return true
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

        func runOffMain<T>(_ work: @escaping () -> T) -> T {
            let boxLock = NSLock()
            var output: T?
            var finished = false
            DispatchQueue.global().async {
                let value = work()
                boxLock.lock()
                output = value
                finished = true
                boxLock.unlock()
            }
            let ok = pumpMainRunLoop(until: {
                boxLock.lock()
                defer { boxLock.unlock() }
                return finished
            }, timeout: 5.0)
            check(ok, "background helper timed out")
            boxLock.lock()
            defer { boxLock.unlock() }
            return output!
        }

        // 13. P1-1 regression: selection change / real cancellation right before main-thread commit
        //     must NEVER overwrite user-selected text ("KEEPtail" must never become "Xtail").
        do {
            let spy = SpyInProcessBackend(
                SystemTextInjectionBackend(
                    ownPID: ownPID,
                    frontmostAppProvider: { (ownPID, "com.macosasr.app") },
                    keyWindowProvider: { window },
                    mainThreadTimeout: 0.10
                )
            )
            let spyInjector = TextInjector(backend: spy)
            let spyMachine = InjectionStateMachine(injector: spyInjector)
            check(window.makeFirstResponder(editor), "P1-1: failed to focus editor")
            editor.string = "KEEPtail"
            editor.setSelectedRange(NSRange(location: 0, length: 0))

            var settledResult: String? = "UNSET"
            spyMachine.onFinalSettledPreview = { committed, _ in
                DispatchQueue.main.async { settledResult = committed }
            }
            spy.beforeTransaction = {
                DispatchQueue.main.async {
                    _ = spyMachine.onUserInputInterrupted()
                    editor.setSelectedRange(NSRange(location: 0, length: 4))
                }
            }
            spyMachine.onSessionStarted("s-p1-1")
            spyMachine.onFinal("X", utterance: DictationUtterance(sessionID: "s-p1-1", utteranceID: 1, startedAt: 200))
            check(pumpMainRunLoop(until: { settledResult != "UNSET" }, timeout: 3.0), "P1-1: cancel test timed out")
            spy.beforeTransaction = nil
            check(editor.string == "KEEPtail", "P1-1: cancelled write mutated editor: \(editor.string)")
            check(spy.cgEventPosts == 0, "P1-1: unexpected CGEvent fallback")

            // Selection change without cancellation right before transaction executes -> non_empty_selection.
            editor.string = "KEEPtail"
            editor.setSelectedRange(NSRange(location: 0, length: 0))
            guard case let .ready(tok) = spyInjector.probeTarget() else { fatalError("P1-1b: probe failed") }
            spy.beforeTransaction = {
                DispatchQueue.main.async {
                    editor.setSelectedRange(NSRange(location: 0, length: 4))
                }
            }
            let outcome = runOffMain {
                spyInjector.replaceSuffixChecked(removedSuffix: "", insertText: "X", target: tok) { true }
            }
            spy.beforeTransaction = nil
            check(outcome == .targetConflict(reason: "non_empty_selection"),
                  "P1-1b: expected non_empty_selection, got \(outcome)")
            check(editor.string == "KEEPtail", "P1-1b: selection was overwritten: \(editor.string)")
            check(spy.cgEventPosts == 0, "P1-1b: unexpected CGEvent fallback")
        }

        // 14. P1-2 regression: main-thread timeout on BOTH non-empty selection and verified in-process target
        //     must NEVER downgrade to CGEvent keystrokes.
        do {
            let spy = SpyInProcessBackend(
                SystemTextInjectionBackend(
                    ownPID: ownPID,
                    frontmostAppProvider: { (ownPID, "com.macosasr.app") },
                    keyWindowProvider: { window },
                    mainThreadTimeout: 0.08
                )
            )
            let spyInjector = TextInjector(backend: spy)
            let spyMachine = InjectionStateMachine(injector: spyInjector)
            check(window.makeFirstResponder(editor), "P1-2: failed to focus editor")

            // Subcase A: non-empty selection + stalled main thread.
            editor.string = "preserve"
            editor.setSelectedRange(NSRange(location: 0, length: 8))
            guard case let .ready(nonEmptyTok) = spyInjector.probeTarget() else { fatalError("P1-2a: probe failed") }
            check(!nonEmptyTok.supportsVerifiedAX, "P1-2a: non-empty selection should not be verifiedAX")
            spy.stallNextTransactionSeconds = 0.22
            let outA = runOffMain {
                spyInjector.replaceSuffixChecked(removedSuffix: "", insertText: "X", target: nonEmptyTok) { true }
            }
            check(outA == .targetConflict(reason: "in_process_main_thread_timeout"),
                  "P1-2a: expected in_process_main_thread_timeout, got \(outA)")
            check(editor.string == "preserve", "P1-2a: text mutated on timeout: \(editor.string)")
            check(spy.cgEventPosts == 0, "P1-2a: in-process timeout downgraded to CGEvent")

            // Subcase B: verified empty caret + stalled main thread inside InjectionStateMachine.onFinal.
            editor.string = "preserve"
            editor.setSelectedRange(NSRange(location: 8, length: 0))
            var settledB: String? = "UNSET"
            spyMachine.onFinalSettledPreview = { committed, _ in
                DispatchQueue.main.async { settledB = committed }
            }
            spy.stallNextTransactionSeconds = 0.22
            spyMachine.onSessionStarted("s-p1-2b")
            spyMachine.onFinal("X", utterance: DictationUtterance(sessionID: "s-p1-2b", utteranceID: 1, startedAt: 201))
            check(pumpMainRunLoop(until: { settledB != "UNSET" }, timeout: 3.0), "P1-2b: timed out")
            check(settledB == nil, "P1-2b: timed-out final should not report committed")
            check(editor.string == "preserve", "P1-2b: text mutated on verified timeout: \(editor.string)")
            check(spy.cgEventPosts == 0, "P1-2b: verified in-process timeout downgraded to CGEvent")
        }

        // 15. P1-3 regression: slow delegate inside shouldChangeText past timeout -> ZERO late write;
        //     and post-commit stall -> explicitly distinguished as .timedOutAfterCommit.
        do {
            let fastBackend = SystemTextInjectionBackend(
                ownPID: ownPID,
                frontmostAppProvider: { (ownPID, "com.macosasr.app") },
                keyWindowProvider: { window },
                mainThreadTimeout: 0.06
            )
            let fastInjector = TextInjector(backend: fastBackend)
            check(window.makeFirstResponder(editor), "P1-3: failed to focus editor")
            editor.string = "base"
            editor.setSelectedRange(NSRange(location: 4, length: 0))
            guard case let .ready(tok) = fastInjector.probeTarget() else { fatalError("P1-3: probe failed") }

            let slowDelegate = SlowShouldChangeDelegate(delaySeconds: 0.25)
            editor.delegate = slowDelegate
            let outcome = runOffMain {
                fastInjector.replaceSuffixChecked(removedSuffix: "", insertText: "-LATE", target: tok) { true }
            }
            // Wait well past slowDelegate's 0.25s sleep to prove ZERO late write occurs.
            _ = pumpMainRunLoop(until: { false }, timeout: 0.15)
            editor.delegate = tracker
            withExtendedLifetime(slowDelegate) {}
            check(outcome == .targetConflict(reason: "in_process_main_thread_timeout"),
                  "P1-3: expected pre-commit timeout, got \(outcome)")
            check(editor.string == "base", "P1-3: slow delegate caused late write after timeout: \(editor.string)")

            // Subcase B: post-commit stall returns .timedOutAfterCommit (truthful write uncertainty).
            let postCommitOutcome: MainThreadExecutionOutcome<Int> = runOffMain {
                SystemTextInjectionBackend.runOnMainTransactional(timeout: 0.04, postCommitGrace: 0.05) { gate in
                    check(gate.tryBeginCommit(), "P1-3b: expected commit gate acquisition")
                    Thread.sleep(forTimeInterval: 0.18)
                    return 1
                }
            }
            if case .timedOutAfterCommit = postCommitOutcome {
                // Expected.
            } else {
                fatalError("FAIL: P1-3b expected .timedOutAfterCommit, got \(postCommitOutcome)")
            }
        }

        // 16. P1-4 regression: two NSTextFields sharing the same window fieldEditor MUST NOT match
        //     across controls or write text from field A into field B.
        do {
            let fieldA = NSTextField(frame: NSRect(x: 16, y: 10, width: 150, height: 22))
            let fieldB = NSTextField(frame: NSRect(x: 180, y: 10, width: 150, height: 22))
            window.contentView?.addSubview(fieldA)
            window.contentView?.addSubview(fieldB)

            check(window.makeFirstResponder(fieldA), "P1-4: failed to focus fieldA")
            guard let feA = window.firstResponder as? NSTextView else { fatalError("P1-4: missing fieldEditor A") }
            feA.setSelectedRange(NSRange(location: 0, length: 0))
            guard case let .ready(tokA) = injector.probeTarget() else { fatalError("P1-4: probe A failed") }

            check(window.makeFirstResponder(fieldB), "P1-4: failed to focus fieldB")
            guard let feB = window.firstResponder as? NSTextView else { fatalError("P1-4: missing fieldEditor B") }
            feB.setSelectedRange(NSRange(location: 0, length: 0))
            guard case let .ready(tokB) = injector.probeTarget() else { fatalError("P1-4: probe B failed") }

            check(feA === feB, "P1-4: expected AppKit to share window fieldEditor between fieldA and fieldB")
            check(!tokA.matches(tokB), "P1-4: shared fieldEditor tokens matched across fieldA and fieldB")

            let crossOutcome = runOffMain {
                injector.replaceSuffixChecked(removedSuffix: "", insertText: "WRONG", target: tokA) { true }
            }
            check(crossOutcome == .targetConflict(reason: "focus_changed"),
                  "P1-4: expected focus_changed across shared fieldEditor, got \(crossOutcome)")
            check(feB.string.isEmpty && fieldB.stringValue.isEmpty,
                  "P1-4: wrote fieldA dictation into fieldB: '\(feB.string)'")
        }

        // 17. IME marked text protection: probe reports supportsVerifiedAX == false and replace refuses
        //     without touching marked text or selection.
        do {
            check(window.makeFirstResponder(editor), "IME: failed to focus editor")
            editor.string = ""
            editor.setMarkedText(
                "pin",
                selectedRange: NSRange(location: 3, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
            guard case let .ready(imeTok) = injector.probeTarget() else { fatalError("IME: probe failed") }
            check(!imeTok.supportsVerifiedAX, "IME: marked text must not advertise supportsVerifiedAX")
            let imeOutcome = runOffMain {
                injector.replaceSuffixChecked(removedSuffix: "pin", insertText: "X", target: imeTok) { true }
            }
            check(imeOutcome == .targetConflict(reason: "ime_marked_text"),
                  "IME: expected ime_marked_text conflict, got \(imeOutcome)")
            check(editor.hasMarkedText() && editor.string == "pin",
                  "IME: marked text was corrupted: '\(editor.string)' hasMarked=\(editor.hasMarkedText())")
            editor.unmarkText()
        }

        // 18. Menu tracking pauses in-process probe and writes cleanly, then resumes after menu closes.
        do {
            check(window.makeFirstResponder(editor), "Menu: failed to focus editor")
            editor.string = "menu"
            editor.setSelectedRange(NSRange(location: 4, length: 0))
            guard case let .ready(preMenuTok) = injector.probeTarget() else { fatalError("Menu: pre-probe failed") }
            let dummyMenu = NSMenu(title: "Test")
            NotificationCenter.default.post(name: NSMenu.didBeginTrackingNotification, object: dummyMenu)
            if case .unavailable = injector.probeTarget() {
                // Expected while menu is open.
            } else {
                fatalError("FAIL: Menu: probeTarget must return .unavailable during NSMenu tracking")
            }
            let menuWriteOutcome = runOffMain {
                injector.replaceSuffixChecked(removedSuffix: "", insertText: "BAD", target: preMenuTok) { true }
            }
            check(menuWriteOutcome == .targetConflict(reason: "no_focused_target")
                  || menuWriteOutcome == .targetConflict(reason: "menu_tracking_active"),
                  "Menu: expected menu conflict, got \(menuWriteOutcome)")
            check(editor.string == "menu", "Menu: wrote into editor while menu was tracking")
            NotificationCenter.default.post(name: NSMenu.didEndTrackingNotification, object: dummyMenu)
            let resumedOutcome = runOffMain {
                injector.replaceSuffixChecked(removedSuffix: "", insertText: "-ok", target: preMenuTok) { true }
            }
            check(resumedOutcome == .succeeded && editor.string == "menu-ok",
                  "Menu: failed to resume after menu closed: \(resumedOutcome) '\(editor.string)'")
        }

        // 19. Dropping InjectionTargetToken on a background thread never triggers NSTextView deinit off-main.
        do {
            MainThreadDeinitTextView.deinitCount = 0
            MainThreadDeinitTextView.allDeinitsOnMain = true
            var bgToken: InjectionTargetToken?
            weak var weakView: MainThreadDeinitTextView?
            autoreleasepool {
                let transient = MainThreadDeinitTextView(frame: NSRect(x: 0, y: 0, width: 200, height: 40))
                weakView = transient
                bgToken = InjectionTargetToken(
                    appPID: ownPID,
                    bundleIdentifier: "com.macosasr.app",
                    element: .inProcessTextView(WeakTextViewRef(transient)),
                    windowTitle: nil,
                    supportsVerifiedAX: true
                )
            }
            _ = pumpMainRunLoop(until: { weakView == nil }, timeout: 0.5)
            check(weakView == nil, "Lifetime: WeakTextViewRef retained NSTextView strongly")
            let droppedOffMain: Bool = runOffMain {
                let hadToken = (bgToken != nil)
                bgToken = nil
                return hadToken && !Thread.isMainThread
            }
            check(droppedOffMain, "Lifetime: expected background drop")
            check(MainThreadDeinitTextView.deinitCount == 1 && MainThreadDeinitTextView.allDeinitsOnMain,
                  "Lifetime: NSTextView deinit did not happen cleanly on main thread")
        }

        print("PASS: In-process Settings dictation, atomic transaction, deadlock & Codex guardrail regression (19 cases)")
    }
}
