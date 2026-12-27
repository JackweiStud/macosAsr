import ApplicationServices
import Foundation

private final class LockedValue<T> {
    private let lock = NSLock()
    private var value: T
    init(_ value: T) { self.value = value }
    func set(_ newValue: T) {
        lock.lock()
        defer { lock.unlock() }
        value = newValue
    }
    func get() -> T {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

/// Deterministic fake AX + HID backend driving real `TextInjector` + `InjectionStateMachine`.
private final class FakeTextInjectionBackend: TextInjectionBackend {
    private let lock = NSLock()

    var isAccessibilityTrusted: Bool = true
    var secureEventInput: Bool = false
    var focusedPID: pid_t = 100
    var focusedBundleID: String? = "com.apple.Notes"
    var focusedElementID: String? = "notes-editor-1"
    var focusedWindowTitle: String? = "Untitled Note"
    var focusedIsSecure: Bool = false
    var focusedSupportsAtomicAX: Bool = true
    var focusedAvailable: Bool = true
    var focusedRole: String?
    var postedPID: pid_t?

    // Simulated editor buffer (UTF-16 offsets matching macOS AX semantics).
    var buffer: String = ""
    var selectedRange: CFRange = CFRange(location: 0, length: 0)

    // Fault injection switches.
    var nextSetSelectedTextResult: AXTextWriteResult = .succeeded
    var failSetSelectedRange: Bool = false
    var failCaretRestore: Bool = false
    var failReadSelectedRangeAfterWrite: Bool = false
    var staleSelectedRangeAfterWrite: Bool = false
    var transientStaleReads = 0
    var transientMissingReads = 0
    var afterFirstReadback: (() -> Void)?
    var betweenChunks: (() -> Void)?
    var mismatchSuffixAfterWrite: Bool = false
    var failReadSuffixBeforeCaret: Bool = false

    // Observed operation counters.
    var axWriteCount: Int = 0
    var axRangeSetCount: Int = 0
    var cgEventTypeCount: Int = 0
    var cgEventBackspaceCount: Int = 0
    var cgTypedStrings: [String] = []

    private var didWriteAtLeastOnceInCurrentCall = false

    func resetBuffer(_ text: String, caretAtEnd: Bool = true) {
        lock.lock()
        defer { lock.unlock() }
        buffer = text
        selectedRange = CFRange(location: caretAtEnd ? text.utf16.count : 0, length: 0)
    }

    func setSelection(location: Int, length: Int) {
        lock.lock()
        defer { lock.unlock() }
        selectedRange = CFRange(location: location, length: length)
    }

    func registerForAccessibilityPrompt() {}

    func isSecureEventInputEnabled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return secureEventInput
    }

    func captureFocusedTarget() -> FocusedTargetSnapshot? {
        lock.lock()
        defer { lock.unlock() }
        guard focusedAvailable else { return nil }
        let elem = focusedElementID.map { InjectionElementIdentity.synthetic($0) }
        let token = InjectionTargetToken(
            appPID: focusedPID,
            bundleIdentifier: focusedBundleID,
            element: elem,
            windowTitle: focusedWindowTitle,
            supportsVerifiedAX: focusedSupportsAtomicAX && !focusedIsSecure,
            role: focusedRole
        )
        return FocusedTargetSnapshot(
            token: token,
            isSecure: focusedIsSecure,
            supportsAtomicAX: focusedSupportsAtomicAX && !focusedIsSecure
        )
    }

    func readSelectedRange(for token: InjectionTargetToken) -> CFRange? {
        lock.lock()
        defer { lock.unlock() }
        if didWriteAtLeastOnceInCurrentCall {
            let callback = afterFirstReadback
            afterFirstReadback = nil
            callback?()
            if failReadSelectedRangeAfterWrite { return nil }
            if transientMissingReads > 0 {
                transientMissingReads -= 1
                return nil
            }
            if staleSelectedRangeAfterWrite || transientStaleReads > 0 {
                if transientStaleReads > 0 { transientStaleReads -= 1 }
                return CFRange(location: max(0, selectedRange.location - 1), length: 0)
            }
            didWriteAtLeastOnceInCurrentCall = false
        }
        return selectedRange
    }

    func readSuffixBeforeCaret(for token: InjectionTargetToken, caretLocation: Int, utf16Length: Int) -> String? {
        lock.lock()
        defer { lock.unlock() }
        if failReadSuffixBeforeCaret { return nil }
        if mismatchSuffixAfterWrite && axWriteCount > 0 && utf16Length > 0 {
            return String(repeating: "?", count: max(1, utf16Length))
        }
        let ns = buffer as NSString
        guard caretLocation >= utf16Length, caretLocation <= ns.length, utf16Length >= 0 else { return nil }
        if utf16Length == 0 { return "" }
        return ns.substring(with: NSRange(location: caretLocation - utf16Length, length: utf16Length))
    }

    func setSelectedRange(_ range: CFRange, for token: InjectionTargetToken) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        axRangeSetCount += 1
        if failSetSelectedRange { return false }
        if failCaretRestore && range.length == 0 { return false }
        selectedRange = range
        return true
    }

    func setSelectedText(_ text: String, for token: InjectionTargetToken) -> AXTextWriteResult {
        lock.lock()
        defer { lock.unlock() }
        let result = nextSetSelectedTextResult
        if result != .succeeded {
            return result
        }
        axWriteCount += 1
        let ns = buffer as NSString
        let loc = max(0, min(selectedRange.location, ns.length))
        let len = max(0, min(selectedRange.length, ns.length - loc))
        buffer = ns.replacingCharacters(in: NSRange(location: loc, length: len), with: text)
        selectedRange = CFRange(location: loc + text.utf16.count, length: 0)
        didWriteAtLeastOnceInCurrentCall = true
        return .succeeded
    }

    func postBackspace(count: Int, shouldContinue: () -> Bool) -> Bool {
        guard count > 0 else { return shouldContinue() }
        lock.lock()
        defer { lock.unlock() }
        cgEventBackspaceCount += count
        for _ in 0 ..< count {
            guard shouldContinue() else { return false }
            if !buffer.isEmpty { buffer.removeLast() }
            selectedRange = CFRange(location: buffer.utf16.count, length: 0)
        }
        return shouldContinue()
    }

    func postUnicodeText(_ text: String, targetPID: pid_t?, shouldContinue: () -> Bool, beforeNextChunk: () -> Bool) -> Bool {
        guard !text.isEmpty else { return shouldContinue() }
        guard shouldContinue() else { return false }
        if let betweenChunks {
            let first = String(decoding: TextInjector.chunkUTF16(text)[0], as: UTF16.self)
            buffer.append(first)
            selectedRange = CFRange(location: buffer.utf16.count, length: 0)
            betweenChunks()
            guard beforeNextChunk() else { return false }
            fatalError("unsafe continuation after focus or security change")
        }
        lock.lock()
        defer { lock.unlock() }
        postedPID = targetPID
        cgEventTypeCount += 1
        cgTypedStrings.append(text)
        let ns = buffer as NSString
        let loc = max(0, min(selectedRange.location, ns.length))
        let len = max(0, min(selectedRange.length, ns.length - loc))
        buffer = ns.replacingCharacters(in: NSRange(location: loc, length: len), with: text)
        selectedRange = CFRange(location: loc + text.utf16.count, length: 0)
        return shouldContinue()
    }
}

@main
struct InjectionQueueSelfTest {
    static func main() {
        let log = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".log")
        AppLogger.configureForTesting(logFile: log)
        defer {
            AppLogger.configureForTesting(logFile: nil)
            try? FileManager.default.removeItem(at: log)
        }
        testBackgroundInjectionOrdering()
        testSendRejectsLateResultsAndKeepsNextUtterance()
        testTimestampRejectsFinalBeforeAnyPartial()
        testRepeatedClicksOnlyDiscardUtterancesBeforeLatestClick()
        testNormalStopPreservesAlreadyQueuedFinal()
        testClickAfterStopCancelsUnfinishedFinal()
        testPreviousSessionCannotChangeCurrentSession()
        testClickCancelsInFlightCharactersAndQueuedWork()
        testMismatchedStopAlwaysCompletesBarrier()
        testTextInjectorUTF16Chunking()
        testConsecutiveEnglishAndFrenchSentencesAddInterSentenceSpace()
        testChinesePartialToEnglishFinalSwapsWithLeadingSpace()
        testNativeEnglishStreamingAndFilteredUtterancePreserveSpacing()
        testChineseSentencesDoNotAddInterSentenceSpace()
        testUserInterruptAndSessionRestartResetInterSentenceSpace()
        testHUDStagedCrossLanguageFinalsUseZeroBackspacesAndSurviveInterrupt()
        testProtectedSecureInputBlocksAllPathsAndNeverCaches()
        testProtectedAutocompleteAndSuffixMismatchZeroMisdeleteAndNextUtteranceWorks()
        testProtectedNonEmptySelectionZeroOverwrite()
        testProtectedMidUtteranceFocusSwitchZeroCrossAppWrite()
        testProtectedPostWriteReadbackFailureZeroDuplicateRetry()
        testProtectedAXWriteFailedWithCaretRestoreFailureIsUncertain()
        testProtectedUnverifiableNonAXTargetStagesPartialsInHUDAndCommitsFinalOnce()
        testProtectedAXUnsupportedDowngradesPartialToHUDAndCommitsFinalOnce()
        testMuseFinalOnlyForThirtyUtterances()
        testMuseGuardrailsAndLateEvents()
        testTranslatedFocusNavigation()
        testTranslatedWriteBoundaries()
        testDelayedAXReadbackDoesNotRepeatWrite()
        testPersistentReadbackFailureAdaptsAndPreservesCause()
        testReadbackStopsOnFocusSecurityOrCancellation()
        testLongForwardInsertStopsBetweenChunks()
        testPolicyScopeAndExpiry()
        testLateAXAvailabilityOnlyPromotesSameEditor()
        testUnverifiedSelectionCannotBeOverwritten()
        testMenuStopKeepsTailAndExternalClickCancels()
        testProtectedFilteredDeletesOnlyVerifiedOwnDraft()
        testProtectedEmojiAndUTF16OffsetsVerifiedAtomicAX()
        testUnconfirmedTextRecoveryStoreLifecycle()
        AppLogger.flush()
        let lines = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
        check(lines.contains("change=app from=com.apple.Notes to=test.Web") &&
              lines.contains("app=test.Web route=cg result=posted") &&
              lines.contains("route=ax result=verified") && lines.contains("result=post_write_caret_mismatch"),
              "missing injection diagnostics")
        check(!lines.contains("源文本") && !lines.contains("Untitled Note") && !lines.contains("abc💡"),
              "diagnostics leaked preview, window title or editor content")
        print("PASS: injection queue, adaptive delivery, Muse, delayed readback, focus/security, menu stop, UTF-16 and recovery self-test (39 cases)")
    }

    private static func utterance(_ id: Int, at startedAt: TimeInterval = 10,
                                  session: String = "session-a") -> DictationUtterance {
        DictationUtterance(sessionID: session, utteranceID: id, startedAt: startedAt)
    }

    private static func fixture(_ session: String = "session-a") -> (RecordingInjector, InjectionStateMachine) {
        let injector = RecordingInjector()
        let state = InjectionStateMachine(injector: injector)
        state.onSessionStarted(session)
        _ = state.pendingLen
        return (injector, state)
    }

    private static func check(_ condition: @autoclosure () -> Bool, _ message: String) {
        guard condition() else {
            fputs("FAIL: \(message)\n", stderr)
            exit(1)
        }
    }

    private static func testBackgroundInjectionOrdering() {
        let (injector, state) = fixture()
        let current = utterance(1)
        state.onPartial("hello", utterance: current)
        state.onPartial("hello world", utterance: current)
        state.onFinal("hello there", utterance: current)

        check(state.pendingLen == 0, "pending text was not cleared after final")
        check(injector.operations == ["type:hello", "type: world", "backspace:5", "type:there"],
              "unexpected ordered diff operations: \(injector.operations)")
        check(injector.text == "hello there", "ordered injection produced wrong text")
        check(!injector.sawMainThreadInjection, "injection ran on main thread")
    }

    private static func testSendRejectsLateResultsAndKeepsNextUtterance() {
        let (injector, state) = fixture()
        let old = utterance(1, at: 90)
        state.onPartial("already sent", utterance: old)
        check(state.pendingLen == 12, "old partial was not injected")
        injector.send()
        check(state.onUserInputInterrupted(at: 100) == "session-a", "interrupt did not identify session")
        check(state.pendingLen == 0, "interrupt did not clear pending state")
        let before = injector.operations
        state.onPartial("already sent again", utterance: old)
        state.onFinal("already sent final", utterance: old)
        state.onFiltered(utterance: old)
        check(state.pendingLen == 0, "late results restored pending state")
        check(injector.text.isEmpty, "sent utterance was reinserted")
        check(injector.operations == before, "late results typed or backspaced after send")

        // Speech starts only 100 ms after the click. It must not be swallowed by pre-roll.
        let next = utterance(2, at: 100.1)
        state.onPartial("next sentence", utterance: next)
        check(state.pendingLen == 13, "next utterance was suppressed after send")
        let nextOperations = injector.operations
        state.onFiltered(utterance: old)
        state.onPartial("stale partial", utterance: old)
        state.onFinal("stale final", utterance: old)
        check(state.pendingLen == 13, "old results changed next utterance state")
        check(injector.operations == nextOperations, "old results modified next utterance text")
        state.onFinal("next sentence", utterance: next)
        check(state.pendingLen == 0 && injector.text == "next sentence", "next sentence did not finish normally")
    }

    private static func testTimestampRejectsFinalBeforeAnyPartial() {
        let (injector, state) = fixture()
        state.onUserInputInterrupted(at: 100)
        state.onFinal("late final without partial", utterance: utterance(1, at: 99))
        state.onFiltered(utterance: utterance(1, at: 99))
        check(state.pendingLen == 0 && injector.text.isEmpty, "timestamp did not reject unseen old final")
        check(injector.operations.isEmpty, "unseen old final caused keyboard operations")
        state.onFinal("new speech", utterance: utterance(2, at: 100.1))
        check(state.pendingLen == 0 && injector.text == "new speech", "new final without partial was suppressed")
    }

    private static func testRepeatedClicksOnlyDiscardUtterancesBeforeLatestClick() {
        let (injector, state) = fixture()
        state.onPartial("first", utterance: utterance(1, at: 90))
        _ = state.pendingLen
        injector.send()
        state.onUserInputInterrupted(at: 100)
        state.onUserInputInterrupted(at: 101)
        state.onFinal("between clicks", utterance: utterance(2, at: 100.1))
        check(state.pendingLen == 0 && injector.text.isEmpty, "second click did not invalidate intervening speech")
        state.onPartial("after clicks", utterance: utterance(3, at: 101.1))
        state.onFinal("after clicks", utterance: utterance(3, at: 101.1))
        check(state.pendingLen == 0 && injector.text == "after clicks", "repeated clicks stopped whole dictation session")
    }

    private static func testNormalStopPreservesAlreadyQueuedFinal() {
        let (injector, state) = fixture()
        let gate = injector.pauseNextWrite()
        let current = utterance(1)
        state.onPartial("hello", utterance: current)
        check(gate.waitUntilPaused(), "normal-stop test did not reach paused injection")
        state.onFinal("hello world", utterance: current)
        state.onSessionStopped("session-a")
        gate.release()
        check(state.pendingLen == 0 && injector.text == "hello world", "normal stop cancelled an already queued final")
    }

    private static func testClickAfterStopCancelsUnfinishedFinal() {
        let (injector, state) = fixture()
        let gate = injector.pauseNextWrite()
        let current = utterance(1)
        state.onFinal("unfinished final", utterance: current)
        check(gate.waitUntilPaused(), "stop-click test did not reach paused final")
        state.onSessionStopped("session-a")
        injector.send()
        interruptWithoutWaitingForInjection(state, gate: gate, at: 100)
        check(state.pendingLen == 0 && injector.text.isEmpty, "click after stop restored unfinished final")
    }

    private static func testPreviousSessionCannotChangeCurrentSession() {
        let (injector, state) = fixture()
        let old = utterance(1)
        state.onPartial("previous session", utterance: old)
        _ = state.pendingLen
        injector.send()
        state.onSessionStopped("session-a")
        state.onSessionStarted("session-b")
        let next = utterance(1, at: 200, session: "session-b")
        state.onPartial("current session", utterance: next)
        check(state.pendingLen == 15, "new session partial was not injected")
        let before = injector.operations
        state.onPartial("stale previous partial", utterance: old)
        state.onFinal("stale previous final", utterance: old)
        state.onFiltered(utterance: old)
        state.onSessionStopped("session-a")
        check(state.pendingLen == 15, "previous session changed current pending state")
        check(injector.operations == before, "previous session wrote to current field")
        state.onFinal("current session", utterance: next)
        check(state.pendingLen == 0 && injector.text == "current session", "new session could not finish")
    }

    private static func testClickCancelsInFlightCharactersAndQueuedWork() {
        let (injector, state) = fixture()
        let gate = injector.pauseNextWrite()
        let old = utterance(1, at: 90)
        state.onPartial("abcdefghijk", utterance: old)
        check(gate.waitUntilPaused(), "in-flight test did not reach paused partial")
        state.onPartial("queued old partial", utterance: old)
        state.onFinal("queued old final", utterance: old)
        state.onFiltered(utterance: old)
        injector.send()
        interruptWithoutWaitingForInjection(state, gate: gate, at: 100)
        check(state.pendingLen == 0 && injector.text.isEmpty, "in-flight or queued text survived send cancellation")
        check(injector.operations == ["type:abcdefghijk"], "queued stale work reached injector")
        let next = utterance(2, at: 100.1)
        state.onPartial("fresh text", utterance: next)
        state.onFinal("fresh text", utterance: next)
        check(state.pendingLen == 0 && injector.text == "fresh text", "cancellation prevented subsequent dictation")
    }

    private static func testMismatchedStopAlwaysCompletesBarrier() {
        let (injector, state) = fixture()
        state.onPartial("current", utterance: utterance(1))
        let completed = DispatchSemaphore(value: 0)
        state.onSessionStopped("old-session") { completed.signal() }
        check(completed.wait(timeout: .now() + 3) == .success, "mismatched stop never released barrier")
        check(state.pendingLen == 7 && injector.text == "current", "mismatched stop cleared current session")
    }

    private static func interruptWithoutWaitingForInjection(_ state: InjectionStateMachine,
                                                            gate: InjectionGate, at: TimeInterval) {
        let interrupted = DispatchSemaphore(value: 0)
        let session = LockedValue<String?>(nil)
        DispatchQueue.global().async {
            session.set(state.onUserInputInterrupted(at: at))
            interrupted.signal()
        }
        let completedWhilePaused = interrupted.wait(timeout: .now() + 3) == .success
        gate.release()
        check(completedWhilePaused, "user interruption waited for blocked keyboard injection")
        check(session.get() == "session-a", "interruption did not return the affected session")
    }

    private static func testTextInjectorUTF16Chunking() {
        let sample = "我们今天把 Git Commit 和 PostgreSQL 配置核对清楚🚀！\n第二行测试"
        let chunks = TextInjector.chunkUTF16(sample, maxCodeUnits: 16)
        check(chunks.count < sample.count / 3, "expected chunked batching to collapse HID events, got \(chunks.count)")
        for chunk in chunks {
            check(chunk.count <= 16, "chunk exceeded 16 UTF-16 code units: \(chunk.count)")
        }
        let reconstructed = chunks.map { String(utf16CodeUnits: $0, count: $0.count) }.joined()
        check(reconstructed == sample, "chunked UTF-16 roundtrip mismatch: \(reconstructed)")
        // Newline must remain isolated in its own chunk so editors handle line breaks reliably.
        let newlineChunks = chunks.filter { $0 == Array("\n".utf16) }
        check(newlineChunks.count == 1, "expected isolated newline chunk, got \(newlineChunks.count)")
    }

    private static func testConsecutiveEnglishAndFrenchSentencesAddInterSentenceSpace() {
        let (injector, state) = fixture()
        state.onFinal("Which bugs are still pending?", utterance: utterance(1, at: 10))
        state.onFinal("List out the remaining ones.", utterance: utterance(2, at: 15))
        state.onFinal("Then provide a plan.", utterance: utterance(3, at: 20))
        _ = state.pendingLen
        check(
            injector.text == "Which bugs are still pending? List out the remaining ones. Then provide a plan.",
            "consecutive English finals missing inter-sentence spaces: \(injector.text)"
        )

        let (frInjector, frState) = fixture("session-fr")
        frState.onFinal("Est-ce que ça marche ?", utterance: utterance(1, at: 10, session: "session-fr"))
        frState.onFinal("Oui, très bien !", utterance: utterance(2, at: 15, session: "session-fr"))
        frState.onFinal("Également avec des accents.", utterance: utterance(3, at: 20, session: "session-fr"))
        _ = frState.pendingLen
        check(
            frInjector.text == "Est-ce que ça marche ? Oui, très bien ! Également avec des accents.",
            "consecutive French finals missing inter-sentence spaces: \(frInjector.text)"
        )
    }

    private static func testChinesePartialToEnglishFinalSwapsWithLeadingSpace() {
        let (injector, state) = fixture()
        let u1 = utterance(1, at: 10)
        state.onPartial("还有哪些未修", utterance: u1)
        state.onFinal("Which bugs are pending?", utterance: u1)

        let u2 = utterance(2, at: 15)
        state.onPartial("列出未修项", utterance: u2)
        // Chinese partial right after English final must not add a stray space before CJK characters.
        check(state.pendingLen == 5, "unexpected pendingLen for CJK partial: \(state.pendingLen)")
        check(injector.text == "Which bugs are pending?列出未修项", "unexpected partial text: \(injector.text)")

        // Final English swap replaces the Chinese partial cleanly with a single leading space.
        state.onFinal("List the remaining items.", utterance: u2)
        check(state.pendingLen == 0, "pending text not cleared after cross-language final")
        check(
            injector.text == "Which bugs are pending? List the remaining items.",
            "cross-language swap failed to insert inter-sentence space: \(injector.text)"
        )
    }

    private static func testNativeEnglishStreamingAndFilteredUtterancePreserveSpacing() {
        let (injector, state) = fixture()
        state.onFinal("First sentence.", utterance: utterance(1, at: 10))

        // Filtered utterance whose partial included the leading space must clean up completely
        // while keeping the previous committed boundary intact for the next real utterance.
        let u2 = utterance(2, at: 15)
        state.onPartial("Noise", utterance: u2)
        check(state.pendingLen == 6, "expected leading space in English partial pendingLen")
        check(injector.text == "First sentence. Noise", "missing leading space on English partial: \(injector.text)")
        state.onFiltered(utterance: u2)
        check(state.pendingLen == 0 && injector.text == "First sentence.",
              "filtered English partial left residual space: \(injector.text)")

        let u3 = utterance(3, at: 20)
        state.onPartial("Second", utterance: u3)
        check(state.pendingLen == 7, "expected leading space in u3 partial pendingLen")
        let opsBeforeFinal = injector.operations.count
        state.onFinal("Second sentence.", utterance: u3)
        check(state.pendingLen == 0, "pending not cleared after u3 final")
        check(injector.text == "First sentence. Second sentence.",
              "subsequent utterance after filtered lost spacing: \(injector.text)")
        // Prefix-diff should only type the delta " sentence." with zero backspaces.
        let tailOps = Array(injector.operations.dropFirst(opsBeforeFinal))
        check(tailOps == ["type: sentence."], "expected zero-backspace delta append, got \(tailOps)")
    }

    private static func testChineseSentencesDoNotAddInterSentenceSpace() {
        let (injector, state) = fixture()
        state.onFinal("第一句测试完成。", utterance: utterance(1, at: 10))
        state.onFinal("第二句紧接着输出。", utterance: utterance(2, at: 15))
        state.onFinal("第三句带 FastAPI 测试。", utterance: utterance(3, at: 20))
        _ = state.pendingLen
        check(
            injector.text == "第一句测试完成。第二句紧接着输出。第三句带 FastAPI 测试。",
            "Chinese sentences must not insert extra spaces: \(injector.text)"
        )
    }

    private static func testUserInterruptAndSessionRestartResetInterSentenceSpace() {
        let (injector, state) = fixture()
        state.onFinal("First line.", utterance: utterance(1, at: 10))
        _ = state.pendingLen
        // Simulate user pressing Enter / clicking elsewhere between sentences.
        _ = state.onUserInputInterrupted(at: 20)
        state.onFinal("Second line.", utterance: utterance(2, at: 21))
        _ = state.pendingLen
        check(
            injector.text == "First line.Second line.",
            "user interrupt should suppress leading space on next utterance: \(injector.text)"
        )

        // New session also resets committed boundary.
        state.onSessionStopped("session-a")
        state.onSessionStarted("session-b")
        state.onFinal("Fresh session.", utterance: utterance(1, at: 30, session: "session-b"))
        _ = state.pendingLen
        check(
            injector.text == "First line.Second line.Fresh session.",
            "new session should suppress leading space: \(injector.text)"
        )
    }

    private static func testHUDStagedCrossLanguageFinalsUseZeroBackspacesAndSurviveInterrupt() {
        let (injector, state) = fixture()
        // u=1: cross-language partial is staged in HUD (only observed by state machine, never typed to box).
        let u1 = utterance(1, at: 10)
        state.noteObservedUtterance(u1)
        state.onFinal("First translated sentence.", utterance: u1)
        _ = state.pendingLen
        check(injector.text == "First translated sentence.", "u1 final mismatch: \(injector.text)")
        check(injector.operations == ["type:First translated sentence."], "u1 must not backspace: \(injector.operations)")

        // u=2: user speaks, HUD shows Chinese draft, then user clicks before final -> zero Chinese left in box!
        let u2 = utterance(2, at: 15)
        state.noteObservedUtterance(u2)
        _ = state.onUserInputInterrupted(at: 20)
        // Even if a late final arrives with a jittered timestamp, observed utteranceID guard still drops it.
        state.onFinal("Late interrupted sentence.", utterance: utterance(2, at: 21))
        _ = state.pendingLen
        check(injector.text == "First translated sentence.", "interrupted HUD-staged utterance leaked into box: \(injector.text)")

        // u=3: new utterance after click injects cleanly with zero backspaces and no stray leading space.
        let u3 = utterance(3, at: 25)
        state.noteObservedUtterance(u3)
        state.onFinal("After click.", utterance: u3)
        // u=4: uninterrupted follow-up sentence gets automatic inter-sentence space with zero backspaces.
        let u4 = utterance(4, at: 30)
        state.noteObservedUtterance(u4)
        state.onFinal("Second cleanly spaced.", utterance: u4)
        _ = state.pendingLen
        check(
            injector.text == "First translated sentence.After click. Second cleanly spaced.",
            "unexpected post-interrupt HUD-staged text: \(injector.text)"
        )
        check(
            !injector.operations.contains(where: { $0.hasPrefix("backspace:") }),
            "HUD-staged cross-language mode must perform zero backspaces: \(injector.operations)"
        )
    }

    // MARK: - Task 2: Protected Injection & Manual Recovery Tests (Real TextInjector + Fake Backend)

    private static func protectedFixture(_ session: String = "session-p")
        -> (FakeTextInjectionBackend, TextInjector, InjectionStateMachine, UnconfirmedTextRecoveryStore)
    {
        let backend = FakeTextInjectionBackend()
        let injector = TextInjector(backend: backend)
        let state = InjectionStateMachine(injector: injector)
        let store = UnconfirmedTextRecoveryStore(ttlSeconds: 60)
        state.onProtectedOutcome = { _, utterance, outcome, _, text in
            switch outcome {
            case .blockedSecureInput, .succeeded, .cancelled:
                break
            case let .axUnsupported(reason), let .targetConflict(reason), let .writeUncertain(reason):
                if !text.isEmpty {
                    store.store(text: text, utterance: utterance, reason: reason)
                }
            }
        }
        state.onSessionStarted(session)
        _ = state.pendingLen
        return (backend, injector, state, store)
    }

    private static func testProtectedSecureInputBlocksAllPathsAndNeverCaches() {
        let (backend, injector, state, store) = protectedFixture()
        backend.resetBuffer("top-secret-prefix")
        var outcomes: [(TextInjectionOutcome, String)] = []
        let prevHandler = state.onProtectedOutcome
        state.onProtectedOutcome = { gen, u, outcome, isFinal, text in
            outcomes.append((outcome, text))
            prevHandler?(gen, u, outcome, isFinal, text)
        }

        // Subcase A: OS Secure Event Input enabled (e.g., sudo / password prompt).
        backend.secureEventInput = true
        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("my-password-123", utterance: u1)
        state.onFinal("my-password-123", utterance: u1)
        state.onFiltered(utterance: u1)
        _ = state.pendingLen
        check(backend.axWriteCount == 0 && backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
              "secure event input must produce zero writes/backspaces")
        check(backend.buffer == "top-secret-prefix", "secure event input mutated buffer: \(backend.buffer)")
        check(!store.hasRecoverableText, "secure input text was cached for recovery")
        check(!injector.typeText("direct", shouldContinue: { true }), "direct typeText bypassed secure guard")
        check(!injector.backspace(count: 2, shouldContinue: { true }), "direct backspace bypassed secure guard")
        check(injector.replaceSuffixChecked(removedSuffix: "", insertText: "pure", target: nil, shouldContinue: { true }) == .blockedSecureInput,
              "pure insert bypassed secure event input guard")
        check(outcomes.allSatisfy { $0.0 == .blockedSecureInput && $0.1.isEmpty },
              "secure outcome leaked non-empty recovery text")

        // Subcase B: AX secure password field (even when IsSecureEventInputEnabled is false).
        backend.secureEventInput = false
        backend.focusedIsSecure = true
        let u2 = utterance(2, at: 20, session: "session-p")
        state.onPartial("bank-pin-9999", utterance: u2)
        state.onFinal("bank-pin-9999", utterance: u2)
        _ = state.pendingLen
        check(backend.axWriteCount == 0 && backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
              "AX secure field must produce zero writes/backspaces")
        check(backend.buffer == "top-secret-prefix", "AX secure field mutated buffer")
        check(!store.hasRecoverableText, "AX secure field text was cached for recovery")
    }

    private static func testProtectedAutocompleteAndSuffixMismatchZeroMisdeleteAndNextUtteranceWorks() {
        let (backend, _, state, store) = protectedFixture()
        backend.resetBuffer("Prefix: ")

        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("hello", utterance: u1)
        _ = state.pendingLen
        check(backend.buffer == "Prefix: hello" && backend.axWriteCount == 1,
              "initial verified AX partial failed: \(backend.buffer)")

        // Editor autocompletes or user edits suffix before caret so `"hello"` is no longer there.
        backend.resetBuffer("Prefix: helloWorld()")

        state.onPartial("help me", utterance: u1)
        state.onFinal("help me please", utterance: u1)
        _ = state.pendingLen

        check(backend.axWriteCount == 1, "conflict triggered extra AX write: \(backend.axWriteCount)")
        check(backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
              "conflict fell back to blind CGEvent operations")
        check(backend.buffer == "Prefix: helloWorld()",
              "conflict corrupted user/autocomplete text: \(backend.buffer)")
        check(store.currentEntry()?.text == "help me please",
              "complete final text was not stored for manual recovery")

        // Next utterance u2 MUST still work normally!
        let u2 = utterance(2, at: 20, session: "session-p")
        state.onPartial(" next", utterance: u2)
        state.onFinal(" next ok.", utterance: u2)
        _ = state.pendingLen
        check(backend.buffer == "Prefix: helloWorld() next ok.",
              "next utterance failed after previous conflict: \(backend.buffer)")
    }

    private static func testProtectedNonEmptySelectionZeroOverwrite() {
        let (backend, _, state, store) = protectedFixture()
        backend.resetBuffer("important paragraph")
        backend.setSelection(location: 0, length: 9) // "important" selected

        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("replace", utterance: u1)
        state.onFinal("replace all", utterance: u1)
        _ = state.pendingLen

        check(backend.axWriteCount == 0 && backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
              "non-empty selection caused write/backspace")
        check(backend.buffer == "important paragraph",
              "non-empty selection was overwritten: \(backend.buffer)")
        check(store.currentEntry()?.text == "replace all", "recovery did not save blocked final")
    }

    private static func testProtectedMidUtteranceFocusSwitchZeroCrossAppWrite() {
        let (backend, _, state, store) = protectedFixture()
        backend.focusedPID = 100
        backend.focusedBundleID = "com.apple.Notes"
        backend.focusedElementID = "notes-field"
        backend.resetBuffer("笔记：")

        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("你好", utterance: u1)
        _ = state.pendingLen
        check(backend.buffer == "笔记：你好" && backend.axWriteCount == 1, "initial partial in App A failed")

        // User switches focus to App B mid-sentence.
        backend.focusedPID = 200
        backend.focusedBundleID = "com.tinyspeck.slackmacgap"
        backend.focusedElementID = "slack-composer"
        backend.resetBuffer("Slack draft")

        state.onPartial("你好世界", utterance: u1)
        state.onFinal("你好世界。", utterance: u1)
        _ = state.pendingLen

        check(backend.axWriteCount == 1 && backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
              "focus switch wrote into newly focused app")
        check(backend.buffer == "Slack draft", "focus switch corrupted App B text: \(backend.buffer)")
        check(store.currentEntry()?.text == "你好世界。", "focus switch did not cache final for recovery")

        // Next utterance binds App B and injects normally.
        let u2 = utterance(2, at: 20, session: "session-p")
        state.onFinal("新消息", utterance: u2)
        _ = state.pendingLen
        check(backend.buffer == "Slack draft新消息", "new utterance in App B failed: \(backend.buffer)")
    }

    private static func testProtectedPostWriteReadbackFailureZeroDuplicateRetry() {
        // Subcase 1: readSelectedRange returns nil after setSelectedText succeeded.
        do {
            let (backend, _, state, store) = protectedFixture("session-u1")
            backend.resetBuffer("")
            backend.failReadSelectedRangeAfterWrite = true

            let u1 = utterance(1, at: 10, session: "session-u1")
            state.onPartial("第一句", utterance: u1)
            state.onPartial("第一句话", utterance: u1)
            state.onFinal("第一句话。", utterance: u1)
            _ = state.pendingLen

            check(backend.axWriteCount == 1, "uncertain readback retried AX write: \(backend.axWriteCount)")
            check(backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
                  "uncertain readback fell back to CGEvent causing duplicates")
            check(backend.buffer == "第一句", "uncertain readback duplicated or altered buffer: \(backend.buffer)")
            check(store.currentEntry()?.text == "第一句话。", "uncertain write did not cache final for recovery")
        }

        // Subcase 2: post-write caret offset lags behind expected offset.
        do {
            let (backend, _, state, _) = protectedFixture("session-u2")
            backend.resetBuffer("")
            backend.staleSelectedRangeAfterWrite = true

            let u1 = utterance(1, at: 10, session: "session-u2")
            state.onFinal("Hello", utterance: u1)
            _ = state.pendingLen

            check(backend.axWriteCount == 1 && backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
                  "lagged readback triggered duplicate write")
            check(backend.buffer == "Hello", "lagged readback duplicated text: \(backend.buffer)")
        }

        // Subcase 3: post-write text readback mismatches written text.
        do {
            let (backend, _, state, _) = protectedFixture("session-u3")
            backend.resetBuffer("")
            backend.mismatchSuffixAfterWrite = true

            let u1 = utterance(1, at: 10, session: "session-u3")
            state.onFinal("Verify", utterance: u1)
            _ = state.pendingLen

            check(backend.axWriteCount == 1 && backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
                  "post-write text mismatch triggered duplicate write")
            check(backend.buffer == "Verify", "post-write text mismatch duplicated text: \(backend.buffer)")
        }
    }

    private static func testProtectedAXWriteFailedWithCaretRestoreFailureIsUncertain() {
        let (backend, _, state, store) = protectedFixture()
        backend.resetBuffer("")

        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("abc", utterance: u1)
        _ = state.pendingLen
        check(backend.buffer == "abc" && backend.axWriteCount == 1, "setup partial failed")

        backend.nextSetSelectedTextResult = .failed
        backend.failCaretRestore = true
        var sawUncertain = false
        let prev = state.onProtectedOutcome
        state.onProtectedOutcome = { gen, u, outcome, isFinal, text in
            if case .writeUncertain = outcome { sawUncertain = true }
            prev?(gen, u, outcome, isFinal, text)
        }

        state.onFinal("abd", utterance: u1)
        _ = state.pendingLen

        check(sawUncertain, "failed write with unrestored caret must report .writeUncertain")
        check(backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
              "unrestored caret fell back to CGEvent")
        check(store.currentEntry()?.text == "abd", "failed write did not cache final for recovery")
    }

    private static func testProtectedUnverifiableNonAXTargetStagesPartialsInHUDAndCommitsFinalOnce() {
        let (backend, injector, state, _) = protectedFixture()
        backend.focusedBundleID = "com.microsoft.VSCode"
        backend.focusedElementID = "webview-editor"
        backend.focusedSupportsAtomicAX = false
        backend.resetBuffer("Start: ")

        var hudDrafts: [String?] = []
        state.onUnverifiableDraftPreview = { hudDrafts.append($0) }

        // u1: live partials staged in HUD, then filtered -> ZERO writes and ZERO backspaces!
        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("你好", utterance: u1)
        state.onPartial("你好世界", utterance: u1)
        state.onFiltered(utterance: u1)
        _ = state.pendingLen

        check(backend.axWriteCount == 0 && backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0,
              "non-AX filtered utterance must send zero writes/backspaces")
        check(backend.buffer == "Start: ", "non-AX filtered utterance modified buffer: \(backend.buffer)")
        check(hudDrafts == ["你好", "你好世界", nil], "unexpected HUD draft sequence for filtered u1: \(hudDrafts)")

        // u2: partials staged in HUD, final committed ONCE forward via CGEvent!
        hudDrafts.removeAll()
        let u2 = utterance(2, at: 20, session: "session-p")
        state.onPartial("Hello", utterance: u2)
        state.onPartial("Hello world", utterance: u2)
        state.onFinal("Hello world.", utterance: u2)
        _ = state.pendingLen

        check(hudDrafts == ["Hello", "Hello world", nil], "unexpected HUD draft sequence for u2: \(hudDrafts)")
        check(backend.axWriteCount == 0 && backend.cgEventTypeCount == 1 && backend.cgEventBackspaceCount == 0,
              "non-AX final must commit once forward with zero backspaces")
        check(backend.buffer == "Start: Hello world.", "unexpected non-AX committed text: \(backend.buffer)")

        // u3: consecutive Latin sentence adds inter-sentence space with zero backspaces.
        let u3 = utterance(3, at: 30, session: "session-p")
        state.onFinal("Second sentence.", utterance: u3)
        _ = state.pendingLen
        check(backend.cgEventTypeCount == 2 && backend.cgEventBackspaceCount == 0,
              "second non-AX final count mismatch")
        check(backend.buffer == "Start: Hello world. Second sentence.",
              "non-AX inter-sentence spacing mismatch: \(backend.buffer)")

        // Direct delete attempt on non-AX target MUST refuse blind backspaces!
        let nonAXToken = InjectionTargetToken(
            appPID: backend.focusedPID,
            bundleIdentifier: backend.focusedBundleID,
            element: .synthetic("webview-editor"),
            windowTitle: backend.focusedWindowTitle,
            supportsVerifiedAX: false
        )
        let delOutcome = injector.replaceSuffixChecked(
            removedSuffix: "sentence.",
            insertText: "line.",
            target: nonAXToken,
            shouldContinue: { true }
        )
        check(delOutcome == .axUnsupported(reason: "unverifiable_delete"),
              "expected .axUnsupported(unverifiable_delete), got \(delOutcome)")
        check(backend.cgEventBackspaceCount == 0 && backend.cgEventTypeCount == 2,
              "direct delete on non-AX target sent blind HID events")
    }

    private static func testProtectedAXUnsupportedDowngradesPartialToHUDAndCommitsFinalOnce() {
        let (backend, _, state, _) = protectedFixture()
        backend.focusedSupportsAtomicAX = true
        backend.nextSetSelectedTextResult = .unsupported
        backend.resetBuffer("")

        var hudDrafts: [String?] = []
        state.onUnverifiableDraftPreview = { hudDrafts.append($0) }

        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("draft", utterance: u1)
        state.onPartial("draft two", utterance: u1)
        state.onFinal("final text.", utterance: u1)
        _ = state.pendingLen

        check(hudDrafts == ["draft", "draft two", nil], "AX-unsupported partial did not downgrade to HUD: \(hudDrafts)")
        check(backend.axWriteCount == 0 && backend.cgEventTypeCount == 1 && backend.cgEventBackspaceCount == 0,
              "AX-unsupported fallback should commit final once via CGEvent with zero backspaces")
        check(backend.buffer == "final text.", "AX-unsupported final buffer mismatch: \(backend.buffer)")
    }

    private static func testMuseFinalOnlyForThirtyUtterances() {
        let (backend, _, state, store) = protectedFixture()
        backend.focusedBundleID = "com.meta.endo"
        backend.staleSelectedRangeAfterWrite = true
        backend.resetBuffer("已有文字。")
        var expected = backend.buffer
        var previews = 0
        var writes: [String] = []
        state.onUnverifiableDraftPreview = { if $0 != nil { previews += 1 } }
        state.onFirstWriteSucceeded = { _, _, kind, _ in writes.append(kind) }
        for id in 1...30 {
            let u = utterance(id, at: TimeInterval(id), session: "session-p")
            if id != 30 {
                state.onPartial("喂", utterance: u)
                state.onPartial("喂喂", utterance: u)
                _ = state.pendingLen
                check(backend.buffer == expected && backend.axWriteCount == 0, "Muse draft escaped HUD")
            }
            let text = "第\(id)句，测试 Swift 和 🎙️。"
            state.onFinal(text, utterance: u)
            state.onFinal(text, utterance: u)
            state.onPartial("迟到草稿", utterance: u)
            _ = state.pendingLen
            expected += text
            check(backend.buffer == expected && backend.cgEventTypeCount == id, "Muse lost or duplicated a final")
        }
        check(previews == 58 && writes == Array(repeating: "final", count: 30), "incorrect preview or latency route")
        check(backend.axWriteCount == 0 && backend.axRangeSetCount == 0 && backend.cgEventBackspaceCount == 0,
              "Muse used tentative AX edits or backspaces")
        check(!store.hasRecoverableText, "Muse spuriously prompted for recovery")
    }

    private static func testMuseGuardrailsAndLateEvents() {
        for variant in ["secure", "selected", "moved", "filtered", "manual", "translated", "secureDuringDraft"] {
            let (backend, _, state, store) = protectedFixture()
            backend.focusedBundleID = "com.meta.endo"
            backend.resetBuffer("保留。")
            let u = utterance(1, session: "session-p")
            if variant == "translated" { state.noteObservedUtterance(u) }
            else { state.onPartial("草稿", utterance: u) }
            _ = state.pendingLen
            switch variant {
            case "secure": backend.secureEventInput = true
            case "selected": backend.setSelection(location: 0, length: 1)
            case "moved": backend.focusedElementID = "another"
            case "filtered": state.onFiltered(utterance: u)
            case "manual": _ = state.onUserInputInterrupted(at: 11)
            case "secureDuringDraft":
                backend.focusedIsSecure = true
                state.onPartial("敏感草稿", utterance: u)
                _ = state.pendingLen
                backend.focusedIsSecure = false
            default: break
            }
            state.onFinal("Hello.", utterance: u)
            _ = state.pendingLen
            check(backend.buffer == (variant == "translated" ? "保留。Hello." : "保留。"),
                  "Muse guard failed for \(variant)")
            check(backend.axWriteCount == 0 && backend.cgEventBackspaceCount == 0, "unsafe write in Muse")
            if variant.hasPrefix("secure") { check(!store.hasRecoverableText, "secure recovery leaked") }
        }
    }

    private static func testTranslatedFocusNavigation() {
        let (backend, _, state, store) = protectedFixture()
        let monitor = GlobalHotkeyMonitor()
        monitor.beginFocusNavigation = state.beginFocusNavigation
        monitor.endFocusNavigation = state.endFocusNavigation
        monitor.onUserInput = { _ = state.onUserInputInterrupted(at: 100) }
        func event(_ type: CGEventType, key: Int64 = 0, flags: CGEventFlags = []) {
            let e = CGEvent(keyboardEventSource: nil, virtualKey: CGKeyCode(key), keyDown: true)!
            e.flags = flags
            check(!monitor.handleEvent(type: type, event: e), "navigation was swallowed")
        }
        check(!state.beginFocusNavigation(), "ordinary dictation lost click cancellation")
        state.setTranslationMode(true)
        state.onFinal("Prior.", utterance: utterance(1, session: "session-p"), translating: true)
        let u = utterance(2, session: "session-p")
        state.noteObservedUtterance(u, preview: "源文本", translating: true)
        _ = state.pendingLen
        check(backend.buffer == "Prior.", "translation preview typed text")
        event(.keyDown, key: 48, flags: .maskCommand)
        backend.focusedPID = 200
        backend.focusedBundleID = "test.Web"
        backend.focusedElementID = "field-1"
        // Even a web control advertising writable AX must use one targeted event.
        backend.focusedRole = "AXWebArea"
        event(.flagsChanged)
        state.noteObservedUtterance(u, preview: "源文本二", translating: true)
        _ = state.pendingLen
        event(.leftMouseDown)
        backend.focusedElementID = "field-2"
        backend.resetBuffer("abc💡def")
        backend.setSelection(location: 5, length: 0)
        // Final during mouse down must wait for release, not use the old caret.
        state.onFinal("Once", utterance: u, translating: true)
        event(.leftMouseUp)
        state.onFinal("Once", utterance: u, translating: true)
        _ = state.pendingLen
        check(backend.buffer == "abc💡Oncedef" && backend.cgTypedStrings == ["Once"] && backend.postedPID == 200,
              "translated final missed caret, carried space or duplicated")
        check(backend.axWriteCount == 1 && !store.hasRecoverableText, "unexpected replay or recovery")
        event(.leftMouseDown)
        event(.leftMouseUp)
        backend.setSelection(location: 0, length: 0)
        state.onFinal("Start", utterance: utterance(3, session: "session-p"), translating: true)
        _ = state.pendingLen
        check(backend.buffer == "Startabc💡Oncedef", "final-only insertion carried stale spacing")
        event(.keyDown, key: 36)
        state.onFinal("Stale", utterance: utterance(4, session: "session-p"), translating: true)
        _ = state.pendingLen
        check(backend.cgEventTypeCount == 2, "manual Enter failed to cancel")
    }

    private static func testTranslatedWriteBoundaries() {
        for variant in ["secure", "secureOrigin", "selected", "draft", "unverified", "chunks", "field", "cancel", "moveDuringRead", "held"] {
            let (backend, _, state, store) = protectedFixture()
            state.setTranslationMode(true)
            let u = utterance(1, session: "session-p")
            backend.focusedIsSecure = variant == "secureOrigin"
            if variant == "draft" {
                state.onPartial("中文草稿", utterance: u)
            } else {
                state.noteObservedUtterance(u, preview: "中文", translating: true)
            }
            _ = state.pendingLen
            if variant == "draft" { check(!state.beginFocusNavigation(), "written draft was movable") }
            if variant != "field" { backend.focusedPID += 1 }
            backend.focusedElementID = "new"
            backend.focusedIsSecure = variant == "secure"
            backend.resetBuffer("ab")
            backend.setSelection(location: 1, length: variant == "selected" ? 1 : 0)
            if variant == "unverified" { backend.staleSelectedRangeAfterWrite = true }
            if variant == "chunks" {
                backend.focusedSupportsAtomicAX = false
                backend.betweenChunks = { [weak backend] in backend?.focusedPID += 1 }
            }
            if variant == "moveDuringRead" {
                backend.afterFirstReadback = {
                    _ = state.beginFocusNavigation()
                    state.endFocusNavigation()
                }
            }
            if variant == "cancel" || variant == "held" { _ = state.beginFocusNavigation() }
            let output = "1234567890123456end"
            state.onFinal(output, utterance: u, translating: true)
            if variant == "cancel" { _ = state.onUserInputInterrupted(at: 11) }
            state.onFinal(output, utterance: u, translating: true)
            _ = state.pendingLen
            switch variant {
            case "field", "unverified", "moveDuringRead":
                check(backend.buffer == "a" + output + "b" && backend.axWriteCount == 1,
                      "AX translated final did not write exactly once")
                check(store.hasRecoverableText == (variant != "field"), "wrong AX recovery")
            case "chunks":
                check(backend.buffer == "ab1234567890123456", "multi-chunk insert continued or replayed")
            default:
                check(backend.buffer == "ab", "unsafe translation write for \(variant)")
                if variant == "held" { check(store.hasRecoverableText, "missing recovery for stalled navigation") }
                if variant.hasPrefix("secure") || variant == "cancel" {
                    check(!store.hasRecoverableText, "private or cancelled sentence retained")
                }
            }
            check(backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0, "blind fallback")
        }
    }

    private static func testDelayedAXReadbackDoesNotRepeatWrite() {
        let (backend, _, state, store) = protectedFixture()
        backend.transientMissingReads = 1
        backend.transientStaleReads = 2
        let u = utterance(1, session: "session-p")
        state.onPartial("你好", utterance: u)
        _ = state.pendingLen
        check(backend.buffer == "你好" && backend.axWriteCount == 1, "readback retry retyped the draft")
        state.onFinal("您好。", utterance: u)
        _ = state.pendingLen
        check(backend.buffer == "您好。" && backend.axWriteCount == 2, "transient readback froze an editable field")
        check(backend.cgEventTypeCount == 0 && !store.hasRecoverableText, "transient readback promoted a false alarm")
    }

    private static func testPersistentReadbackFailureAdaptsAndPreservesCause() {
        let (backend, _, state, store) = protectedFixture()
        backend.staleSelectedRangeAfterWrite = true
        var outcomes: [TextInjectionOutcome] = []
        let previous = state.onProtectedOutcome
        state.onProtectedOutcome = { gen, u, result, final, text in
            outcomes.append(result)
            previous?(gen, u, result, final, text)
        }
        let u = utterance(1, session: "session-p")
        state.onPartial("原稿", utterance: u)
        _ = state.pendingLen
        check(!store.hasRecoverableText, "partial recovery could copy incomplete text")
        state.onFinal("完整定稿。", utterance: u)
        _ = state.pendingLen
        check(backend.axWriteCount == 1 && backend.cgEventTypeCount == 0 && backend.buffer == "原稿",
              "unconfirmed write replayed the same utterance")
        check(store.currentEntry()?.text == "完整定稿。", "missing full recovery after uncertain write")
        check(!outcomes.isEmpty && outcomes.allSatisfy { if case .writeUncertain = $0 { return true }; return false },
              "readback uncertainty was mislabeled as a focus change")
        backend.staleSelectedRangeAfterWrite = false
        backend.focusedElementID = "another-editor"
        let next = utterance(2, session: "session-p")
        state.onPartial("草稿", utterance: next)
        state.onPartial("草稿二", utterance: next)
        state.onFinal("第二句。", utterance: next)
        _ = state.pendingLen
        check(backend.buffer == "原稿第二句。" && backend.cgEventTypeCount == 1 && backend.axWriteCount == 1,
              "unreliable app was not automatically switched to final-only")
        backend.focusedPID += 1
        backend.focusedBundleID = "com.example.reliable"
        state.onPartial("实时", utterance: utterance(3, session: "session-p"))
        _ = state.pendingLen
        check(backend.buffer.hasSuffix("实时") && backend.axWriteCount == 2, "policy leaked into another app")
    }

    private static func testReadbackStopsOnFocusSecurityOrCancellation() {
        for variant in ["focus", "secure", "cancel"] {
            let (backend, _, state, store) = protectedFixture()
            backend.transientMissingReads = 1
            backend.afterFirstReadback = {
                switch variant {
                case "secure": backend.secureEventInput = true
                case "cancel": _ = state.onUserInputInterrupted(at: 11)
                default: backend.focusedElementID = "different"
                }
            }
            let u = utterance(1, session: "session-p")
            state.onPartial("草稿", utterance: u)
            state.onFinal("整句话。", utterance: u)
            _ = state.pendingLen
            check(backend.axWriteCount == 1 && backend.cgEventTypeCount == 0 && backend.buffer == "草稿",
                  "retargeted or cancelled retry rewrote input")
            if variant != "focus" { check(!store.hasRecoverableText, "cancelled or secure readback was retained") }
        }
    }

    private static func testLongForwardInsertStopsBetweenChunks() {
        for variant in ["secure", "changed", "selection"] {
            let (backend, _, state, store) = protectedFixture()
            backend.focusedBundleID = "com.meta.endo"
            backend.betweenChunks = { [weak backend] in
                switch variant {
                case "secure": backend?.focusedIsSecure = true
                case "selection": backend?.setSelection(location: 2, length: 1)
                default: backend?.focusedElementID = "new-editor"
                }
            }
            state.onFinal("0123456789abcdef禁止追加", utterance: utterance(1, session: "session-p"))
            _ = state.pendingLen
            check(backend.buffer == "0123456789abcdef", "changed target received remaining chunks")
            if variant == "secure" { check(!store.hasRecoverableText, "secure focus left recovery text") }
        }
    }

    private static func testPolicyScopeAndExpiry() {
        var policy = TextInputCompatibility()
        var field = InjectionTargetToken(appPID: 15, bundleIdentifier: "org.example.app",
                                         element: .synthetic("field"), windowTitle: nil, supportsVerifiedAX: true,
                                         role: "AXTextArea")
        policy.deferLiveWrites(for: field, now: 10)
        check(policy.previewReason(for: field, now: 11) != nil, "failed control not remembered")
        check(policy.previewReason(for: field, now: 1810) == nil, "compatibility override never expired")
        field.role = "AXTextField"
        check(policy.previewReason(for: field, now: 11) == nil, "one editor changed unrelated controls")
    }

    private static func testLateAXAvailabilityOnlyPromotesSameEditor() {
        for variant in ["same", "different", "secure", "unavailable"] {
            let (backend, _, state, store) = protectedFixture()
            backend.focusedSupportsAtomicAX = false
            backend.focusedAvailable = variant != "unavailable"
            backend.resetBuffer("Before ")
            let u = utterance(1, session: "session-p")
            state.onPartial("pre", utterance: u)
            _ = state.pendingLen
            check(backend.buffer == "Before ", "unverified first partial reached the field")
            backend.focusedSupportsAtomicAX = true
            backend.focusedAvailable = true
            if variant == "different" { backend.focusedElementID = "other" }
            if variant == "secure" { backend.focusedIsSecure = true }
            state.onPartial("preview", utterance: u)
            _ = state.pendingLen
            check(backend.buffer == (variant == "same" ? "Before preview" : "Before "),
                  "late AX promotion violated target identity")
            state.onFinal("pretty.", utterance: u)
            _ = state.pendingLen
            check(backend.buffer == (variant == "same" ? "Before pretty." : "Before "),
                  "late AX final wrote to wrong field or duplicated a draft")
            check(backend.cgEventTypeCount == 0 && backend.cgEventBackspaceCount == 0, "late AX used HID")
            if variant == "secure" || variant == "unavailable" {
                check(!store.hasRecoverableText, "secure or unidentified draft was cached")
            }
        }
    }

    private static func testUnverifiedSelectionCannotBeOverwritten() {
        let (backend, _, state, _) = protectedFixture()
        backend.focusedSupportsAtomicAX = false
        backend.resetBuffer("Keep this")
        backend.setSelection(location: 0, length: 4)
        state.onFinal("new", utterance: utterance(1, session: "session-p"))
        _ = state.pendingLen
        check(backend.buffer == "Keep this" && backend.cgEventTypeCount == 0, "HID overwrote a selection")
    }

    private static func testMenuStopKeepsTailAndExternalClickCancels() {
        let menu = StatusMenuInputGuard()
        menu.updateButton(CGRect(x: -100, y: 0, width: 95, height: 24))
        let (injector, state) = fixture()
        let u = utterance(1)
        state.onPartial("tail", utterance: u)
        _ = state.pendingLen
        func click(_ point: CGPoint, _ pid: Int64) {
            if !menu.isMenuInput(mouse: point, targetPID: pid) { _ = state.onUserInputInterrupted(at: 11) }
        }
        click(CGPoint(x: -24, y: 10), 0)
        menu.updateMenu(tracking: true)
        menu.updateHighlight(true)
        click(CGPoint(x: -60, y: 64), 0)
        check(menu.isMenuInput(mouse: nil, targetPID: Int64(getpid())), "keyboard menu navigation discarded speech")
        check(!menu.isMenuInput(mouse: .zero, targetPID: Int64(getpid()) + 1), "external click was ignored")
        menu.updateMenu(tracking: false)
        menu.updateHighlight(false)
        check(!menu.isMenuInput(mouse: nil, targetPID: 0), "a closed menu suppressed editor keystrokes")
        state.onFinal("tail words", utterance: u)
        state.onSessionStopped()
        check(state.pendingLen == 0 && injector.text == "tail words", "menu stop lost the last words")
        state.onSessionStarted("session-a")
        click(CGPoint(x: -60, y: 64), 0)
        state.onFinal("stale", utterance: u)
        _ = state.pendingLen
        check(injector.text == "tail words", "outside click did not cancel stale final")
    }

    private static func testProtectedFilteredDeletesOnlyVerifiedOwnDraft() {
        // Subcase A: normal AX target deletes ONLY its own verified draft.
        do {
            let (backend, _, state, _) = protectedFixture("session-f1")
            backend.resetBuffer("Keep ")
            let u1 = utterance(1, at: 10, session: "session-f1")
            state.onPartial("noise", utterance: u1)
            _ = state.pendingLen
            check(backend.buffer == "Keep noise", "setup failed")
            state.onFiltered(utterance: u1)
            _ = state.pendingLen
            check(backend.buffer == "Keep ", "normal filtered did not remove exact own draft: \(backend.buffer)")
            check(backend.cgEventBackspaceCount == 0, "normal AX filtered used HID backspaces")
        }

        // Subcase B: user edited text before filtered arrived -> ZERO deletions!
        do {
            let (backend, _, state, _) = protectedFixture("session-f2")
            backend.resetBuffer("Keep ")
            let u1 = utterance(1, at: 10, session: "session-f2")
            state.onPartial("noise", utterance: u1)
            _ = state.pendingLen
            backend.resetBuffer("Keep noise!")
            state.onFiltered(utterance: u1)
            _ = state.pendingLen
            check(backend.buffer == "Keep noise!", "filtered deleted user-modified text: \(backend.buffer)")
            check(backend.cgEventBackspaceCount == 0, "filtered fell back to blind backspaces")
        }

        // Subcase C: focus moved to another app before filtered arrived -> ZERO deletions!
        do {
            let (backend, _, state, _) = protectedFixture("session-f3")
            backend.focusedPID = 100
            backend.resetBuffer("Keep ")
            let u1 = utterance(1, at: 10, session: "session-f3")
            state.onPartial("noise", utterance: u1)
            _ = state.pendingLen
            backend.focusedPID = 200
            backend.resetBuffer("OtherApp")
            state.onFiltered(utterance: u1)
            _ = state.pendingLen
            check(backend.buffer == "OtherApp", "filtered deleted text in another app: \(backend.buffer)")
            check(backend.cgEventBackspaceCount == 0, "filtered sent blind backspaces to another app")
        }
    }

    private static func testProtectedEmojiAndUTF16OffsetsVerifiedAtomicAX() {
        let (backend, _, state, _) = protectedFixture()
        backend.resetBuffer("日记 🚀 ")

        let u1 = utterance(1, at: 10, session: "session-p")
        state.onPartial("今天很好🎉", utterance: u1)
        state.onFinal("今天很棒🎉！", utterance: u1)
        _ = state.pendingLen

        check(backend.buffer == "日记 🚀 今天很棒🎉！",
              "UTF-16 emoji atomic replacement mismatch: \(backend.buffer)")
        check(backend.cgEventBackspaceCount == 0 && backend.cgEventTypeCount == 0,
              "verified AX emoji replacement unexpectedly used CGEvent")
    }

    private static func testUnconfirmedTextRecoveryStoreLifecycle() {
        var now = Date(timeIntervalSince1970: 1_000)
        let store = UnconfirmedTextRecoveryStore(ttlSeconds: 60, nowProvider: { now })
        var clipboardWrites: [String] = []
        var changeEvents: [Bool] = []
        store.onChange = { changeEvents.append($0) }

        let u1 = utterance(1, at: 10, session: "s1")
        let u2 = utterance(2, at: 20, session: "s1")
        store.store(text: "first sentence", utterance: u1, reason: "focus_changed")
        check(clipboardWrites.isEmpty, "store must NOT touch clipboard automatically")
        check(store.hasRecoverableText && store.currentEntry()?.text == "first sentence", "entry not cached")

        // Only the latest entry is retained.
        store.store(text: "second sentence", utterance: u2, reason: "post_write_readback_uncertain")
        check(store.currentEntry()?.text == "second sentence", "store did not keep latest entry only")

        // Explicit copy writes clipboard ONCE and clears memory immediately.
        let copied = store.copyToClipboard { clipboardWrites.append($0) }
        check(copied && clipboardWrites == ["second sentence"], "explicit copy did not write expected text")
        check(!store.hasRecoverableText, "store did not clear after explicit copy")
        check(!store.copyToClipboard { clipboardWrites.append($0) }, "second copy should be no-op")

        // Dismiss / quit clears memory without touching clipboard.
        store.store(text: "dismiss me", utterance: u2, reason: "focus_changed")
        store.clear(reason: "app_terminate")
        check(!store.hasRecoverableText && clipboardWrites.count == 1, "clear touched clipboard or left entry")

        // Expiry invalidates entry automatically without touching clipboard.
        store.store(text: "expiring text", utterance: u2, reason: "focus_changed")
        now = now.addingTimeInterval(61)
        check(!store.hasRecoverableText, "expired entry still reported recoverable")
        check(!store.copyToClipboard { clipboardWrites.append($0) }, "expired entry copied to clipboard")
        check(clipboardWrites.count == 1, "expired copy touched clipboard")
        check(changeEvents.first == true && changeEvents.last == false, "onChange notifications inconsistent")
    }
}
