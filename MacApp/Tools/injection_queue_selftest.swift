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

@main
struct InjectionQueueSelfTest {
    static func main() {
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
        print("PASS: injection queue ordering, inter-sentence spacing, HUD-staged zero-backspace finals, UTF-16 chunking, and send-residual regression self-test (16 cases)")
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
}
