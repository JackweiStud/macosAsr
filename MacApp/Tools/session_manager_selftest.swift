import ApplicationServices
import Foundation

private func check(_ condition: @autoclosure () -> Bool, _ message: String) {
    if !condition() { fputs("FAIL: \(message)\n", stderr); exit(1) }
}
private func pump(until predicate: () -> Bool, _ message: String) {
    let deadline = Date().addingTimeInterval(4)
    while !predicate() && Date() < deadline {
        RunLoop.current.run(until: Date().addingTimeInterval(0.005))
    }
    check(predicate(), message)
}
private func failed(_ message: String) -> Error {
    NSError(domain: "ManagerSelfTest", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

/// Deterministic verified-AX + HID backend for full Manager/Controller/InjectionStateMachine integration tests.
private final class FakeAXBackend: TextInjectionBackend {
    private let lock = NSLock()
    var isAccessibilityTrusted: Bool = true
    var secureEventInput: Bool = false
    var focusedPID: pid_t = 100
    var focusedBundleID: String? = "com.apple.Notes"
    var focusedElementID: String? = "notes-1"
    var focusedWindowTitle: String? = "Note"
    var focusedIsSecure: Bool = false
    var focusedSupportsAtomicAX: Bool = true
    var focusedAvailable: Bool = true
    var staleSelectedRangeAfterWrite: Bool = false

    private var _buffer: String = ""
    private var _selectedRange: CFRange = CFRange(location: 0, length: 0)
    private var _axWriteCount = 0
    private var _cgEventTypeCount = 0
    private var _cgEventBackspaceCount = 0
    private var _wroteInCurrentCall = false

    var buffer: String { lock.lock(); defer { lock.unlock() }; return _buffer }
    var axWriteCount: Int { lock.lock(); defer { lock.unlock() }; return _axWriteCount }
    var cgEventTypeCount: Int { lock.lock(); defer { lock.unlock() }; return _cgEventTypeCount }
    var cgEventBackspaceCount: Int { lock.lock(); defer { lock.unlock() }; return _cgEventBackspaceCount }

    func resetBuffer(_ text: String) {
        lock.lock()
        defer { lock.unlock() }
        _buffer = text
        _wroteInCurrentCall = false
        _selectedRange = CFRange(location: text.utf16.count, length: 0)
    }

    func registerForAccessibilityPrompt() {}

    func isSecureEventInputEnabled() -> Bool {
        lock.lock(); defer { lock.unlock() }; return secureEventInput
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
            supportsVerifiedAX: focusedSupportsAtomicAX && !focusedIsSecure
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
        if _wroteInCurrentCall {
            if staleSelectedRangeAfterWrite {
                return CFRange(location: max(0, _selectedRange.location - 1), length: 0)
            }
            _wroteInCurrentCall = false
        }
        return _selectedRange
    }

    func readSuffixBeforeCaret(for token: InjectionTargetToken, caretLocation: Int, utf16Length: Int) -> String? {
        lock.lock()
        defer { lock.unlock() }
        let ns = _buffer as NSString
        guard caretLocation >= utf16Length, caretLocation <= ns.length, utf16Length >= 0 else { return nil }
        if utf16Length == 0 { return "" }
        return ns.substring(with: NSRange(location: caretLocation - utf16Length, length: utf16Length))
    }

    func setSelectedRange(_ range: CFRange, for token: InjectionTargetToken) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        _selectedRange = range
        return true
    }

    func setSelectedText(_ text: String, for token: InjectionTargetToken) -> AXTextWriteResult {
        lock.lock()
        defer { lock.unlock() }
        _axWriteCount += 1
        let ns = _buffer as NSString
        let loc = max(0, min(_selectedRange.location, ns.length))
        let len = max(0, min(_selectedRange.length, ns.length - loc))
        _buffer = ns.replacingCharacters(in: NSRange(location: loc, length: len), with: text)
        _selectedRange = CFRange(location: loc + text.utf16.count, length: 0)
        _wroteInCurrentCall = true
        return .succeeded
    }

    func postBackspace(count: Int, shouldContinue: () -> Bool) -> Bool {
        guard count > 0 else { return shouldContinue() }
        lock.lock()
        defer { lock.unlock() }
        _cgEventBackspaceCount += count
        for _ in 0 ..< count {
            guard shouldContinue() else { return false }
            if !_buffer.isEmpty { _buffer.removeLast() }
            _selectedRange = CFRange(location: _buffer.utf16.count, length: 0)
        }
        return shouldContinue()
    }

    func postUnicodeText(_ text: String, targetPID: pid_t?, shouldContinue: () -> Bool, beforeNextChunk: () -> Bool) -> Bool {
        guard !text.isEmpty else { return shouldContinue() }
        guard shouldContinue() else { return false }
        lock.lock()
        defer { lock.unlock() }
        _cgEventTypeCount += 1
        let ns = _buffer as NSString
        let loc = max(0, min(_selectedRange.location, ns.length))
        let len = max(0, min(_selectedRange.length, ns.length - loc))
        _buffer = ns.replacingCharacters(in: NSRange(location: loc, length: len), with: text)
        _selectedRange = CFRange(location: loc + text.utf16.count, length: 0)
        return shouldContinue()
    }
}

private final class ManagerFixture {
    let manager = DaemonManager.shared
    let injector: RecordingInjector
    let customInjector: TextInjecting
    let injection: InjectionStateMachine
    let controller: LiveDictationController
    let client: DaemonClient
    var observedStates: [DaemonState] = []
    var stateCallbackOffMain = false
    var failures: [String] = []

    init(injector custom: TextInjecting? = nil) {
        let rec = RecordingInjector()
        self.injector = rec
        let chosen: TextInjecting = custom ?? rec
        self.customInjector = chosen
        injection = InjectionStateMachine(injector: chosen)
        controller = LiveDictationController(stateMachine: injection)
        client = DaemonClient.latest!
        manager.onStateChange = { [unowned self] state in
            self.observedStates.append(state)
            self.stateCallbackOffMain = self.stateCallbackOffMain || !Thread.isMainThread
        }
    }
    func prepareSocket() {
        check(FileManager.default.createFile(atPath: ProjectPaths.socketPath.path, contents: Data()), "could not create isolated dummy socket")
    }
    func warmUp() {
        prepareSocket()
        let previous = client.pingReplies.count
        manager.warmUp()
        pump(until: { self.client.pingReplies.count == previous + 1 }, "Manager did not connect and ping isolated transport")
        check(manager.state == .loading, "warmup falsely became ready before pong")
        client.pingReplies.last?(.success(DaemonEvent(type: "pong", raw: ["model_loaded": true, "calibrated": true])))
        pump(until: { self.manager.state == .ready }, "ready pong did not update Manager")
        check(client.commands("config_update").count >= 1, "Manager did not push runtime settings after ready")
        check(client.connectCount >= 1 && client.connected, "warmup bypassed controllable transport")
        check(!controller.isActive, "Controller active before a started acknowledgement")
    }
    func requestStart() {
        controller.start { [unowned self] message in self.failures.append(message) }
    }
    func acknowledgeStart(_ id: String, resumed: Bool = false) {
        client.emit("session_started", raw: ["session_id": id, "resumed": resumed])
        check(manager.state == .listening && controller.isActive, "Manager/Controller disagreed after started(\(id))")
    }
    func start(_ id: String) {
        requestStart()
        check(manager.state == .starting && !controller.isActive, "request itself confirmed listening")
        client.commands("session_start").last?.completion?(.success(()))
        check(manager.state == .starting && !controller.isActive, "socket write success confirmed listening")
        acknowledgeStart(id)
        _ = injection.pendingLen
    }
    func text(_ type: String, _ value: String, session: String, id: Int = 1, at: TimeInterval = 10) {
        client.emit(type, raw: ["session_id": session, "utterance_id": id, "utterance_started_at": at, "text": value])
    }
    func checkThreading() {
        check(!stateCallbackOffMain, "Manager state callback escaped main thread")
        check(!injector.sawMainThreadInjection, "Controller injected text on main thread")
    }
}

@main
struct SessionManagerSelfTest {
    static func main() {
        check(Thread.isMainThread, "self-test must start on main thread")
        guard CommandLine.arguments.count == 2 else { fatalError("scenario argument required") }
        switch CommandLine.arguments[1] {
        case "acknowledgement": testAcknowledgement()
        case "quick-restart": testQuickRestart()
        case "resumed-session": testResumedSession()
        case "microphone-retry": testMicrophoneRetry()
        case "capture-failures": testCaptureFailures()
        case "stale-completions": testStaleCompletions()
        case "stop-while-starting": testStopWhileStarting()
        case "repeated-warmup-failure": testRepeatedWarmUpFailure()
        case "latency-tracker": testLatencyTracker()
        case "speech-end-latency": testSpeechEndLatency()
        case "mismatched-output-language": testMismatchedOutputLanguageFinalBlocked()
        case "language-switch-draft-safety": testLanguageSwitchDraftSafety()
        default: fatalError("unknown scenario")
        }
        print("PASS: production Manager/Controller integration — \(CommandLine.arguments[1])")
    }

    private static func testCaptureFailures() {
        let f = ManagerFixture(); f.warmUp(); f.start("A")
        var notices: [String] = []
        f.controller.onRecoveryNotice = { message, canCopy in
            check(!canCopy, "capture failure exposed a stale copy action")
            notices.append(message)
        }
        f.manager.defaultInputChanged()
        check(f.client.commands("config_update").last?.extra["input_device_changed"] as? Bool == true,
              "default mic change was not sent to the daemon")
        for code in ["mic_switching", "mic_recovered", "audio_loss", "translation_failed"] {
            f.client.emit("warning", raw: ["code": code])
        }
        check(notices.count == 4 && f.controller.isActive, "recoverable warning stopped or hid dictation")
        f.controller.stop()
        f.client.emit("error", raw: ["code": "flush_timeout", "session_id": "A", "message": "missing tail"])
        if case .error = f.manager.state {} else { fatalError("timeout falsely acknowledged a normal stop") }
        f.text("final", "old", session: "A")
        _ = f.injection.pendingLen
        check(notices.count == 5 && f.injector.text.isEmpty && !f.manager.desiredListening,
              "flush timeout was invisible or allowed a late write")
    }

    private static func testAcknowledgement() {
        let f = ManagerFixture(); f.warmUp(); f.start("A")
        check(f.client.commands("session_start").last?.extra["language"] as? String == "Chinese", "Manager omitted start language")
        f.text("partial", "收到确认", session: "A")
        _ = f.injection.pendingLen
        check(f.injector.text == "收到确认", "Controller did not forward real partial to injection")
        f.controller.stop()
        check(f.manager.state == .stopping && !f.controller.isActive, "stop failed to show finishing state")
        f.client.commands("session_stop").last?.completion?(.success(()))
        check(f.manager.state == .stopping, "stop socket write cleared state before acknowledgement")
        f.client.emit("session_stopped", raw: ["session_id": "A"])
        pump(until: { f.manager.state == .ready }, "stop acknowledgement plus injection barrier did not settle ready")
        check(!f.manager.desiredListening && !f.controller.isActive, "stopped Manager retained active UI/intent")
        f.checkThreading()
    }

    private static func testQuickRestart() {
        let f = ManagerFixture(); f.warmUp(); f.start("A")
        let gate = f.injector.pauseNextWrite()
        f.text("final", "旧会话尾音完整保留", session: "A")
        check(gate.waitUntilPaused(), "final text did not reach actual injection queue")
        f.controller.stop(); f.requestStart()
        check(f.manager.state == .stopping && f.manager.desiredListening && !f.controller.isActive, "restart intent or finishing UI lost")
        check(f.client.commands("session_start").count == 1 && f.client.commands("session_stop").count == 1, "Manager started B before stopped(A)")
        f.client.commands("session_stop").last?.completion?(.success(()))
        f.client.emit("session_stopped", raw: ["session_id": "A"])
        check(f.manager.state == .stopping && f.client.commands("session_start").count == 1, "new start crossed pending injection barrier")
        gate.release()
        pump(until: { f.client.commands("session_start").count == 2 }, "real injection barrier did not release queued start")
        check(f.injector.text == "旧会话尾音完整保留", "normal quick restart truncated previous final")
        check(f.manager.state == .starting && !f.controller.isActive, "B became active before daemon acknowledgement")
        f.client.commands("session_start").last?.completion?(.success(()))
        f.acknowledgeStart("B")
        f.client.emit("session_stopped", raw: ["session_id": "A"])
        f.client.emit("session_started", raw: ["session_id": "A"])
        check(f.manager.state == .listening && f.controller.isActive && f.manager.desiredListening, "duplicate A event disabled/replaced B")
        f.text("final", "新会话", session: "B")
        _ = f.injection.pendingLen
        check(f.injector.text == "旧会话尾音完整保留新会话", "Controller did not inject B after retiring A")
        f.checkThreading()
    }

    private static func testResumedSession() {
        let f = ManagerFixture(); f.warmUp(); f.requestStart(); f.acknowledgeStart("background-A", resumed: true)
        let discarded = f.client.commands("discard_utterance")
        check(discarded.count == 1, "resumed background session did not discard old daemon audio")
        check(discarded[0].extra["session_id"] as? String == "background-A", "resume discard targeted wrong session")
        guard let cutoff = discarded[0].extra["before"] as? TimeInterval else { fatalError("resume discard omitted cutoff") }
        f.text("partial", "重连前旧音频不能回填", session: "background-A", at: cutoff - 1)
        f.text("final", "重连前完整旧句不能回填", session: "background-A", at: cutoff - 1)
        _ = f.injection.pendingLen
        check(f.injector.text.isEmpty, "resumed session allowed old audio to inject")
        f.text("partial", "重连后新句", session: "background-A", id: 2, at: cutoff + 1)
        f.text("final", "重连后新句。", session: "background-A", id: 2, at: cutoff + 1)
        _ = f.injection.pendingLen
        check(f.injector.text == "重连后新句。", "resume cancellation gate blocked fresh speech or duplicated text")
        f.checkThreading()
    }

    private static func testMicrophoneRetry() {
        let f = ManagerFixture(); f.warmUp(); f.requestStart()
        let staleStart = f.client.commands("session_start")[0].completion!
        f.client.emit("error", raw: ["code": "mic_open_failed", "message": "mic denied"])
        check(f.manager.state == .ready && !f.manager.desiredListening && f.failures == ["mic denied"], "microphone failure did not leave reusable daemon")
        f.requestStart()
        let disconnects = f.client.disconnectCount
        staleStart(.failure(failed("obsolete start failure")))
        check(f.manager.state == .starting && f.client.disconnectCount == disconnects, "obsolete start failure cleaned new retry transport")
        f.acknowledgeStart("retry-B")
        f.text("final", "重试成功", session: "retry-B")
        _ = f.injection.pendingLen
        check(f.injector.text == "重试成功" && f.failures == ["mic denied"], "retry failure callback or text state was contaminated")
        f.checkThreading()
    }

    private static func testStaleCompletions() {
        let f = ManagerFixture(); f.warmUp(); f.start("A")
        let staleSend = f.client.commands("session_start")[0].completion!
        let stalePing = f.client.pingReplies[0]
        f.client.onConnectionFailure?(failed("active transport closed"))
        if case .error = f.manager.state {} else { fatalError("active transport failure was not surfaced") }
        check(!f.controller.isActive && !f.manager.desiredListening, "transport failure retained listening UI")
        f.warmUp(); f.start("B")
        let disconnects = f.client.disconnectCount
        staleSend(.failure(failed("old connection send failed late")))
        stalePing(.failure(failed("old warmup ping failed late")))
        f.client.emit("session_stopped", raw: ["session_id": "A"])
        check(f.client.disconnectCount == disconnects && f.client.connected, "stale completion disconnected recovered transport")
        check(f.manager.state == .listening && f.controller.isActive && f.manager.desiredListening, "stale callback overwrote recovered B state")
        f.text("final", "恢复后的输入", session: "B")
        _ = f.injection.pendingLen
        check(f.injector.text == "恢复后的输入", "recovered Controller injection was cancelled by old work")
        f.checkThreading()
    }

    private static func testRepeatedWarmUpFailure() {
        let f = ManagerFixture()
        // The isolated fake path is absent, so locateRepoRoot deterministically
        // rejects spawn without touching a real socket or launching a process.
        try? FileManager.default.removeItem(at: ProjectPaths.socketPath)
        var cancellationCount = 0
        var failureCount = 0
        let originalCancel = f.manager.cancelInjection
        let originalFailure = f.manager.onSessionFailure
        f.manager.cancelInjection = { cancellationCount += 1; originalCancel?() }
        f.manager.onSessionFailure = { message in failureCount += 1; originalFailure?(message) }
        f.manager.warmUp()
        pump(until: { if case .error = f.manager.state { return true }; return false }, "first failed warmup did not show error")
        let firstStateCount = f.observedStates.count
        check(cancellationCount == 1 && failureCount == 1, "first failure did not cancel/report exactly once")
        f.manager.warmUp() // Honor the real two-second retry backoff.
        pump(until: {
            guard f.observedStates.count > firstStateCount else { return false }
            if case .error = f.manager.state { return true }
            return false
        }, "second failed warmup left UI stuck loading")
        check(f.observedStates.filter { if case .error = $0 { return true }; return false }.count == 2,
              "each failed warmup must publish an error state")
        check(cancellationCount == 1 && failureCount == 1, "already-failed state repeated cancellation/failure alert")
        // Third failure hits the automatic restart cap (maxRestartFailures == 3);
        // manual resetRestartFailureBudget() must unlock recovery immediately.
        let secondStateCount = f.observedStates.count
        f.manager.warmUp()
        pump(until: {
            guard f.observedStates.count > secondStateCount else { return false }
            if case .error = f.manager.state { return true }
            return false
        }, "third failed warmup did not publish error")
        // Automatic retry is now locked out until manual reset.
        f.prepareSocket()
        let pingsBeforeLockout = f.client.pingReplies.count
        f.manager.warmUp()
        check(f.client.pingReplies.count == pingsBeforeLockout, "auto-retry bypassed maxRestartFailures cap")
        // Manual restart resets the budget and recovers cleanly.
        f.manager.resetRestartFailureBudget()
        f.warmUp()
        f.start("recovered")
        check(f.manager.state == .listening && f.controller.isActive, "manual restart after 3 failures did not recover")
        f.checkThreading()
    }

    private static func testStopWhileStarting() {
        let f = ManagerFixture(); f.warmUp(); f.requestStart(); f.controller.stop()
        check(f.manager.state == .starting && !f.manager.desiredListening && f.client.commands("session_stop").isEmpty, "stop during start sent unscoped stop")
        f.client.emit("session_started", raw: ["session_id": "A"])
        check(f.manager.state == .stopping && !f.controller.isActive && f.client.commands("session_stop").count == 1, "late start acknowledgement did not honor stop intent")
        f.client.emit("session_stopped", raw: ["session_id": "A"])
        pump(until: { f.manager.state == .ready }, "stop during startup did not settle ready")
        check(f.client.commands("session_start").count == 1, "stop during startup caused unintended restart")
        f.checkThreading()
    }

    private static func testLatencyTracker() {
        let tracker = DictationLatencyTracker()

        // 1. Session 1 (generation 1): deduplication, normal final-only short utterance, translation HUD vs write,
        //    cancelled utterance, write_failed utterance, and filtered no-result utterance.
        tracker.startSession(generation: 1, sessionID: "sid-1")

        // u=1: normal dictation with 2 partials + final -> deduplicated to 1 utterance & 1 firstWrite!
        let u1 = DictationUtterance(sessionID: "sid-1", utteranceID: 1, startedAt: 100.0)
        tracker.recordReceived(
            sessionGeneration: 1, utterance: u1, kind: "partial",
            translationActive: false, daemonEmittedAt: 100.20, nowUnix: 100.21, nowUptime: 500.21
        )
        tracker.recordReceived(
            sessionGeneration: 1, utterance: u1, kind: "partial",
            translationActive: false, daemonEmittedAt: 100.40, nowUnix: 100.41, nowUptime: 500.41
        )
        tracker.recordFirstWriteSucceeded(sessionGeneration: 1, utterance: u1, kind: "partial", writeUptime: 500.22)
        tracker.recordFirstWriteSucceeded(sessionGeneration: 1, utterance: u1, kind: "final", writeUptime: 500.80)

        // u=2: short utterance with final only (no partial) -> noPartialCount += 1, firstWrites += 1.
        let u2 = DictationUtterance(sessionID: "sid-1", utteranceID: 2, startedAt: 105.0)
        tracker.recordReceived(
            sessionGeneration: 1, utterance: u2, kind: "final",
            translationActive: false, daemonEmittedAt: 105.30, nowUnix: 105.31, nowUptime: 505.31
        )
        tracker.recordFirstWriteSucceeded(sessionGeneration: 1, utterance: u2, kind: "final", writeUptime: 505.33)

        // u=3: translation mode -> HUD draft and final translated write counted separately!
        let u3 = DictationUtterance(sessionID: "sid-1", utteranceID: 3, startedAt: 110.0)
        tracker.recordReceived(
            sessionGeneration: 1, utterance: u3, kind: "partial",
            translationActive: true, daemonEmittedAt: 110.25, nowUnix: 110.26, nowUptime: 510.26
        )
        tracker.recordHUDDraftDispatched(sessionGeneration: 1, utterance: u3, nowUptime: 510.27)
        tracker.recordHUDDraftDispatched(sessionGeneration: 1, utterance: u3, nowUptime: 510.50) // deduped
        tracker.recordReceived(
            sessionGeneration: 1, utterance: u3, kind: "final",
            translationActive: true, daemonEmittedAt: 111.10, nowUnix: 111.11, nowUptime: 511.11
        )
        tracker.recordFirstWriteSucceeded(sessionGeneration: 1, utterance: u3, kind: "final", writeUptime: 511.13)

        // u=4: write_failed utterance.
        let u4 = DictationUtterance(sessionID: "sid-1", utteranceID: 4, startedAt: 115.0)
        tracker.recordReceived(
            sessionGeneration: 1, utterance: u4, kind: "final",
            translationActive: false, daemonEmittedAt: 115.20, nowUnix: 115.21, nowUptime: 515.21
        )
        tracker.recordWriteFailed(sessionGeneration: 1, utterance: u4)

        // u=5: filtered without any output -> noResultCount += 1.
        let u5 = DictationUtterance(sessionID: "sid-1", utteranceID: 5, startedAt: 120.0)
        tracker.recordFiltered(sessionGeneration: 1, utterance: u5)

        // u=6: interrupted before write -> cancelledCount += 1.
        let u6 = DictationUtterance(sessionID: "sid-1", utteranceID: 6, startedAt: 125.0)
        tracker.recordReceived(
            sessionGeneration: 1, utterance: u6, kind: "partial",
            translationActive: false, daemonEmittedAt: 125.10, nowUnix: 125.11, nowUptime: 525.11
        )
        tracker.recordUserInterrupted(sessionID: "sid-1")

        // Stale generation 0 event must be ignored completely.
        tracker.recordReceived(
            sessionGeneration: 0, utterance: u1, kind: "final",
            translationActive: false, daemonEmittedAt: 100.5, nowUnix: 100.5, nowUptime: 500.5
        )

        guard let s1 = tracker.finishSession(sessionID: "sid-1") else {
            fatalError("expected summary for sid-1")
        }
        check(s1.utterances == 6, "expected 6 utterances, got \(s1.utterances)")
        check(s1.firstWrites == 3, "expected 3 firstWrites, got \(s1.firstWrites)")
        check(s1.hudDrafts == 1, "expected 1 hudDraft, got \(s1.hudDrafts)")
        check(s1.noPartialCount == 2, "expected 2 noPartialCount (u2 + u4), got \(s1.noPartialCount)")
        check(s1.cancelledCount == 1, "expected 1 cancelledCount (u6), got \(s1.cancelledCount)")
        check(s1.writeFailedCount == 1, "expected 1 writeFailedCount (u4), got \(s1.writeFailedCount)")
        check(s1.noResultCount == 1, "expected 1 noResultCount (u5), got \(s1.noResultCount)")

        // 2. Empty session with same ID on a new generation -> noResultCount == 1, independent of gen 1.
        tracker.startSession(generation: 2, sessionID: "sid-1")
        guard let s2 = tracker.finishSession(sessionID: "sid-1") else {
            fatalError("expected summary for empty sid-1 gen 2")
        }
        check(s2.utterances == 0 && s2.noResultCount == 1 && s2.firstWrites == 0,
              "empty session summary mismatch: \(s2)")
    }

    private static func testSpeechEndLatency() {
        let backend = FakeAXBackend()
        let f = ManagerFixture(injector: TextInjector(backend: backend))
        f.warmUp()
        f.start("duration")
        let now = Date().timeIntervalSince1970
        func emit(_ kind: String, _ id: Int, end: Double? = nil) {
            var raw: [String: Any] = [
                "session_id": "duration", "utterance_id": id,
                "utterance_started_at": now - 10, "text": "测试文字",
            ]
            if let end { raw["speech_ended_at"] = end }
            f.client.emit(kind, raw: raw)
            _ = f.injection.pendingLen
        }
        emit("partial", 1)
        check(backend.buffer == "测试文字" && AppLogger.finalLogs.isEmpty, "partial logged final latency")
        emit("final", 1, end: now - 0.75)
        emit("final", 1, end: now - 0.75)
        let lines = AppLogger.finalLogs
        check(lines.count == 1 && !lines[0].contains("测试文字"), "missing, duplicate or unsafe final log")
        let value = lines[0].components(separatedBy: "speech_end_to_write_ms=").last.flatMap { Double($0) }
        check((value ?? 0) >= 750 && (value ?? 0) < 5000, "latency must use speech end and milliseconds")
        emit("final", 2, end: now - 0.5)
        check(AppLogger.finalLogs.last?.contains("speech_end_to_write_ms=") == true, "final-only latency missing")
        emit("final", 3)
        emit("final", 4, end: now + 600)
        check(AppLogger.finalLogs.count == 4 &&
              AppLogger.finalLogs.suffix(2).allSatisfy { !$0.contains("speech_end_to_write_ms") },
              "old or invalid event timing should be omitted")
        backend.secureEventInput = true
        emit("final", 5, end: now - 0.5)
        check(AppLogger.finalLogs.count == 4, "blocked write was reported as successful")
    }

    private static func testMismatchedOutputLanguageFinalBlocked() {
        let f = ManagerFixture()
        f.warmUp()
        f.start("A")
        ConfigManager.shared.language = "Chinese"
        ConfigManager.shared.outputLanguage = "English"
        defer {
            ConfigManager.shared.language = "Chinese"
            ConfigManager.shared.outputLanguage = "Chinese"
        }
        var notices: [(String, Bool)] = []
        f.controller.onRecoveryNotice = { message, canCopy in
            check(Thread.isMainThread, "recovery notice escaped main thread")
            notices.append((message, canCopy))
        }
        // A stale final produced for Chinese must NEVER be injected when outputLanguage is English.
        f.client.emit("final", raw: [
            "session_id": "A",
            "utterance_id": 1,
            "utterance_started_at": 1000.0,
            "text": "不应写入英文框的中文原文",
            "output_language": "Chinese",
            "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(f.injector.text.isEmpty, "stale wrong-language final was injected: \(f.injector.text)")
        pump(until: { notices.contains(where: { $0.0 == "Translation failed · Nothing inserted" && !$0.1 }) },
             "missing translation_failed notice for mismatched output_language final")

        // A matching English final injects cleanly.
        f.client.emit("final", raw: [
            "session_id": "A",
            "utterance_id": 2,
            "utterance_started_at": 1002.0,
            "text": "Translated English output.",
            "output_language": "English",
            "translation_active": true,
        ])
        _ = f.injection.pendingLen
        check(f.injector.text == "Translated English output.", "matching translated final failed to inject")
        f.checkThreading()
    }

    private static func testLanguageSwitchDraftSafety() {
        // Helper to stop a session cleanly and drain the injection barrier.
        func stopAndSettle(_ f: ManagerFixture, sessionID: String) {
            f.controller.stop()
            f.client.commands("session_stop").last?.completion?(.success(()))
            f.client.emit("session_stopped", raw: ["session_id": sessionID])
            pump(until: { f.manager.state == .ready }, "session \(sessionID) did not settle ready")
        }

        // Reuse one ManagerFixture per sub-case with a fresh verified-AX TextInjector backend.
        let backend = FakeAXBackend()
        let f = ManagerFixture(injector: TextInjector(backend: backend))
        f.warmUp()

        var notices: [(String, Bool)] = []
        var hudPreviews: [String?] = []
        f.controller.onRecoveryNotice = { msg, canCopy in
            check(Thread.isMainThread, "recovery notice escaped main thread")
            notices.append((msg, canCopy))
        }
        f.controller.onDraftPreviewChanged = { text in
            hudPreviews.append(text)
        }

        func resetCase(
            session: String,
            lang: String = "Chinese",
            outLang: String = "Chinese",
            initialBuffer: String = "",
            bundleID: String = "com.apple.Notes",
            supportsAX: Bool = true
        ) {
            ConfigManager.shared.language = lang
            ConfigManager.shared.outputLanguage = outLang
            backend.secureEventInput = false
            backend.focusedIsSecure = false
            backend.focusedAvailable = true
            backend.staleSelectedRangeAfterWrite = false
            backend.focusedPID = 100
            backend.focusedBundleID = bundleID
            backend.focusedElementID = "editor-1"
            backend.focusedSupportsAtomicAX = supportsAX
            backend.resetBuffer(initialBuffer)
            notices.removeAll()
            hudPreviews.removeAll()
            f.start(session)
        }

        defer {
            ConfigManager.shared.language = "Chinese"
            ConfigManager.shared.outputLanguage = "Chinese"
        }

        // Path 1: 已写中文草稿 → 切英文 → 旧中文 final → 空（安全删除）
        resetCase(session: "S1")
        f.client.emit("partial", raw: [
            "session_id": "S1", "utterance_id": 1, "utterance_started_at": 100.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(backend.buffer == "中文草稿", "Path 1 setup did not write live draft")
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("final", raw: [
            "session_id": "S1", "utterance_id": 1, "utterance_started_at": 100.0,
            "text": "中文草稿。", "output_language": "Chinese", "translation_active": false,
        ])
        stopAndSettle(f, sessionID: "S1")
        check(backend.buffer.isEmpty, "Path 1 left stale draft: \(backend.buffer)")
        check(backend.cgEventBackspaceCount == 0, "Path 1 used blind HID backspaces")
        check(notices.contains(where: { $0.0 == "Translation failed · Nothing inserted" }), "Path 1 missing notice")

        // Path 2: 已写中文草稿 → 切英文 → HUD 草稿 → 英文 final → 仅有 Translated.
        resetCase(session: "S2")
        f.client.emit("partial", raw: [
            "session_id": "S2", "utterance_id": 1, "utterance_started_at": 200.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(backend.buffer == "中文草稿", "Path 2 setup failed")
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("partial", raw: [
            "session_id": "S2", "utterance_id": 1, "utterance_started_at": 200.0,
            "text": "中文草稿继续", "translation_active": true,
        ])
        _ = f.injection.pendingLen
        check(backend.buffer == "中文草稿", "Path 2 HUD partial wrote into editor")
        f.client.emit("final", raw: [
            "session_id": "S2", "utterance_id": 1, "utterance_started_at": 200.0,
            "text": "Translated.", "output_language": "English", "translation_active": true,
        ])
        stopAndSettle(f, sessionID: "S2")
        check(backend.buffer == "Translated.", "Path 2 expected Translated., got \(backend.buffer)")

        // Path 3: 已写中文草稿 → 切英文 → HUD 草稿 → 翻译失败 → 空（安全删除）
        resetCase(session: "S3")
        f.client.emit("partial", raw: [
            "session_id": "S3", "utterance_id": 1, "utterance_started_at": 300.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("partial", raw: [
            "session_id": "S3", "utterance_id": 1, "utterance_started_at": 300.0,
            "text": "中文草稿继续", "translation_active": true,
        ])
        _ = f.injection.pendingLen
        f.client.emit("filtered", raw: [
            "session_id": "S3", "utterance_id": 1, "utterance_started_at": 300.0,
            "text": "", "reason": "translation_failed",
        ])
        f.client.emit("warning", raw: ["code": "translation_failed", "message": "Translation unavailable."])
        stopAndSettle(f, sessionID: "S3")
        check(backend.buffer.isEmpty, "Path 3 left Chinese draft on translation_failed: \(backend.buffer)")
        check(backend.cgEventBackspaceCount == 0, "Path 3 used blind HID backspaces")
        check(notices.filter { $0.0 == "Translation failed · Nothing inserted" }.count == 1,
              "Path 3 notice count mismatch: \(notices)")

        // Path 4: 已写中文草稿 → 切英文 → HUD 草稿 → 旧中文 final → 空（安全删除）
        resetCase(session: "S4")
        f.client.emit("partial", raw: [
            "session_id": "S4", "utterance_id": 1, "utterance_started_at": 400.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("partial", raw: [
            "session_id": "S4", "utterance_id": 1, "utterance_started_at": 400.0,
            "text": "中文草稿继续", "translation_active": true,
        ])
        _ = f.injection.pendingLen
        f.client.emit("final", raw: [
            "session_id": "S4", "utterance_id": 1, "utterance_started_at": 400.0,
            "text": "中文草稿继续。", "output_language": "Chinese", "translation_active": false,
        ])
        stopAndSettle(f, sessionID: "S4")
        check(backend.buffer.isEmpty, "Path 4 left Chinese draft after HUD preview + stale final: \(backend.buffer)")
        check(notices.contains(where: { $0.0 == "Translation failed · Nothing inserted" }), "Path 4 missing notice")

        // Path 5: 已切英文 → 迟到的旧中文 partial (translation_active=false) → HUD 草稿 → 旧中文 final
        //         MUST NEVER call any write on the late partial!
        resetCase(session: "S5")
        ConfigManager.shared.outputLanguage = "English"
        let writesBeforePath5 = backend.axWriteCount
        let cgTypesBeforePath5 = backend.cgEventTypeCount
        let cgBackspacesBeforePath5 = backend.cgEventBackspaceCount
        f.client.emit("partial", raw: [
            "session_id": "S5", "utterance_id": 1, "utterance_started_at": 500.0,
            "text": "迟到的中文草稿", "translation_active": false,
        ])
        pump(until: { hudPreviews.contains("迟到的中文草稿") }, "Path 5 late partial was not staged in HUD")
        f.client.emit("partial", raw: [
            "session_id": "S5", "utterance_id": 1, "utterance_started_at": 500.0,
            "text": "HUD 草稿", "translation_active": true,
        ])
        f.client.emit("final", raw: [
            "session_id": "S5", "utterance_id": 1, "utterance_started_at": 500.0,
            "text": "迟到的中文草稿。", "output_language": "Chinese", "translation_active": false,
        ])
        stopAndSettle(f, sessionID: "S5")
        check(backend.axWriteCount == writesBeforePath5
              && backend.cgEventTypeCount == cgTypesBeforePath5
              && backend.cgEventBackspaceCount == cgBackspacesBeforePath5,
              "Path 5 late pre-switch partial called editor write!")
        check(backend.buffer.isEmpty, "Path 5 editor not empty: \(backend.buffer)")
        check(notices.contains(where: { $0.0 == "Translation failed · Nothing inserted" }), "Path 5 missing notice")

        // Edge Case 6: 用户手动修改草稿后翻译失败 → 禁止盲删、不断言 Nothing inserted、下一句正常
        resetCase(session: "S6")
        f.client.emit("partial", raw: [
            "session_id": "S6", "utterance_id": 1, "utterance_started_at": 600.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("partial", raw: [
            "session_id": "S6", "utterance_id": 1, "utterance_started_at": 600.0,
            "text": "中文草稿继续", "translation_active": true,
        ])
        _ = f.injection.pendingLen
        backend.resetBuffer("中文草稿-手改")
        f.client.emit("filtered", raw: [
            "session_id": "S6", "utterance_id": 1, "utterance_started_at": 600.0,
            "text": "", "reason": "translation_failed",
        ])
        f.client.emit("warning", raw: ["code": "translation_failed"])
        pump(until: { !notices.isEmpty }, "S6 missing failure notice")
        check(backend.buffer == "中文草稿-手改", "S6 blind-deleted user-edited draft: \(backend.buffer)")
        check(backend.cgEventBackspaceCount == 0, "S6 used HID backspaces on user-edited draft")
        check(!notices.contains(where: { $0.0.contains("Nothing inserted") }),
              "S6 falsely claimed Nothing inserted while draft remained: \(notices)")
        check(notices.contains(where: { $0.0 == "Translation failed · Check previous draft" }),
              "S6 expected Check previous draft notice, got \(notices)")
        // Next sentence must still inject cleanly.
        f.client.emit("final", raw: [
            "session_id": "S6", "utterance_id": 2, "utterance_started_at": 605.0,
            "text": "Next sentence.", "output_language": "English", "translation_active": true,
        ])
        stopAndSettle(f, sessionID: "S6")
        check(backend.buffer == "中文草稿-手改Next sentence.", "S6 next sentence corrupted: \(backend.buffer)")

        // Edge Case 7: 切焦点后旧中文 final → 另一输入框零删除/零写入、不断言 Nothing inserted、下一句写到新焦点
        resetCase(session: "S7")
        f.client.emit("partial", raw: [
            "session_id": "S7", "utterance_id": 1, "utterance_started_at": 700.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        ConfigManager.shared.outputLanguage = "English"
        backend.focusedPID = 200
        backend.focusedBundleID = "com.apple.Safari"
        backend.focusedElementID = "safari-input"
        backend.resetBuffer("KeepSafari ")
        let writesBeforeFocusBlock = backend.axWriteCount
        f.client.emit("final", raw: [
            "session_id": "S7", "utterance_id": 1, "utterance_started_at": 700.0,
            "text": "中文草稿。", "output_language": "Chinese", "translation_active": false,
        ])
        pump(until: { !notices.isEmpty }, "S7 missing notice after focus change")
        check(backend.buffer == "KeepSafari ", "S7 touched another app's input: \(backend.buffer)")
        check(backend.axWriteCount == writesBeforeFocusBlock && backend.cgEventBackspaceCount == 0,
              "S7 wrote or deleted in another app")
        check(!notices.contains(where: { $0.0.contains("Nothing inserted") }),
              "S7 falsely claimed Nothing inserted after focus change: \(notices)")
        f.client.emit("final", raw: [
            "session_id": "S7", "utterance_id": 2, "utterance_started_at": 705.0,
            "text": "Hello Safari.", "output_language": "English", "translation_active": true,
        ])
        stopAndSettle(f, sessionID: "S7")
        check(backend.buffer == "KeepSafari Hello Safari.", "S7 next utterance in Safari failed: \(backend.buffer)")

        // Edge Case 8: 进入安全输入框 → 零删除、提示 Blocked in secure field、不断言 Nothing inserted
        resetCase(session: "S8")
        f.client.emit("partial", raw: [
            "session_id": "S8", "utterance_id": 1, "utterance_started_at": 800.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        ConfigManager.shared.outputLanguage = "English"
        backend.secureEventInput = true
        f.client.emit("filtered", raw: [
            "session_id": "S8", "utterance_id": 1, "utterance_started_at": 800.0,
            "text": "", "reason": "translation_failed",
        ])
        f.client.emit("warning", raw: ["code": "translation_failed"])
        stopAndSettle(f, sessionID: "S8")
        check(backend.buffer == "中文草稿", "S8 deleted while secure input active")
        check(notices.contains(where: { $0.0 == "Blocked in secure field" }), "S8 missing secure field notice: \(notices)")
        check(!notices.contains(where: { $0.0.contains("Nothing inserted") }), "S8 falsely claimed Nothing inserted in secure field")
        check(!f.controller.recoveryStore.hasRecoverableText, "S8 cached secure text")

        // Edge Case 9: Muse / Electron 仅预览目标 → 翻译失败零退格 + Nothing inserted + 下一句正常
        resetCase(session: "S9", initialBuffer: "已有内容 ", bundleID: "com.meta.endo", supportsAX: false)
        let museWritesBefore = backend.axWriteCount
        let museCGTypesBefore = backend.cgEventTypeCount
        let museCGBackspacesBefore = backend.cgEventBackspaceCount
        f.client.emit("partial", raw: [
            "session_id": "S9", "utterance_id": 1, "utterance_started_at": 900.0,
            "text": "中文预览", "translation_active": false,
        ])
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("partial", raw: [
            "session_id": "S9", "utterance_id": 1, "utterance_started_at": 900.0,
            "text": "中文预览二", "translation_active": true,
        ])
        f.client.emit("filtered", raw: [
            "session_id": "S9", "utterance_id": 1, "utterance_started_at": 900.0,
            "text": "", "reason": "translation_failed",
        ])
        f.client.emit("warning", raw: ["code": "translation_failed"])
        pump(until: { notices.contains(where: { $0.0 == "Translation failed · Nothing inserted" }) },
             "S9 missing Nothing inserted notice for Muse")
        check(backend.buffer == "已有内容 "
              && backend.axWriteCount == museWritesBefore
              && backend.cgEventTypeCount == museCGTypesBefore
              && backend.cgEventBackspaceCount == museCGBackspacesBefore,
              "S9 Muse preview touched editor on filtered utterance")
        f.client.emit("final", raw: [
            "session_id": "S9", "utterance_id": 2, "utterance_started_at": 905.0,
            "text": "Hello Muse.", "output_language": "English", "translation_active": true,
        ])
        stopAndSettle(f, sessionID: "S9")
        check(backend.buffer == "已有内容 Hello Muse.", "S9 Muse next sentence failed: \(backend.buffer)")
        check(backend.cgEventBackspaceCount == museCGBackspacesBefore, "S9 Muse used backspaces")

        // Edge Case 10: 切回同语种未确认前只走 HUD，收到 config_updated 确认后恢复实时出字
        resetCase(session: "S10", lang: "Chinese", outLang: "English")
        ConfigManager.shared.outputLanguage = "Chinese"
        f.manager.pushRuntimeDictationSettings()
        let writesBeforeConfirm = backend.axWriteCount
        f.client.emit("partial", raw: [
            "session_id": "S10", "utterance_id": 1, "utterance_started_at": 1000.0,
            "text": "确认前草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(backend.axWriteCount == writesBeforeConfirm && backend.buffer.isEmpty,
              "S10 wrote draft before daemon confirmed language switch back")
        f.client.emit("config_updated", raw: ["language": "Chinese", "output_language": "Chinese"])
        f.client.emit("partial", raw: [
            "session_id": "S10", "utterance_id": 2, "utterance_started_at": 1005.0,
            "text": "确认后实时", "language": "Chinese", "output_language": "Chinese", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(backend.buffer == "确认后实时", "S10 live typing did not resume after config_updated: \(backend.buffer)")
        f.client.emit("final", raw: [
            "session_id": "S10", "utterance_id": 2, "utterance_started_at": 1005.0,
            "text": "确认后实时出字。", "output_language": "Chinese", "translation_active": false,
        ])
        stopAndSettle(f, sessionID: "S10")
        check(backend.buffer == "确认后实时出字。", "S10 stop-mic tail settlement mismatch: \(backend.buffer)")

        // Edge Case 11: 中文草稿写入成功 → 下一次草稿更新发生焦点冲突 (clearPending) → 切英文 → 翻译失败
        //               禁止盲删，且绝不可提示 Nothing inserted！
        resetCase(session: "S11")
        f.client.emit("partial", raw: [
            "session_id": "S11", "utterance_id": 1, "utterance_started_at": 1100.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(backend.buffer == "中文草稿", "S11 setup failed")
        // Focus changes BEFORE language switch; next partial triggers targetConflict & clearPending().
        backend.focusedPID = 202
        backend.focusedBundleID = "com.apple.Safari"
        backend.focusedElementID = "safari-2"
        f.client.emit("partial", raw: [
            "session_id": "S11", "utterance_id": 1, "utterance_started_at": 1100.0,
            "text": "中文草稿冲突更新", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(f.injection.pendingLen == 0 && backend.buffer == "中文草稿", "S11 focus conflict mutated buffer")
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("filtered", raw: [
            "session_id": "S11", "utterance_id": 1, "utterance_started_at": 1100.0,
            "text": "", "reason": "translation_failed",
        ])
        f.client.emit("warning", raw: ["code": "translation_failed"])
        stopAndSettle(f, sessionID: "S11")
        check(backend.buffer == "中文草稿", "S11 blind-deleted original Chinese draft")
        check(backend.cgEventBackspaceCount == 0, "S11 sent blind backspaces")
        check(!notices.contains(where: { $0.0.contains("Nothing inserted") }),
              "S11 falsely claimed Nothing inserted after prior draft + focus conflict: \(notices)")
        check(notices.contains(where: { $0.0 == "Translation failed · Check previous draft" }),
              "S11 missing Check previous draft notice: \(notices)")

        // Edge Case 12: 中文草稿写入成功 → 下一次草稿更新发生写入后无法确认 (writeUncertain) → 切英文 → 翻译失败
        resetCase(session: "S12")
        f.client.emit("partial", raw: [
            "session_id": "S12", "utterance_id": 1, "utterance_started_at": 1200.0,
            "text": "中文草稿", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        backend.staleSelectedRangeAfterWrite = true
        f.client.emit("partial", raw: [
            "session_id": "S12", "utterance_id": 1, "utterance_started_at": 1200.0,
            "text": "中文草稿二", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(f.injection.pendingLen == 0 && backend.buffer == "中文草稿二", "S12 uncertain write setup mismatch")
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("filtered", raw: [
            "session_id": "S12", "utterance_id": 1, "utterance_started_at": 1200.0,
            "text": "", "reason": "translation_failed",
        ])
        f.client.emit("warning", raw: ["code": "translation_failed"])
        stopAndSettle(f, sessionID: "S12")
        check(backend.buffer == "中文草稿二", "S12 deleted uncertain draft: \(backend.buffer)")
        check(backend.cgEventBackspaceCount == 0, "S12 sent blind backspaces after uncertain write")
        check(!notices.contains(where: { $0.0.contains("Nothing inserted") }),
              "S12 falsely claimed Nothing inserted after writeUncertain: \(notices)")
        check(notices.contains(where: { $0.0 == "Translation failed · Check previous draft" }),
              "S12 missing Check previous draft notice: \(notices)")

        // Edge Case 13: 首次草稿写入即无法确认 (writeUncertain) → 切英文 → 旧中文 final 被拦截
        resetCase(session: "S13", bundleID: "com.example.CustomEditor")
        backend.staleSelectedRangeAfterWrite = true
        f.client.emit("partial", raw: [
            "session_id": "S13", "utterance_id": 1, "utterance_started_at": 1300.0,
            "text": "首句不确定", "translation_active": false,
        ])
        _ = f.injection.pendingLen
        check(f.injection.pendingLen == 0 && backend.buffer == "首句不确定", "S13 first uncertain write setup mismatch")
        ConfigManager.shared.outputLanguage = "English"
        f.client.emit("final", raw: [
            "session_id": "S13", "utterance_id": 1, "utterance_started_at": 1300.0,
            "text": "首句不确定。", "output_language": "Chinese", "translation_active": false,
        ])
        stopAndSettle(f, sessionID: "S13")
        check(backend.buffer == "首句不确定", "S13 deleted unconfirmed first draft")
        check(backend.cgEventBackspaceCount == 0, "S13 sent blind backspaces")
        check(!notices.contains(where: { $0.0.contains("Nothing inserted") }),
              "S13 falsely claimed Nothing inserted after first-partial writeUncertain: \(notices)")
        check(notices.contains(where: { $0.0 == "Translation failed · Check previous draft" }),
              "S13 missing Check previous draft notice: \(notices)")
        // Full IPC event routing: no actual editor draft, two apps, one final write.
        resetCase(session: "S14", outLang: "English")
        f.injection.setTranslationMode(true)
        func translated(_ kind: String, _ text: String) {
            f.client.emit(kind, raw: [
                "session_id": "S14", "utterance_id": 1, "utterance_started_at": 1400.0,
                "text": text, "output_language": "English", "translation_active": true,
            ])
            _ = f.injection.pendingLen
        }
        translated("partial", "草稿")
        check(f.injection.beginFocusNavigation(), "translation click discarded pending speech")
        backend.focusedPID = 200
        backend.focusedElementID = "browser-field"
        backend.focusedBundleID = "test.Browser"
        backend.focusedSupportsAtomicAX = false
        f.injection.endFocusNavigation()
        translated("partial", "草稿二")
        let before = backend.cgEventTypeCount
        translated("final", "Hello.")
        translated("final", "Hello.")
        stopAndSettle(f, sessionID: "S14")
        check(backend.buffer == "Hello." && backend.cgEventTypeCount == before + 1,
              "translation focus switch lost or repeated output")
        f.checkThreading()
    }
}
