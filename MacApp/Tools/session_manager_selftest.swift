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

private final class ManagerFixture {
    let manager = DaemonManager.shared
    let injector = RecordingInjector()
    let injection: InjectionStateMachine
    let controller: LiveDictationController
    let client: DaemonClient
    var observedStates: [DaemonState] = []
    var stateCallbackOffMain = false
    var failures: [String] = []

    init() {
        injection = InjectionStateMachine(injector: injector)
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
        f.warmUp() // A subsequent healthy connection remains retryable.
        f.start("recovered")
        check(f.manager.state == .listening && f.controller.isActive, "repeated warmup failures prevented recovery")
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
}
