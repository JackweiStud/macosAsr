import Cocoa

/// Thread-safe, per-(sessionGeneration, sessionID, utteranceID) deduplicated latency tracker.
///
/// Unified origin: `utterance.startedAt` (Unix seconds of the VAD continuous-speech first frame).
/// - Cross-process deltas (`daemon_emit_ms`, `swift_recv_ms`) use Unix epoch difference against `startedAt`.
/// - In-process deltas (`write_ms`, `hud_ms`) use monotonic `ProcessInfo.processInfo.systemUptime`.
/// - Separates normal dictation first-write from translation HUD-draft and translated final-write.
/// - Counts no-partial (final-only), cancelled, write-failed, and no-result utterances per session.
/// - Never logs transcript text, window titles, or clipboard contents.
final class DictationLatencyTracker {
    struct UtteranceKey: Hashable {
        let sessionGeneration: UInt64
        let sessionID: String
        let utteranceID: Int
    }

    private struct UtteranceRecord {
        let startedAtUnix: TimeInterval
        let mode: String // "normal" | "translate"
        let firstEventKind: String // "partial" | "final"
        let daemonEmittedAtUnix: TimeInterval?
        let swiftRecvUnix: TimeInterval
        let swiftRecvUptime: TimeInterval
        var finalDaemonEmittedAtUnix: TimeInterval?
        var finalSwiftRecvUnix: TimeInterval?
        var finalSwiftRecvUptime: TimeInterval?
        var sawPartial: Bool
        var hudDraftLogged: Bool = false
        var firstWriteLogged: Bool = false
        var cancelled: Bool = false
        var writeFailed: Bool = false
        var filteredWithoutOutput: Bool = false
    }

    struct SessionSummary: Equatable {
        let sessionID: String
        let utterances: Int
        let firstWrites: Int
        let hudDrafts: Int
        let noPartialCount: Int
        let cancelledCount: Int
        let writeFailedCount: Int
        let noResultCount: Int
    }

    private let lock = NSLock()
    private var activeSessionGeneration: UInt64 = 0
    private var activeSessionID: String?
    private var records: [UtteranceKey: UtteranceRecord] = [:]

    func startSession(generation: UInt64, sessionID: String) {
        lock.lock()
        activeSessionGeneration = generation
        activeSessionID = sessionID
        records.removeAll()
        lock.unlock()
    }

    func recordReceived(
        sessionGeneration: UInt64,
        utterance: DictationUtterance,
        kind: String,
        translationActive: Bool,
        daemonEmittedAt: TimeInterval?,
        nowUnix: TimeInterval = Date().timeIntervalSince1970,
        nowUptime: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        let key = UtteranceKey(
            sessionGeneration: sessionGeneration,
            sessionID: utterance.sessionID,
            utteranceID: utterance.utteranceID
        )
        lock.lock()
        defer { lock.unlock() }
        guard activeSessionID == utterance.sessionID, activeSessionGeneration == sessionGeneration else { return }
        if var existing = records[key] {
            if kind == "partial" {
                existing.sawPartial = true
            } else if kind == "final" && existing.finalSwiftRecvUptime == nil {
                existing.finalDaemonEmittedAtUnix = daemonEmittedAt
                existing.finalSwiftRecvUnix = nowUnix
                existing.finalSwiftRecvUptime = nowUptime
            }
            records[key] = existing
            return
        }
        records[key] = UtteranceRecord(
            startedAtUnix: utterance.startedAt,
            mode: translationActive ? "translate" : "normal",
            firstEventKind: kind,
            daemonEmittedAtUnix: daemonEmittedAt,
            swiftRecvUnix: nowUnix,
            swiftRecvUptime: nowUptime,
            finalDaemonEmittedAtUnix: kind == "final" ? daemonEmittedAt : nil,
            finalSwiftRecvUnix: kind == "final" ? nowUnix : nil,
            finalSwiftRecvUptime: kind == "final" ? nowUptime : nil,
            sawPartial: kind == "partial"
        )
    }

    func recordHUDDraftDispatched(
        sessionGeneration: UInt64,
        utterance: DictationUtterance,
        nowUptime: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        let key = UtteranceKey(
            sessionGeneration: sessionGeneration,
            sessionID: utterance.sessionID,
            utteranceID: utterance.utteranceID
        )
        lock.lock()
        guard activeSessionID == utterance.sessionID, activeSessionGeneration == sessionGeneration,
              var rec = records[key], !rec.hudDraftLogged
        else {
            lock.unlock()
            return
        }
        rec.hudDraftLogged = true
        records[key] = rec
        lock.unlock()

        let swiftRecvMs = max(0.0, (rec.swiftRecvUnix - rec.startedAtUnix) * 1000.0)
        let hudDispatchMs = max(0.0, (nowUptime - rec.swiftRecvUptime) * 1000.0)
        let totalMs = swiftRecvMs + hudDispatchMs
        let emitPart: String = {
            guard let emitUnix = rec.daemonEmittedAtUnix else { return "" }
            let emitMs = max(0.0, (emitUnix - rec.startedAtUnix) * 1000.0)
            return String(format: " daemon_emit_ms=%.1f", emitMs)
        }()
        AppLogger.log(
            String(
                format: "latency_hud_draft sid=%@ u=%d mode=%@%@ swift_recv_ms=%.1f hud_ms=%.1f total_ms=%.1f",
                utterance.sessionID,
                utterance.utteranceID,
                rec.mode,
                emitPart,
                swiftRecvMs,
                hudDispatchMs,
                totalMs
            )
        )
    }

    func recordFirstWriteSucceeded(
        sessionGeneration: UInt64,
        utterance: DictationUtterance,
        kind: String,
        writeUptime: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        let key = UtteranceKey(
            sessionGeneration: sessionGeneration,
            sessionID: utterance.sessionID,
            utteranceID: utterance.utteranceID
        )
        lock.lock()
        guard activeSessionID == utterance.sessionID, activeSessionGeneration == sessionGeneration,
              var rec = records[key], !rec.firstWriteLogged
        else {
            lock.unlock()
            return
        }
        rec.firstWriteLogged = true
        records[key] = rec
        lock.unlock()

        let useFinalTimestamps = (kind == "final" && rec.finalSwiftRecvUnix != nil && rec.finalSwiftRecvUptime != nil)
        let recvUnix = useFinalTimestamps ? rec.finalSwiftRecvUnix! : rec.swiftRecvUnix
        let recvUptime = useFinalTimestamps ? rec.finalSwiftRecvUptime! : rec.swiftRecvUptime
        let emitUnixOpt = useFinalTimestamps ? rec.finalDaemonEmittedAtUnix : rec.daemonEmittedAtUnix

        let swiftRecvMs = max(0.0, (recvUnix - rec.startedAtUnix) * 1000.0)
        let writeMs = max(0.0, (writeUptime - recvUptime) * 1000.0)
        let totalMs = swiftRecvMs + writeMs
        let emitPart: String = {
            guard let emitUnix = emitUnixOpt else { return "" }
            let emitMs = max(0.0, (emitUnix - rec.startedAtUnix) * 1000.0)
            return String(format: " daemon_emit_ms=%.1f", emitMs)
        }()
        AppLogger.log(
            String(
                format: "latency_first_write sid=%@ u=%d mode=%@ kind=%@%@ swift_recv_ms=%.1f write_ms=%.1f total_ms=%.1f",
                utterance.sessionID,
                utterance.utteranceID,
                rec.mode,
                kind,
                emitPart,
                swiftRecvMs,
                writeMs,
                totalMs
            )
        )
    }

    func recordWriteFailed(sessionGeneration: UInt64, utterance: DictationUtterance) {
        let key = UtteranceKey(
            sessionGeneration: sessionGeneration,
            sessionID: utterance.sessionID,
            utteranceID: utterance.utteranceID
        )
        lock.lock()
        if activeSessionID == utterance.sessionID, activeSessionGeneration == sessionGeneration,
           var rec = records[key]
        {
            rec.writeFailed = true
            records[key] = rec
        }
        lock.unlock()
    }

    func recordFiltered(sessionGeneration: UInt64, utterance: DictationUtterance) {
        let key = UtteranceKey(
            sessionGeneration: sessionGeneration,
            sessionID: utterance.sessionID,
            utteranceID: utterance.utteranceID
        )
        lock.lock()
        if activeSessionID == utterance.sessionID, activeSessionGeneration == sessionGeneration {
            if var rec = records[key] {
                if !rec.firstWriteLogged && !rec.hudDraftLogged {
                    rec.filteredWithoutOutput = true
                    records[key] = rec
                }
            } else {
                var rec = UtteranceRecord(
                    startedAtUnix: utterance.startedAt,
                    mode: "normal",
                    firstEventKind: "filtered",
                    daemonEmittedAtUnix: nil,
                    swiftRecvUnix: Date().timeIntervalSince1970,
                    swiftRecvUptime: ProcessInfo.processInfo.systemUptime,
                    sawPartial: false
                )
                rec.filteredWithoutOutput = true
                records[key] = rec
            }
        }
        lock.unlock()
    }

    func recordUserInterrupted(sessionID: String) {
        lock.lock()
        if activeSessionID == sessionID {
            for (key, var rec) in records where !rec.firstWriteLogged && !rec.writeFailed && !rec.filteredWithoutOutput {
                rec.cancelled = true
                records[key] = rec
            }
        }
        lock.unlock()
    }

    @discardableResult
    func finishSession(sessionID: String) -> SessionSummary? {
        lock.lock()
        guard activeSessionID == sessionID else {
            lock.unlock()
            return nil
        }
        let snapshot = Array(records.values)
        activeSessionID = nil
        records.removeAll()
        lock.unlock()

        let firstWrites = snapshot.filter { $0.firstWriteLogged }.count
        let hudDrafts = snapshot.filter { $0.hudDraftLogged }.count
        let noPartial = snapshot.filter { !$0.sawPartial && $0.firstEventKind == "final" }.count
        let cancelled = snapshot.filter { $0.cancelled }.count
        let writeFailed = snapshot.filter { $0.writeFailed }.count
        let noResult = snapshot.isEmpty
            ? 1
            : snapshot.filter { $0.filteredWithoutOutput && !$0.firstWriteLogged && !$0.hudDraftLogged }.count

        let summary = SessionSummary(
            sessionID: sessionID,
            utterances: snapshot.count,
            firstWrites: firstWrites,
            hudDrafts: hudDrafts,
            noPartialCount: noPartial,
            cancelledCount: cancelled,
            writeFailedCount: writeFailed,
            noResultCount: noResult
        )
        AppLogger.log(
            "latency_session_summary sid=\(sessionID) utterances=\(summary.utterances) "
                + "first_writes=\(summary.firstWrites) hud_drafts=\(summary.hudDrafts) "
                + "no_partial=\(summary.noPartialCount) cancelled=\(summary.cancelledCount) "
                + "write_failed=\(summary.writeFailedCount) no_result=\(summary.noResultCount)"
        )
        return summary
    }
}

/// P0d: menu-triggered live dictation — Daemon partial/final → InjectionStateMachine.
final class LiveDictationController {
    private let stateMachine: InjectionStateMachine
    private let latencyTracker = DictationLatencyTracker()
    let recoveryStore: UnconfirmedTextRecoveryStore
    private let draftEpochLock = NSLock()
    private var draftClearEpoch: UInt64 = 0
    private var onStartFailure: ((String) -> Void)?

    /// Cross-language or unverifiable-target live preview routed strictly to the HUD.
    var onDraftPreviewChanged: ((String?) -> Void)?

    /// Final text committed to the target, shown dimmed in-place inside a fixed-frame HUD.
    /// `nil` clears any active/dimmed draft immediately (e.g., blocked secure field or cancelled write).
    var onDraftSettled: ((String?) -> Void)?

    /// Non-blocking recovery notice for the HUD (`(message, canCopy)`).
    var onRecoveryNotice: ((String, Bool) -> Void)?
    private var sessionOpened = false
    private var pendingTranslationFailureWarnings = 0

    init(
        stateMachine: InjectionStateMachine,
        recoveryStore: UnconfirmedTextRecoveryStore = UnconfirmedTextRecoveryStore()
    ) {
        self.stateMachine = stateMachine
        self.recoveryStore = recoveryStore

        stateMachine.onUnverifiableDraftPreview = { [weak self] text in
            guard let self else { return }
            let epoch = self.currentDraftClearEpoch()
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                if text != nil && self.currentDraftClearEpoch() != epoch {
                    return
                }
                self.onDraftPreviewChanged?(text)
            }
        }
        stateMachine.onFinalSettledPreview = { [weak self] committed, _ in
            guard let self else { return }
            let epoch = self.currentDraftClearEpoch()
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                if committed != nil && self.currentDraftClearEpoch() != epoch {
                    return
                }
                self.onDraftSettled?(committed)
            }
        }
        stateMachine.onUnverifiableDraftDispatched = { [weak self] sessionGen, utterance in
            self?.latencyTracker.recordHUDDraftDispatched(sessionGeneration: sessionGen, utterance: utterance)
        }
        stateMachine.onFirstWriteSucceeded = { [weak self] sessionGen, utterance, kind, uptime in
            self?.latencyTracker.recordFirstWriteSucceeded(
                sessionGeneration: sessionGen,
                utterance: utterance,
                kind: kind,
                writeUptime: uptime
            )
        }
        stateMachine.onProtectedOutcome = { [weak self] sessionGen, utterance, outcome, isFinal, textForRecovery in
            guard let self else { return }
            self.latencyTracker.recordWriteFailed(sessionGeneration: sessionGen, utterance: utterance)
            guard isFinal || outcome == .blockedSecureInput else { return }
            switch outcome {
            case .blockedSecureInput:
                // Never cache or retain sensitive/password text in memory or HUD!
                self.bumpDraftClearEpoch()
                DispatchQueue.main.async {
                    self.clearDraftPreview()
                    self.onRecoveryNotice?("Blocked in secure field", false)
                }
            case let .axUnsupported(reason):
                if !textForRecovery.isEmpty {
                    self.recoveryStore.store(text: textForRecovery, utterance: utterance, reason: reason)
                    DispatchQueue.main.async {
                        self.onRecoveryNotice?("Write paused · Copy text", true)
                    }
                } else {
                    DispatchQueue.main.async {
                        self.onRecoveryNotice?("Write paused", false)
                    }
                }
            case let .targetConflict(reason):
                let targetChanged = reason == "focus_changed" || reason == "post_write_focus_changed"
                if !textForRecovery.isEmpty {
                    self.recoveryStore.store(text: textForRecovery, utterance: utterance, reason: reason)
                    DispatchQueue.main.async {
                        self.onRecoveryNotice?(targetChanged ? "Target changed · Copy text" : "Write paused · Copy text", true)
                    }
                } else {
                    DispatchQueue.main.async {
                        self.onRecoveryNotice?(targetChanged ? "Target changed · Write paused" : "Write paused", false)
                    }
                }
            case let .writeUncertain(reason):
                if !textForRecovery.isEmpty {
                    self.recoveryStore.store(text: textForRecovery, utterance: utterance, reason: reason)
                    DispatchQueue.main.async {
                        self.onRecoveryNotice?("Write unverified · Copy text", true)
                    }
                } else {
                    DispatchQueue.main.async {
                        self.onRecoveryNotice?("Write unverified · Paused", false)
                    }
                }
            case .succeeded, .cancelled:
                break
            }
        }

        DaemonManager.shared.onInjectionSessionStarted = { [weak self, weak stateMachine] sessionID, resumedCutoff in
            self?.sessionOpened = true
            self?.pendingTranslationFailureWarnings = 0
            self?.onStartFailure = nil
            self?.clearDraftPreview()
            stateMachine?.onSessionStarted(sessionID, discardBefore: resumedCutoff ?? 0)
            if let gen = stateMachine?.currentSessionGeneration {
                self?.latencyTracker.startSession(generation: gen, sessionID: sessionID)
            }
        }
        DaemonManager.shared.finishInjectionSession = { [weak self, weak stateMachine] sessionID, completion in
            self?.sessionOpened = false
            self?.pendingTranslationFailureWarnings = 0
            self?.clearDraftPreview()
            guard let stateMachine else {
                self?.latencyTracker.finishSession(sessionID: sessionID)
                completion()
                return
            }
            stateMachine.onSessionStopped(sessionID) { [weak self] in
                self?.latencyTracker.finishSession(sessionID: sessionID)
                completion()
            }
        }
        DaemonManager.shared.cancelInjection = { [weak self, weak stateMachine] in
            self?.pendingTranslationFailureWarnings = 0
            self?.clearDraftPreview()
            self?.recoveryStore.clear(reason: "session_cancelled")
            if let sessionID = stateMachine?.onUserInputInterrupted() {
                self?.latencyTracker.recordUserInterrupted(sessionID: sessionID)
                stateMachine?.onSessionStopped(sessionID) { [weak self] in
                    self?.latencyTracker.finishSession(sessionID: sessionID)
                }
            }
        }
        DaemonManager.shared.onSessionFailure = { [weak self] message in
            guard let self else { return }
            self.pendingTranslationFailureWarnings = 0
            self.clearDraftPreview()
            AppLogger.log("live_dictation_failed \(message)", level: "ERROR")
            let onFailure = self.onStartFailure
            self.onStartFailure = nil
            if self.sessionOpened {
                self.sessionOpened = false
                self.onRecoveryNotice?("Dictation interrupted · Check last sentence", false)
            }
            onFailure?(message)
        }
        DaemonManager.shared.eventHandler = { [weak self] event in
            self?.handle(event)
        }
    }

    var isActive: Bool { DaemonManager.shared.state == .listening }

    func start(sessionContext: String? = nil, onFailure: @escaping (String) -> Void) {
        onStartFailure = onFailure
        DaemonManager.shared.startSession(sessionContext: sessionContext)
    }

    func stop() {
        onStartFailure = nil
        clearDraftPreview()
        DaemonManager.shared.stopSession()
        AppLogger.log("live_dictation_stop_requested")
    }

    func notifyUserInputInterrupted() {
        // Called from the event tap: cancel queued/in-flight writes before main-thread IPC.
        let timestamp = Date().timeIntervalSince1970
        guard let sessionID = stateMachine.onUserInputInterrupted(at: timestamp) else { return }
        bumpDraftClearEpoch()
        latencyTracker.recordUserInterrupted(sessionID: sessionID)
        DispatchQueue.main.async { [weak self] in
            self?.clearDraftPreview()
            DaemonManager.shared.discardCurrentUtterance(sessionID: sessionID, before: timestamp)
        }
    }

    private func currentDraftClearEpoch() -> UInt64 {
        draftEpochLock.lock()
        defer { draftEpochLock.unlock() }
        return draftClearEpoch
    }

    private func bumpDraftClearEpoch() {
        draftEpochLock.lock()
        draftClearEpoch &+= 1
        draftEpochLock.unlock()
    }

    private func clearDraftPreview() {
        bumpDraftClearEpoch()
        onDraftPreviewChanged?(nil)
    }

    private func scheduleTranslationFailureNotice(for cleanup: FilteredDraftCleanupOutcome) {
        DispatchQueue.main.async { [weak self] in
            self?.presentTranslationFailureNotice(for: cleanup)
        }
    }

    private func presentTranslationFailureNotice(for cleanup: FilteredDraftCleanupOutcome) {
        precondition(Thread.isMainThread)
        switch cleanup {
        case .noDraft, .draftRemoved:
            onRecoveryNotice?("Translation failed · Nothing inserted", false)
        case let .draftRetained(outcome):
            if outcome != .blockedSecureInput {
                onRecoveryNotice?("Translation failed · Check previous draft", false)
            }
        case .cancelled:
            break
        }
    }

    private func handle(_ event: DaemonEvent) {
        let sessGen = stateMachine.currentSessionGeneration
        switch event.type {
        case "partial":
            if let text = event.text, !text.isEmpty, let utterance = event.utterance {
                // Stage in HUD whenever either side requires translation OR the route cannot be
                // confirmed to match the user's current language selection (so late pre-switch
                // partials with translation_active=false never type source text into the editor).
                let localCrossLanguage = ConfigManager.shared.isCrossLanguageOutput
                let daemonCrossLanguage = (event.translationActive == true)
                let outputLangMismatch: Bool = {
                    guard let eventOut = event.outputLanguage, !eventOut.isEmpty else { return false }
                    return eventOut.caseInsensitiveCompare(ConfigManager.shared.outputLanguage) != .orderedSame
                }()
                let inputLangMismatch: Bool = {
                    guard let eventIn = event.inputLanguage, !eventIn.isEmpty else { return false }
                    return eventIn.caseInsensitiveCompare(ConfigManager.shared.language) != .orderedSame
                }()
                let stageInHUD = localCrossLanguage
                    || daemonCrossLanguage
                    || outputLangMismatch
                    || inputLangMismatch
                    || DaemonManager.shared.isLanguageRouteUnconfirmed
                latencyTracker.recordReceived(
                    sessionGeneration: sessGen,
                    utterance: utterance,
                    kind: "partial",
                    translationActive: stageInHUD,
                    daemonEmittedAt: event.emittedAt
                )
                if stageInHUD {
                    stateMachine.noteObservedUtterance(utterance, preview: text,
                        translating: localCrossLanguage && (event.translationActive ?? true))
                } else {
                    // Do NOT clear HUD draft preview here: non-AX targets (e.g., Electron/WebView)
                    // stage partials inside the HUD from `stateMachine.onPartial`; clearing here on
                    // every partial would collapse & re-expand the HUD every 0.5s (strobing).
                    stateMachine.onPartial(text, utterance: utterance)
                }
            }
        case "final":
            if let text = event.text, !text.isEmpty, let utterance = event.utterance {
                // Guard against a stale final whose produced output_language disagrees with
                // the user's newly selected output language during a mid-sentence hot-switch.
                if let eventOutLang = event.outputLanguage,
                   !eventOutLang.isEmpty,
                   eventOutLang.caseInsensitiveCompare(ConfigManager.shared.outputLanguage) != .orderedSame
                {
                    AppLogger.log(
                        "dropped_mismatched_final u=\(utterance.utteranceID) event_out=\(eventOutLang) expected_out=\(ConfigManager.shared.outputLanguage)",
                        level: "WARN"
                    )
                    clearDraftPreview()
                    latencyTracker.recordFiltered(sessionGeneration: sessGen, utterance: utterance)
                    stateMachine.onFiltered(utterance: utterance) { [weak self] cleanup in
                        self?.scheduleTranslationFailureNotice(for: cleanup)
                    }
                    break
                }
                let isTranslate = event.translationActive ?? ConfigManager.shared.isCrossLanguageOutput
                latencyTracker.recordReceived(
                    sessionGeneration: sessGen,
                    utterance: utterance,
                    kind: "final",
                    translationActive: isTranslate,
                    daemonEmittedAt: event.emittedAt
                )
                stateMachine.onFinal(text, utterance: utterance, speechEndedAt: event.speechEndedAt,
                                     translating: isTranslate && ConfigManager.shared.isCrossLanguageOutput)
            } else {
                clearDraftPreview()
            }
        case "filtered":
            clearDraftPreview()
            let filterReason = event.raw["reason"] as? String
            if filterReason == "audio_loss" {
                onRecoveryNotice?("Audio gap · Please repeat the sentence", false)
            }
            if let utterance = event.utterance {
                latencyTracker.recordFiltered(sessionGeneration: sessGen, utterance: utterance)
                if filterReason == "translation_failed" {
                    pendingTranslationFailureWarnings += 1
                    stateMachine.onFiltered(utterance: utterance) { [weak self] cleanup in
                        self?.scheduleTranslationFailureNotice(for: cleanup)
                    }
                } else {
                    stateMachine.onFiltered(utterance: utterance)
                }
            }
        case "warning":
            AppLogger.log("daemon_warning \(event.message ?? "?")", level: "WARN")
            switch event.code {
            case "mic_silent", "mic_switching": onRecoveryNotice?("Reconnecting mic · Check last words", false)
            case "mic_recovered": onRecoveryNotice?("Mic signal restored", false)
            case "audio_loss": onRecoveryNotice?("Audio gap · Please repeat the sentence", false)
            case "unconfirmed_segment": onRecoveryNotice?("Check last segment · Speech unclear", false)
            case "translation_failed":
                if pendingTranslationFailureWarnings > 0 {
                    pendingTranslationFailureWarnings -= 1
                } else if stateMachine.hasPendingEditorDraft {
                    onRecoveryNotice?("Translation failed · Check previous draft", false)
                } else {
                    onRecoveryNotice?("Translation failed · Nothing inserted", false)
                }
            default: break
            }
        case "error":
            AppLogger.log("daemon_error \(event.message ?? "?")", level: "ERROR")
        default:
            break
        }
    }
}
