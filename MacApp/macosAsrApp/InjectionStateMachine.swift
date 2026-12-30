import Foundation

struct DictationUtterance: Equatable {
    let sessionID: String
    let utteranceID: Int
    let startedAt: TimeInterval
}

/// Ephemeral in-memory buffer holding at most ONE most-recent unconfirmed normal-dictation sentence
/// for manual copy recovery. Never writes to disk, never logs content, never caches secure-field text,
/// and touches the system clipboard ONLY when the user explicitly requests copy.
final class UnconfirmedTextRecoveryStore {
    struct Entry: Equatable {
        let text: String
        let utterance: DictationUtterance
        let reason: String
        let createdAt: Date
        let expiresAt: Date
    }

    private let lock = NSLock()
    private let ttlSeconds: TimeInterval
    private let nowProvider: () -> Date
    private var entry: Entry?
    private var expiryWorkItem: DispatchWorkItem?
    var onChange: ((Bool) -> Void)?

    init(ttlSeconds: TimeInterval = 60.0, nowProvider: @escaping () -> Date = { Date() }) {
        self.ttlSeconds = max(1.0, ttlSeconds)
        self.nowProvider = nowProvider
    }

    var hasRecoverableText: Bool {
        currentEntry() != nil
    }

    func currentEntry() -> Entry? {
        lock.lock()
        guard let existing = entry else {
            lock.unlock()
            return nil
        }
        if nowProvider() >= existing.expiresAt {
            entry = nil
            expiryWorkItem?.cancel()
            expiryWorkItem = nil
            let listener = onChange
            lock.unlock()
            AppLogger.log("recovery_text_cleared reason=expired")
            listener?(false)
            return nil
        }
        lock.unlock()
        return existing
    }

    func store(text: String, utterance: DictationUtterance, reason: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let now = nowProvider()
        let next = Entry(
            text: trimmed,
            utterance: utterance,
            reason: reason,
            createdAt: now,
            expiresAt: now.addingTimeInterval(ttlSeconds)
        )

        lock.lock()
        entry = next
        expiryWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.clearIfExpired()
        }
        expiryWorkItem = work
        let delay = ttlSeconds
        let listener = onChange
        lock.unlock()

        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
        AppLogger.log("recovery_text_cached u=\(utterance.utteranceID) len=\(trimmed.count) reason=\(reason)")
        listener?(true)
    }

    /// Copies the cached sentence to the clipboard ONLY on explicit user action, then clears memory.
    @discardableResult
    func copyToClipboard(using writeClipboard: (String) -> Void) -> Bool {
        lock.lock()
        guard let existing = entry else {
            lock.unlock()
            return false
        }
        if nowProvider() >= existing.expiresAt {
            entry = nil
            expiryWorkItem?.cancel()
            expiryWorkItem = nil
            let listener = onChange
            lock.unlock()
            listener?(false)
            return false
        }
        let text = existing.text
        let uid = existing.utterance.utteranceID
        entry = nil
        expiryWorkItem?.cancel()
        expiryWorkItem = nil
        let listener = onChange
        lock.unlock()

        writeClipboard(text)
        AppLogger.log("recovery_text_copied u=\(uid) len=\(text.count)")
        listener?(false)
        return true
    }

    func clear(reason: String) {
        lock.lock()
        let hadEntry = entry != nil
        entry = nil
        expiryWorkItem?.cancel()
        expiryWorkItem = nil
        let listener = onChange
        lock.unlock()

        if hadEntry {
            AppLogger.log("recovery_text_cleared reason=\(reason)")
            listener?(false)
        }
    }

    func clearIfExpired() {
        lock.lock()
        guard let existing = entry, nowProvider() >= existing.expiresAt else {
            lock.unlock()
            return
        }
        entry = nil
        expiryWorkItem?.cancel()
        expiryWorkItem = nil
        let listener = onChange
        lock.unlock()

        AppLogger.log("recovery_text_cleared reason=expired")
        listener?(false)
    }
}

/// Result of cleaning up any already-written editor draft when an utterance is filtered/rejected.
enum FilteredDraftCleanupOutcome: Equatable {
    case noDraft
    case draftRemoved
    case draftRetained(TextInjectionOutcome)
    case cancelled
}

/// Prefix-diff injection, scoped to the sentence, listening session, and bound target control.
final class InjectionStateMachine {
    private let injector: TextInjecting
    private let injectionQueue = DispatchQueue(label: "com.macosasr.injection")
    private let queueKey = DispatchSpecificKey<Void>()
    private let stateLock = NSLock()
    private var sessionID: String?
    private var generation: UInt64 = 0
    private var sessionGeneration: UInt64 = 0
    private var latestUtteranceID = 0
    private var settledThroughID = 0
    private var discardedThroughID = 0
    private var lastUserInputAt: TimeInterval = 0
    private var hasPendingDraftFlag = false
    private var translationMode = false
    private var focusEpoch: UInt64 = 0
    private var focusReadyAt: TimeInterval = 0

    // Only injectionQueue accesses pending text, per-utterance target binding, and conflict locks.
    // Cancellation never waits for that queue.
    private var pendingText = ""
    private var pendingUtterance: DictationUtterance?
    private var boundUtterance: DictationUtterance?
    private var boundTarget: InjectionTargetToken?
    private var compatibility = TextInputCompatibility()
    private var canRecheckAX = false
    private var stagedInHUDUtterance: DictationUtterance?
    private var dirtyEditorDraftUtterance: DictationUtterance?
    private var blockedWrite: (utterance: DictationUtterance, outcome: TextInjectionOutcome)?
    private var blockedSecureUtterance: DictationUtterance?
    private var firstWriteRecordedUtterance: DictationUtterance?
    private var lastCommittedChar: Character?
    private var lastCommittedToken: UInt64?
    private var lastCommittedTarget: InjectionTargetToken?
    private var lastCommittedFocus: UInt64?

    /// Invoked when an unverifiable target (e.g., Electron/WebView without AX text verification)
    /// stages live partials in the HUD instead of typing tentative text that cannot be safely deleted.
    var onUnverifiableDraftPreview: ((String?) -> Void)?

    /// Invoked on `injectionQueue` once a `final` utterance finishes its write attempt:
    /// passes `(committedText, wasHUDStaged)` when written, or `(nil, wasHUDStaged)` if blocked/cancelled.
    /// When set, `onFinal` suppresses the intermediate `onUnverifiableDraftPreview?(nil)` clear so the HUD
    /// transitions smoothly in-place from live draft to dimmed settled text with zero 1-frame flicker.
    var onFinalSettledPreview: ((String?, Bool) -> Void)?

    /// Invoked when a non-AX partial is staged into the HUD so latency tracking records `hud_drafts`.
    var onUnverifiableDraftDispatched: ((UInt64, DictationUtterance) -> Void)?

    /// Invoked once per `(sessionGeneration, sessionID, utteranceID)` on the first successful non-empty write.
    var onFirstWriteSucceeded: ((UInt64, DictationUtterance, String, TimeInterval) -> Void)?

    /// Invoked when an injection encounters a conflict, uncertain write, or secure-input block.
    /// `(sessionGeneration, utterance, outcome, isFinal, textForRecovery)`
    var onProtectedOutcome: ((UInt64, DictationUtterance, TextInjectionOutcome, Bool, String) -> Void)?

    /// Synchronous test helper. Production UI code must use hasPendingEditorDraft
    /// because the injection queue may be waiting for a main-thread AppKit transaction.
    var pendingLen: Int {
        if DispatchQueue.getSpecific(key: queueKey) != nil {
            return pendingText.count
        }
        return injectionQueue.sync { pendingText.count }
    }

    var currentSessionGeneration: UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        return sessionGeneration
    }

    /// Lock-only snapshot indicating whether the editor currently has an uncommitted live draft.
    var hasPendingEditorDraft: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return hasPendingDraftFlag
    }

    init(injector: TextInjecting) {
        self.injector = injector
        injectionQueue.setSpecific(key: queueKey, value: ())
    }

    /// Lightweight read-only probe used right before session start so the HUD can open directly
    /// in its fixed 2-line draft frame for non-AX targets (Electron/WebView/Terminal) or apps
    /// previously deferred by compatibility checks, without flashing from compact to expanded.
    /// Never blocks on `injectionQueue` from the main thread (keeps main -> stateLock strictly acyclic).
    func prefersHUDDraftForCurrentTarget() -> Bool {
        let probe = injector.probeTarget()
        guard case let .ready(token) = probe else { return false }
        if !token.supportsVerifiedAX { return true }
        return compatibilityPreviewReason(for: token) != nil
    }

    private func compatibilityPreviewReason(for target: InjectionTargetToken) -> String? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return compatibility.previewReason(for: target)
    }

    private func deferLiveWrites(for target: InjectionTargetToken) {
        stateLock.lock()
        compatibility.deferLiveWrites(for: target)
        stateLock.unlock()
    }

    func onSessionStarted(_ sessionID: String, discardBefore: TimeInterval = 0) {
        stateLock.lock()
        generation &+= 1
        sessionGeneration &+= 1
        let epoch = generation
        self.sessionID = sessionID
        latestUtteranceID = 0
        settledThroughID = 0
        discardedThroughID = 0
        lastUserInputAt = discardBefore
        focusReadyAt = 0
        stateLock.unlock()
        runOnInjectionQueue {
            self.stateLock.lock()
            let current = self.sessionID == sessionID && self.generation == epoch
            self.stateLock.unlock()
            guard current else { return }
            self.clearPending()
            self.clearUtteranceBinding()
            self.clearLastCommitted()
        }
    }

    func onPartial(_ text: String, utterance: DictationUtterance) {
        guard let (token, sessGen) = captureToken(for: utterance) else { return }
        runOnInjectionQueue {
            self.applyPartial(text, utterance: utterance, token: token, sessionGeneration: sessGen)
        }
    }

    /// Tracks an utterance whose live partial is staged outside the target text box (e.g., cross-language HUD preview)
    /// so user-input interrupts still invalidate it by utterance ID as well as timestamp.
    func noteObservedUtterance(_ utterance: DictationUtterance, preview: String? = nil, translating: Bool = false) {
        guard let (token, sessGen) = captureToken(for: utterance) else { return }
        runOnInjectionQueue {
            self.applyPartial(preview ?? "", utterance: utterance, token: token,
                              sessionGeneration: sessGen, previewOnly: true, translating: translating)
        }
    }

    func onFinal(_ text: String, utterance: DictationUtterance, speechEndedAt: TimeInterval? = nil, translating: Bool = false) {
        guard let (token, sessGen) = captureToken(for: utterance, settles: true) else { return }
        runOnInjectionQueue {
            let wasHUDStaged = (self.stagedInHUDUtterance == utterance)
            if wasHUDStaged {
                self.stagedInHUDUtterance = nil
                if self.onFinalSettledPreview == nil {
                    self.onUnverifiableDraftPreview?(nil)
                }
            }
            guard let committed = self.applyText(
                text,
                utterance: utterance,
                token: token,
                sessionGeneration: sessGen,
                isFinal: true, translating: translating
            ) else {
                self.onFinalSettledPreview?(nil, wasHUDStaged)
                return
            }
            // A partial may already have been written. Measure the successful final
            // settlement independently, including a no-op when the draft matches.
            let completedAt = Date().timeIntervalSince1970
            var latency = ""
            if let end = speechEndedAt, end >= utterance.startedAt, end <= completedAt {
                latency = String(format: " speech_end_to_write_ms=%.1f", (completedAt - end) * 1000)
            }
            self.onFinalSettledPreview?(committed, wasHUDStaged)
            if let last = committed.last {
                self.lastCommittedChar = last
                self.lastCommittedToken = token
                self.lastCommittedTarget = self.boundTarget
            }
            self.clearPending()
            self.clearUtteranceBinding(for: utterance)
            AppLogger.log("final u=\(utterance.utteranceID) len=\(text.count)\(latency)")
        }
    }

    func onFiltered(utterance: DictationUtterance, completion: ((FilteredDraftCleanupOutcome) -> Void)? = nil) {
        guard let (token, sessGen) = captureToken(for: utterance, settles: true) else {
            completion?(.cancelled)
            return
        }
        runOnInjectionQueue {
            guard self.isCurrent(utterance, token: token) else {
                completion?(.cancelled)
                return
            }
            // HUD preview state and written editor draft are tracked independently:
            // switching to HUD preview mid-utterance does NOT erase an earlier live draft in the editor.
            if self.stagedInHUDUtterance == utterance {
                self.stagedInHUDUtterance = nil
                self.onUnverifiableDraftPreview?(nil)
            }
            // Check prior write exceptions FIRST: when an earlier partial failed/conflicted after writing
            // (or during an uncertain write), clearPending() cleared pendingText to forbid blind deletion,
            // while preserving blockedSecureUtterance / blockedWrite / dirtyEditorDraftUtterance.
            if self.blockedSecureUtterance == utterance {
                self.clearPending()
                self.clearUtteranceBinding(for: utterance)
                completion?(.draftRetained(.blockedSecureInput))
                return
            }
            if let blocked = self.blockedWrite, blocked.utterance == utterance {
                let hadDraft = (self.dirtyEditorDraftUtterance == utterance)
                    || (self.pendingUtterance == utterance && !self.pendingText.isEmpty)
                self.clearPending()
                self.clearUtteranceBinding(for: utterance)
                completion?(hadDraft ? .draftRetained(blocked.outcome) : .noDraft)
                return
            }
            guard self.pendingUtterance == utterance, !self.pendingText.isEmpty else {
                let hadUncertainDraft = (self.dirtyEditorDraftUtterance == utterance)
                self.clearPending()
                self.clearUtteranceBinding(for: utterance)
                completion?(
                    hadUncertainDraft
                        ? .draftRetained(.writeUncertain(reason: "unconfirmed_prior_draft"))
                        : .noDraft
                )
                return
            }
            let toRemove = self.pendingText
            let target = (self.boundUtterance == utterance) ? self.boundTarget : nil
            let outcome = self.injector.removeDraftChecked(removedSuffix: toRemove, target: target) {
                self.isCurrent(utterance, token: token)
            }
            let cleanupOutcome: FilteredDraftCleanupOutcome
            switch outcome {
            case .succeeded:
                cleanupOutcome = .draftRemoved
            case .cancelled:
                cleanupOutcome = .cancelled
            default:
                if case let .writeUncertain(reason) = outcome, reason.hasPrefix("post_write_"), let target {
                    self.deferLiveWrites(for: target)
                }
                AppLogger.log("filtered_delete_skipped u=\(utterance.utteranceID) outcome=\(outcome)", level: "WARN")
                if outcome == .blockedSecureInput {
                    self.onProtectedOutcome?(sessGen, utterance, outcome, false, "")
                }
                cleanupOutcome = .draftRetained(outcome)
            }
            self.clearPending()
            self.clearUtteranceBinding(for: utterance)
            completion?(cleanupOutcome)
        }
    }

    func onSessionStopped(_ stoppedSessionID: String? = nil, completion: (() -> Void)? = nil) {
        // Capture the session incarnation now: a reconnect can reuse the same daemon ID.
        // User clicks cancel writes without changing this session incarnation.
        stateLock.lock()
        let expectedSessionID = stoppedSessionID ?? sessionID
        let expectedSessionGeneration = sessionGeneration
        stateLock.unlock()
        // Preserve earlier final/flush tasks, including their cancellation by a user click.
        runOnInjectionQueue {
            // Always release the lifecycle barrier, even for an already-retired ID.
            defer { completion?() }
            self.stateLock.lock()
            guard let expectedSessionID, self.sessionID == expectedSessionID,
                  self.sessionGeneration == expectedSessionGeneration
            else {
                self.stateLock.unlock()
                return
            }
            self.generation &+= 1
            self.sessionID = nil
            self.stateLock.unlock()
            if self.stagedInHUDUtterance != nil {
                self.stagedInHUDUtterance = nil
                self.onUnverifiableDraftPreview?(nil)
            }
            self.clearPending()
            self.clearUtteranceBinding()
            self.clearLastCommitted()
        }
    }

    @discardableResult
    func onUserInputInterrupted(at timestamp: TimeInterval = Date().timeIntervalSince1970) -> String? {
        stateLock.lock()
        guard let interruptedSessionID = sessionID else {
            stateLock.unlock()
            return nil
        }
        generation &+= 1
        focusReadyAt = 0
        let epoch = generation
        discardedThroughID = max(discardedThroughID, latestUtteranceID)
        lastUserInputAt = max(lastUserInputAt, timestamp)
        let discardedID = discardedThroughID
        let cutoff = lastUserInputAt
        stateLock.unlock()
        runOnInjectionQueue {
            self.applyUserInputInterrupted(
                sessionID: interruptedSessionID,
                through: discardedID,
                before: cutoff,
                epoch: epoch
            )
        }
        return interruptedSessionID
    }

    // The event tap never waits for AX. A click/switch can move a HUD-only
    // translation, but must not transplant an editor draft or a partial write.
    func setTranslationMode(_ enabled: Bool) {
        stateLock.lock()
        defer { stateLock.unlock() }
        translationMode = enabled
        if !enabled { focusReadyAt = 0 }
    }

    func beginFocusNavigation() -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard translationMode, sessionID != nil, !hasPendingDraftFlag else { return false }
        focusEpoch &+= 1
        focusReadyAt = .infinity
        return true
    }

    func endFocusNavigation() {
        stateLock.lock()
        defer { stateLock.unlock() }
        if focusReadyAt == .infinity {
            focusReadyAt = ProcessInfo.processInfo.systemUptime + 0.075
        }
    }

    private func focusSnapshot() -> (epoch: UInt64, readyAt: TimeInterval) {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (focusEpoch, focusReadyAt)
    }

    // Poll only before the first write. Two matching samples on a changed
    // control allow web editors to finish activation without replaying text.
    private func translationTarget(original: InjectionTargetToken?, shouldContinue: () -> Bool)
        -> (TargetProbeResult, UInt64)
    {
        let deadline = ProcessInfo.processInfo.systemUptime + 0.8
        var previous: InjectionTargetToken?
        var previousEpoch: UInt64?
        repeat {
            let focus = focusSnapshot()
            guard shouldContinue() else { break }
            if ProcessInfo.processInfo.systemUptime >= focus.readyAt {
                switch injector.probeTarget() {
                case .blockedSecureInput: return (.blockedSecureInput, focus.epoch)
                case let .ready(candidate) where candidate.acceptsText:
                    let unchanged = original?.matches(candidate) == true && lastCommittedFocus == focus.epoch
                    if unchanged || (previousEpoch == focus.epoch && previous?.matches(candidate) == true) {
                        if focusSnapshot().epoch == focus.epoch {
                            return (.ready(candidate), focus.epoch)
                        }
                    }
                    previous = candidate
                    previousEpoch = focus.epoch
                default: previous = nil
                }
            }
            Thread.sleep(forTimeInterval: 0.025)
        } while ProcessInfo.processInfo.systemUptime < deadline
        return (.unavailable(reason: "no_stable_text_focus"), focusSnapshot().epoch)
    }

    private func runOnInjectionQueue(_ work: @escaping () -> Void) {
        injectionQueue.async(execute: work)
    }

    private func captureToken(for utterance: DictationUtterance, settles: Bool = false) -> (UInt64, UInt64)? {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard sessionID == utterance.sessionID,
              utterance.utteranceID > settledThroughID,
              utterance.startedAt.isFinite, utterance.startedAt > 0
        else { return nil }
        latestUtteranceID = max(latestUtteranceID, utterance.utteranceID)
        guard utterance.utteranceID > discardedThroughID, utterance.startedAt > lastUserInputAt else { return nil }
        // Daemon IDs increase monotonically. Only reject newly arriving events,
        // never invalidate earlier partials still draining on the injection queue.
        if settles { settledThroughID = utterance.utteranceID }
        return (generation, sessionGeneration)
    }

    private func isCurrent(_ utterance: DictationUtterance, token: UInt64, expectedFocus: UInt64? = nil) -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        if let expectedFocus, focusEpoch != expectedFocus { return false }
        return sessionID == utterance.sessionID && generation == token
            && utterance.utteranceID > discardedThroughID && utterance.startedAt > lastUserInputAt
    }

    private func applyPartial(_ text: String, utterance: DictationUtterance, token: UInt64,
                              sessionGeneration: UInt64, previewOnly: Bool = false, translating: Bool = false) {
        guard isCurrent(utterance, token: token) else { return }
        if blockedSecureUtterance == utterance || blockedWrite?.utterance == utterance {
            return
        }
        let newlyBound = (boundUtterance != utterance)
        if newlyBound {
            let probe = prepareBindingIfNeeded(for: utterance)
            if case .blockedSecureInput = probe {
                blockedSecureUtterance = utterance
                clearPending()
                AppLogger.log("injection_blocked_secure u=\(utterance.utteranceID)", level: "WARN")
                onProtectedOutcome?(sessionGeneration, utterance, .blockedSecureInput, false, "")
                return
            }
        }
        // A newly focused web editor can expose its AX text interface a little
        // later. Recheck only once, before any write, for the very same element.
        if !newlyBound, (stagedInHUDUtterance == utterance || previewOnly), let original = boundTarget {
            let mayPromote = canRecheckAX && !previewOnly
            canRecheckAX = false
            switch injector.probeTarget() {
            case let .ready(current) where !original.matches(current):
                // A translated preview never types source text. Keep the first
                // identity for diagnostics and choose the destination at final.
                if translating && dirtyEditorDraftUtterance != utterance && pendingText.isEmpty { break }
                blockedWrite = (utterance, .targetConflict(reason: "focus_changed"))
                stagedInHUDUtterance = nil
                onUnverifiableDraftPreview?(nil)
                return
            case let .ready(current) where mayPromote && current.supportsVerifiedAX:
                boundTarget = current
                AppLogger.log("injection_ax_ready u=\(utterance.utteranceID)")
            case .blockedSecureInput:
                blockedSecureUtterance = utterance
                stagedInHUDUtterance = nil
                onUnverifiableDraftPreview?(nil)
                onProtectedOutcome?(sessionGeneration, utterance, .blockedSecureInput, false, "")
                return
            case .unavailable:
                onUnverifiableDraftPreview?(nil)
                return
            default: break
            }
        }
        // Unverifiable non-AX target (Electron / WebView / Terminal):
        // Preview live partials in the HUD and commit cleanly once on `final` with zero blind backspaces.
        guard isCurrent(utterance, token: token), let target = boundTarget else { return }
        if previewOnly || !target.supportsVerifiedAX {
            stagedInHUDUtterance = utterance
            guard !text.isEmpty else { return }
            onUnverifiableDraftPreview?(text)
            onUnverifiableDraftDispatched?(sessionGeneration, utterance)
            return
        }
        if stagedInHUDUtterance != nil {
            stagedInHUDUtterance = nil
            onUnverifiableDraftPreview?(nil)
        }
        _ = applyText(text, utterance: utterance, token: token, sessionGeneration: sessionGeneration, isFinal: false)
    }

    @discardableResult
    private func applyText(
        _ text: String,
        utterance: DictationUtterance,
        token: UInt64,
        sessionGeneration: UInt64,
        isFinal: Bool,
        translating: Bool = false
    ) -> String? {
        guard isCurrent(utterance, token: token) else { return nil }
        if blockedSecureUtterance == utterance {
            clearPending()
            if isFinal { clearUtteranceBinding(for: utterance) }
            return nil
        }
        if let blocked = blockedWrite, blocked.utterance == utterance {
            // Utterance already conflicted or had an uncertain write: NEVER write/duplicate into editor!
            // If `final` arrives with complete normal text, update the in-memory recovery store.
            if isFinal && !text.isEmpty {
                if case .blockedSecureInput = injector.probeTarget() {
                    onProtectedOutcome?(sessionGeneration, utterance, .blockedSecureInput, true, "")
                } else if isCurrent(utterance, token: token) {
                    onProtectedOutcome?(sessionGeneration, utterance, blocked.outcome, true, text)
                }
                clearUtteranceBinding(for: utterance)
            }
            clearPending()
            return nil
        }

        if pendingUtterance != utterance { clearPending() }
        var writeFocus = focusSnapshot().epoch
        let mayFollow = isFinal && translating && pendingText.isEmpty
            && dirtyEditorDraftUtterance != utterance && firstWriteRecordedUtterance != utterance
        if mayFollow && (boundUtterance != utterance || boundTarget != nil) {
            let original = boundUtterance == utterance ? boundTarget : nil
            let (probe, epoch) = translationTarget(original: original) { self.isCurrent(utterance, token: token) }
            guard isCurrent(utterance, token: token) else { return nil }
            writeFocus = epoch
            switch probe {
            case .blockedSecureInput:
                AppLogger.log("injection_blocked_secure u=\(utterance.utteranceID)", level: "WARN")
                onProtectedOutcome?(sessionGeneration, utterance, .blockedSecureInput, true, "")
                clearUtteranceBinding(for: utterance)
                return nil
            case let .unavailable(reason):
                // Never cache a sentence from an unidentified or secure source.
                var recovery = ""
                if original != nil, case .ready = injector.probeTarget() { recovery = text }
                AppLogger.log("injection_target_conflict u=\(utterance.utteranceID) reason=\(reason)", level: "WARN")
                onProtectedOutcome?(sessionGeneration, utterance, .targetConflict(reason: reason), true, recovery)
                clearUtteranceBinding(for: utterance)
                return nil
            case let .ready(current):
                let change = original.map { $0.matches(current) ? "same" : ($0.appPID == current.appPID ? "field" : "app") } ?? "initial"
                boundUtterance = utterance
                let preferKeys = !current.isInProcess && (
                    compatibilityPreviewReason(for: current) != nil
                        || (current.supportsVerifiedAX && current.isWebEditor)
                )
                var destination = preferKeys ? current.withVerifiedAX(false) : current
                destination.postToBoundApp = !current.isInProcess
                boundTarget = destination
                if change == "app" || change == "field" {
                    AppLogger.log("translation_retarget u=\(utterance.utteranceID) change=\(change) from=\(original?.diagnosticApp ?? "unknown") to=\(current.diagnosticApp)")
                }
            }
        } else if boundUtterance != utterance {
            let probe = prepareBindingIfNeeded(for: utterance)
            if case .blockedSecureInput = probe {
                blockedSecureUtterance = utterance
                clearPending()
                AppLogger.log("injection_blocked_secure u=\(utterance.utteranceID)", level: "WARN")
                onProtectedOutcome?(sessionGeneration, utterance, .blockedSecureInput, isFinal, "")
                return nil
            }
        }

        // A later successful probe cannot establish where this utterance began.
        // Do not inject or retain text from an unidentified (possibly secure) field.
        guard let target = boundTarget else {
            if isFinal {
                AppLogger.log("injection_target_conflict u=\(utterance.utteranceID) reason=no_initial_target", level: "WARN")
                onProtectedOutcome?(sessionGeneration, utterance, .targetConflict(reason: "no_initial_target"), true, "")
                clearUtteranceBinding(for: utterance)
            }
            return nil
        }
        let sameEditor = lastCommittedFocus == writeFocus && lastCommittedTarget?.matches(target) == true
        let prevChar = (lastCommittedToken == token && sameEditor) ? lastCommittedChar : nil
        let decorated = Self.decorateForInterSentenceSpacing(text, after: prevChar)
        let (removedSuffix, suffix) = diff(old: pendingText, new: decorated)
        let shouldContinue = { [writeFocus] in
            self.isCurrent(utterance, token: token, expectedFocus: writeFocus)
        }
        var outcome = injector.replaceSuffixChecked(
            removedSuffix: removedSuffix,
            insertText: suffix,
            target: target,
            shouldContinue: shouldContinue
        )

        // Confirmed-unwritten AX unsupported fallback:
        // - During partial with no prior writes: downgrade target to HUD-staged mode (zero editor writes, zero blind deletes).
        // - During final with pure forward insert (`removedSuffix.isEmpty`): allow single clean CGEvent commit on stable non-secure target.
        if case .axUnsupported = outcome, removedSuffix.isEmpty, pendingText.isEmpty, !target.isInProcess {
            deferLiveWrites(for: target)
            canRecheckAX = false
            boundTarget = target.withVerifiedAX(false)
            if !isFinal {
                stagedInHUDUtterance = utterance
                onUnverifiableDraftPreview?(text)
                onUnverifiableDraftDispatched?(sessionGeneration, utterance)
                return nil
            }
            let downgradedTarget = (boundUtterance == utterance) ? boundTarget : nil
            outcome = injector.replaceSuffixChecked(
                removedSuffix: "",
                insertText: suffix,
                target: downgradedTarget,
                shouldContinue: shouldContinue
            )
        }

        // A new click can interrupt readback or a multi-chunk send. There may
        // already be visible text. Never replay it into the new destination.
        if mayFollow, outcome == .cancelled, focusSnapshot().epoch != writeFocus,
           isCurrent(utterance, token: token), case .ready = injector.probeTarget() {
            outcome = .writeUncertain(reason: "focus_navigation_during_write")
        }
        if isFinal {
            let route: String
            if target.isInProcess {
                route = "appkit"
            } else {
                route = (boundTarget?.supportsVerifiedAX == true) ? "ax" : "cg"
            }
            let result: String
            switch outcome {
            case .succeeded:
                result = removedSuffix.isEmpty && suffix.isEmpty ? "unchanged" : (route == "cg" ? "posted" : "verified")
            case .cancelled: result = "cancelled"
            case .blockedSecureInput: result = "secure"
            case let .targetConflict(reason), let .writeUncertain(reason), let .axUnsupported(reason): result = reason
            }
            AppLogger.log("injection_final sid=\(utterance.sessionID) u=\(utterance.utteranceID) app=\(target.diagnosticApp) route=\(route) result=\(result)")
        }
        switch outcome {
        case .succeeded:
            if isFinal { lastCommittedFocus = writeFocus }
            pendingText = decorated
            pendingUtterance = utterance
            if !decorated.isEmpty {
                dirtyEditorDraftUtterance = utterance
            }
            refreshHasPendingDraftFlag()
            if !decorated.isEmpty && firstWriteRecordedUtterance != utterance {
                firstWriteRecordedUtterance = utterance
                let kind = isFinal ? "final" : "partial"
                onFirstWriteSucceeded?(sessionGeneration, utterance, kind, ProcessInfo.processInfo.systemUptime)
            }
            return decorated

        case .cancelled:
            clearPending()
            return nil

        case .blockedSecureInput:
            blockedSecureUtterance = utterance
            clearPending()
            AppLogger.log("injection_blocked_secure u=\(utterance.utteranceID)", level: "WARN")
            // Never pass text for recovery on secure input!
            onProtectedOutcome?(sessionGeneration, utterance, .blockedSecureInput, isFinal, "")
            return nil

        case let .axUnsupported(reason):
            deferLiveWrites(for: target)
            AppLogger.log("injection_ax_unsupported u=\(utterance.utteranceID) reason=\(reason)", level: "WARN")
        case let .targetConflict(reason):
            if reason.hasPrefix("post_write_") {
                dirtyEditorDraftUtterance = utterance
                refreshHasPendingDraftFlag()
            }
            AppLogger.log("injection_target_conflict u=\(utterance.utteranceID) reason=\(reason)", level: "WARN")
        case let .writeUncertain(reason):
            dirtyEditorDraftUtterance = utterance
            refreshHasPendingDraftFlag()
            if reason.hasPrefix("post_write_") { deferLiveWrites(for: target) }
            AppLogger.log("injection_write_uncertain u=\(utterance.utteranceID) reason=\(reason)", level: "WARN")
        }
        clearPending()
        // Never re-type an uncertain edit. Offer only the complete final for recovery.
        if isFinal { clearUtteranceBinding(for: utterance) }
        else { blockedWrite = (utterance, outcome) }
        onProtectedOutcome?(sessionGeneration, utterance, outcome, isFinal, isFinal ? text : "")
        return nil
    }

    @discardableResult
    private func prepareBindingIfNeeded(for utterance: DictationUtterance) -> TargetProbeResult {
        let probe = injector.probeTarget()
        boundUtterance = utterance
        canRecheckAX = false
        switch probe {
        case let .ready(token):
            if let reason = compatibilityPreviewReason(for: token) {
                boundTarget = token.withVerifiedAX(false)
                AppLogger.log("injection_final_only u=\(utterance.utteranceID) reason=\(reason)")
            } else {
                boundTarget = token
                canRecheckAX = !token.supportsVerifiedAX && token.element != nil
            }
        case .blockedSecureInput, .unavailable:
            boundTarget = nil
        }
        return probe
    }

    private func applyUserInputInterrupted(
        sessionID: String,
        through utteranceID: Int,
        before cutoff: TimeInterval,
        epoch: UInt64
    ) {
        // A new sentence can enqueue between cancellation and this cleanup task.
        // Never clear that sentence's diff baseline or its final would repeat it.
        if let pendingUtterance, pendingUtterance.sessionID == sessionID,
           pendingUtterance.utteranceID <= utteranceID || pendingUtterance.startedAt <= cutoff
        {
            clearPending()
        }
        if let staged = stagedInHUDUtterance, staged.sessionID == sessionID,
           staged.utteranceID <= utteranceID || staged.startedAt <= cutoff
        {
            stagedInHUDUtterance = nil
            onUnverifiableDraftPreview?(nil)
        }
        if let dirty = dirtyEditorDraftUtterance, dirty.sessionID == sessionID,
           dirty.utteranceID <= utteranceID || dirty.startedAt <= cutoff
        {
            dirtyEditorDraftUtterance = nil
            refreshHasPendingDraftFlag()
        }
        if let bound = boundUtterance, bound.sessionID == sessionID,
           bound.utteranceID <= utteranceID || bound.startedAt <= cutoff
        {
            clearUtteranceBinding()
        }
        if let committedToken = lastCommittedToken, committedToken < epoch {
            clearLastCommitted()
        }
        AppLogger.log("injection_pending_discarded_by_user_input")
    }

    private func setHasPendingDraft(_ hasDraft: Bool) {
        stateLock.lock()
        hasPendingDraftFlag = hasDraft
        stateLock.unlock()
    }

    private func refreshHasPendingDraftFlag() {
        let active = (pendingUtterance != nil && !pendingText.isEmpty) || dirtyEditorDraftUtterance != nil
        setHasPendingDraft(active)
    }

    private func clearPending() {
        pendingText = ""
        pendingUtterance = nil
        refreshHasPendingDraftFlag()
    }

    private func clearUtteranceBinding(for utterance: DictationUtterance? = nil) {
        if let utterance {
            if boundUtterance == utterance {
                boundUtterance = nil
                boundTarget = nil
            }
            if stagedInHUDUtterance == utterance {
                stagedInHUDUtterance = nil
            }
            if dirtyEditorDraftUtterance == utterance {
                dirtyEditorDraftUtterance = nil
            }
            if blockedWrite?.utterance == utterance { blockedWrite = nil }
            if blockedSecureUtterance == utterance {
                blockedSecureUtterance = nil
            }
        } else {
            boundUtterance = nil
            boundTarget = nil
            stagedInHUDUtterance = nil
            dirtyEditorDraftUtterance = nil
            blockedWrite = nil
            blockedSecureUtterance = nil
        }
        refreshHasPendingDraftFlag()
    }

    private func clearLastCommitted() {
        lastCommittedChar = nil
        lastCommittedToken = nil
        lastCommittedTarget = nil
        lastCommittedFocus = nil
    }

    /// 连续拉丁语系句子（英文/法文）之间自动补 1 个半角空格；
    /// 中文全角句末/中文起句、用户中断/新会话、已有空白或闭合标点起头不补空格。
    static func decorateForInterSentenceSpacing(_ text: String, after previousChar: Character?) -> String {
        guard let prev = previousChar, let first = text.first else { return text }
        guard isLatinBoundaryPrevious(prev), isLatinBoundaryNext(first) else { return text }
        return " " + text
    }

    private static func isLatinOrDigit(_ ch: Character) -> Bool {
        guard let scalar = ch.unicodeScalars.first else { return false }
        let v = scalar.value
        return (v >= 0x30 && v <= 0x39)       // 0-9
            || (v >= 0x41 && v <= 0x5A)       // A-Z
            || (v >= 0x61 && v <= 0x7A)       // a-z
            || (v >= 0xC0 && v <= 0xD6)       // À-Ö
            || (v >= 0xD8 && v <= 0xF6)       // Ø-ö
            || (v >= 0xF8 && v <= 0xFF)       // ø-ÿ
            || (v >= 0x0100 && v <= 0x017F)   // Latin Extended-A (Œ, œ, Ÿ, ...)
    }

    private static func isLatinBoundaryPrevious(_ ch: Character) -> Bool {
        if isLatinOrDigit(ch) { return true }
        switch ch {
        case ".", "?", "!", ",", ";", ":", ")", "]", "}", "\"", "'", "»":
            return true
        default:
            return false
        }
    }

    private static func isLatinBoundaryNext(_ ch: Character) -> Bool {
        if isLatinOrDigit(ch) { return true }
        switch ch {
        case "\"", "'", "(", "[", "«", "“":
            return true
        default:
            return false
        }
    }

    private func diff(old: String, new: String) -> (String, String) {
        let oldChars = Array(old)
        let newChars = Array(new)
        var commonLen = 0
        while commonLen < oldChars.count && commonLen < newChars.count
            && oldChars[commonLen] == newChars[commonLen]
        {
            commonLen += 1
        }
        return (String(oldChars[commonLen...]), String(newChars[commonLen...]))
    }
}
