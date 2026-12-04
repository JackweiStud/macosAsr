import Cocoa

/// P0d: menu-triggered live dictation — Daemon partial/final → InjectionStateMachine.
final class LiveDictationController {
    private let stateMachine: InjectionStateMachine
    private var onStartFailure: ((String) -> Void)?
    /// Cross-language live source-text preview routed strictly to the HUD (never typed into the target input box).
    var onDraftPreviewChanged: ((String?) -> Void)?

    init(stateMachine: InjectionStateMachine) {
        self.stateMachine = stateMachine
        DaemonManager.shared.onInjectionSessionStarted = { [weak self, weak stateMachine] sessionID, resumedCutoff in
            self?.onDraftPreviewChanged?(nil)
            stateMachine?.onSessionStarted(sessionID, discardBefore: resumedCutoff ?? 0)
        }
        DaemonManager.shared.finishInjectionSession = { [weak self, weak stateMachine] sessionID, completion in
            self?.onDraftPreviewChanged?(nil)
            guard let stateMachine else { completion(); return }
            stateMachine.onSessionStopped(sessionID, completion: completion)
        }
        DaemonManager.shared.cancelInjection = { [weak self, weak stateMachine] in
            self?.onDraftPreviewChanged?(nil)
            if let sessionID = stateMachine?.onUserInputInterrupted() {
                stateMachine?.onSessionStopped(sessionID)
            }
        }
        DaemonManager.shared.onSessionFailure = { [weak self] message in
            guard let self else { return }
            self.onDraftPreviewChanged?(nil)
            AppLogger.log("live_dictation_failed \(message)", level: "ERROR")
            let onFailure = self.onStartFailure
            self.onStartFailure = nil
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
        onDraftPreviewChanged?(nil)
        DaemonManager.shared.stopSession()
        AppLogger.log("live_dictation_stop_requested")
    }

    func notifyUserInputInterrupted() {
        // Called from the event tap: cancel queued/in-flight writes before main-thread IPC.
        let timestamp = Date().timeIntervalSince1970
        guard let sessionID = stateMachine.onUserInputInterrupted(at: timestamp) else { return }
        DispatchQueue.main.async { [weak self] in
            self?.onDraftPreviewChanged?(nil)
            DaemonManager.shared.discardCurrentUtterance(sessionID: sessionID, before: timestamp)
        }
    }

    private func handle(_ event: DaemonEvent) {
        switch event.type {
        case "partial":
            if let text = event.text, !text.isEmpty, let utterance = event.utterance {
                let stageInHUD = event.translationActive ?? ConfigManager.shared.isCrossLanguageOutput
                if stageInHUD {
                    stateMachine.noteObservedUtterance(utterance)
                    onDraftPreviewChanged?(text)
                } else {
                    onDraftPreviewChanged?(nil)
                    stateMachine.onPartial(text, utterance: utterance)
                }
            }
        case "final":
            onDraftPreviewChanged?(nil)
            if let text = event.text, !text.isEmpty, let utterance = event.utterance {
                stateMachine.onFinal(text, utterance: utterance)
            }
        case "filtered":
            onDraftPreviewChanged?(nil)
            if let utterance = event.utterance {
                stateMachine.onFiltered(utterance: utterance)
            }
        case "warning":
            AppLogger.log("daemon_warning \(event.message ?? "?")", level: "WARN")
        case "error":
            AppLogger.log("daemon_error \(event.message ?? "?")", level: "ERROR")
        default:
            break
        }
    }

}
