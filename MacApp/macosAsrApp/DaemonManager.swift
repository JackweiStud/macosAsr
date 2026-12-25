import CryptoKit
import Darwin
import Foundation

/// 守护进程状态（单一事实源，驱动菜单栏 UI）
enum DaemonState: Equatable {
    case idle           // 尚未启动
    case loading        // 已 spawn / 正在加载模型 / 校准中
    case ready          // 已就绪，可开始听写
    case starting       // 已请求开始，等待 session_started
    case listening      // 听写中（session_started）
    case stopping       // 等待 daemon 收尾及旧文本注入完成
    case error(String)  // 启动/连接失败
}

struct DaemonLoadingStatus: Equatable {
    let stage: String
    let downloadProgress: Double?
}

enum NoiseCalibrationEvent: Equatable {
    case started(durationSeconds: Double)
    case done(noiseFloor: Double, threshold: Double)
    case failed(String)
}

/// 启动并管理 asr_daemon 生命周期。App 启动即 warmUp，菜单栏据此显示状态。
final class DaemonManager {
    static let shared = DaemonManager()

    private var daemonProcess: Process?
    private let client = DaemonClient()
    private var clientConnected = false
    private var warming = false
    private var isShuttingDown = false
    private var consecutiveRestartFailures = 0
    private let maxRestartFailures = 3
    private let restartBackoffSeconds: TimeInterval = 2.0
    private var lastRestartFailureAt = Date.distantPast
    private var pendingWarmUpAfterBackoff = false
    private var warmUpEpoch: UInt64 = 0
    private var pendingSessionContext: String?
    private var requestedStartLanguageRoute: (language: String, outputLanguage: String)?
    private var confirmedLanguageRoute: (language: String, outputLanguage: String)?
    private var pendingLanguageRouteSync = false
    var onInjectionSessionStarted: ((String, TimeInterval?) -> Void)?
    var finishInjectionSession: ((String, @escaping () -> Void) -> Void)?
    var cancelInjection: (() -> Void)?
    var onSessionFailure: ((String) -> Void)?
    var eventHandler: ((DaemonEvent) -> Void)?
    var onLoadingStatusChange: ((DaemonLoadingStatus?) -> Void)?
    var onAudioLevel: ((Double, Bool) -> Void)?
    var onPolishing: (() -> Void)?
    var onUtteranceSettled: (() -> Void)?
    var onNoiseCalibrationEvent: ((NoiseCalibrationEvent) -> Void)?

    private(set) var loadingStatus: DaemonLoadingStatus? {
        didSet {
            if oldValue != loadingStatus {
                onLoadingStatusChange?(loadingStatus)
            }
        }
    }

    private(set) var isRecalibratingNoise = false

    private lazy var sessionLifecycle: SessionLifecycle = {
        let lifecycle = SessionLifecycle(
            sendCommand: { [weak self] command, completion in
                guard let self else { return }
                var extra: [String: Any] = [:]
                if command == .start {
                    let lang = ConfigManager.shared.language
                    let outLang = ConfigManager.shared.outputLanguage
                    extra["language"] = lang
                    extra["output_language"] = outLang
                    self.requestedStartLanguageRoute = (lang, outLang)
                    if let ctx = self.pendingSessionContext, !ctx.isEmpty {
                        extra["session_context"] = ctx
                    }
                    self.pendingSessionContext = nil
                }
                self.client.send(cmd: command.rawValue, extra: extra, completion: completion)
            },
            beginInjection: { [weak self] sessionID, resumedAt in self?.onInjectionSessionStarted?(sessionID, resumedAt) },
            finishInjection: { [weak self] sessionID, completion in
                if let finish = self?.finishInjectionSession { finish(sessionID, completion) }
                else { completion() }
            },
            cancelInjection: { [weak self] in self?.cancelInjection?() }
        )
        lifecycle.onChange = { [weak self] in self?.applySessionPhase() }
        lifecycle.onCommandFailure = { [weak self] message in self?.markDaemonFailed(message) }
        lifecycle.onFailure = { [weak self] message in self?.onSessionFailure?(message) }
        return lifecycle
    }()

    var desiredListening: Bool { sessionLifecycle.desiredListening }

    /// True while a mid-session language/output-language change has not yet been confirmed by daemon.
    var isLanguageRouteUnconfirmed: Bool {
        precondition(Thread.isMainThread)
        if pendingLanguageRouteSync { return true }
        if let confirmed = confirmedLanguageRoute {
            if confirmed.language.caseInsensitiveCompare(ConfigManager.shared.language) != .orderedSame
                || confirmed.outputLanguage.caseInsensitiveCompare(ConfigManager.shared.outputLanguage) != .orderedSame
            {
                return true
            }
        }
        return false
    }

    private(set) var state: DaemonState = .idle {
        didSet {
            if oldValue != state {
                AppLogger.log("daemon_state \(oldValue) -> \(state)")
                onStateChange?(state)
            }
        }
    }

    /// 状态变化回调，主线程触发
    var onStateChange: ((DaemonState) -> Void)?

    private init() {
        client.onEvent = { [weak self] event in
            guard let self else { return }
            self.handleSessionEvent(event)
            self.eventHandler?(event)
        }
        client.onConnectionFailure = { [weak self] error in
            self?.markDaemonFailed("daemon connection failed: \(error.localizedDescription)")
        }
    }

    /// App 启动时调用：spawn daemon、连接 socket、轮询 ping 直到 ready
    func warmUp() {
        precondition(Thread.isMainThread)
        guard !warming else { return }
        guard state != .ready, state != .starting, state != .listening, state != .stopping else { return }
        guard canAttemptRestartIfNeeded() else { return }
        isShuttingDown = false
        warming = true
        warmUpEpoch &+= 1
        let epoch = warmUpEpoch
        state = .loading

        ensureDaemonReady(epoch: epoch) { [weak self] result in
            DispatchQueue.main.async {
                guard let self, self.warmUpEpoch == epoch else { return }
                self.warming = false
                switch result {
                case .success:
                    self.consecutiveRestartFailures = 0
                    self.sessionLifecycle.daemonReady()
                case let .failure(error):
                    self.markDaemonFailed(error.localizedDescription)
                }
            }
        }
    }

    /// 手动点击菜单“Restart ASR Daemon”时重置连续失败锁死计数与退避状态。
    func resetRestartFailureBudget() {
        precondition(Thread.isMainThread)
        consecutiveRestartFailures = 0
        lastRestartFailureAt = Date.distantPast
        pendingWarmUpAfterBackoff = false
    }

    /// Commands express intent. Only daemon acknowledgements change confirmed session state.
    func startSession(sessionContext: String? = nil) {
        precondition(Thread.isMainThread)
        if isRecalibratingNoise {
            pendingSessionContext = nil
            onSessionFailure?("正在校准环境噪音，请等待 3 秒校准完成。")
            return
        }
        switch state {
        case .ready, .starting, .listening, .stopping:
            pendingSessionContext = sessionContext
            if let sessionContext, !sessionContext.isEmpty {
                AppLogger.log("session_context_attached chars=\(sessionContext.count)")
            }
            sessionLifecycle.setDesiredListening(true)
        case .idle, .loading, .error:
            pendingSessionContext = nil
            onSessionFailure?("ASR daemon 尚未就绪，请等待模型加载或重启服务。")
        }
    }

    func stopSession() {
        precondition(Thread.isMainThread)
        pendingSessionContext = nil
        sessionLifecycle.setDesiredListening(false)
    }

    func discardCurrentUtterance(sessionID: String, before timestamp: TimeInterval) {
        guard clientConnected else { return }
        client.send(cmd: "discard_utterance", extra: ["session_id": sessionID, "before": timestamp])
    }

    func defaultInputChanged() {
        guard clientConnected, !isShuttingDown else { return }
        client.send(cmd: "config_update", extra: ["input_device_changed": true])
    }

    /// 空闲状态下触发一次 3 秒环境噪音重校准（无需重启 daemon）。
    func recalibrateNoise() {
        precondition(Thread.isMainThread)
        guard state == .ready, !isRecalibratingNoise, clientConnected else { return }
        isRecalibratingNoise = true
        onNoiseCalibrationEvent?(.started(durationSeconds: 3.0))
        client.send(cmd: "recalibrate_noise") { [weak self] result in
            Self.onMain {
                guard let self else { return }
                if case let .failure(error) = result {
                    self.isRecalibratingNoise = false
                    self.onNoiseCalibrationEvent?(.failed(error.localizedDescription))
                }
            }
        }
        AppLogger.log("recalibrate_noise requested")
    }

    /// 把设置页的识别/输出语言、断句等待 / live 刷新 / 自定义热词 / 口语顺稿开关推到已运行的 daemon（不重启、不换模型）。
    func pushRuntimeDictationSettings() {
        guard clientConnected else { return }
        let hotwords = ConfigManager.shared.customHotwords
        let oralPolish = ConfigManager.shared.oralPolishEnabled
        let language = ConfigManager.shared.language
        let outputLanguage = ConfigManager.shared.outputLanguage
        if let confirmed = confirmedLanguageRoute,
           confirmed.language.caseInsensitiveCompare(language) != .orderedSame
           || confirmed.outputLanguage.caseInsensitiveCompare(outputLanguage) != .orderedSame
        {
            pendingLanguageRouteSync = true
        }
        client.send(
            cmd: "config_update",
            extra: [
                "language": language,
                "output_language": outputLanguage,
                "partial_interval_seconds": ConfigManager.shared.partialIntervalSeconds,
                "vad_end_silence_seconds": ConfigManager.shared.vadEndSilenceSeconds,
                "custom_hotwords": hotwords,
                "unit_normalization_enabled": ConfigManager.shared.unitNormalizationEnabled,
                "oral_polish_enabled": oralPolish,
                "hf_endpoint_mode": ConfigManager.shared.hfEndpointMode,
            ]
        )
        AppLogger.log(
            "config_update pushed lang=\(language) out_lang=\(outputLanguage) partial=\(ConfigManager.shared.partialIntervalSeconds) vad_end=\(ConfigManager.shared.vadEndSilenceSeconds) hotwords_chars=\(hotwords.count) oral_polish=\(oralPolish)"
        )
    }

    /// App 退出时结束 session、通知 daemon shutdown 并断开连接
    func shutdown() {
        isShuttingDown = true
        warmUpEpoch &+= 1
        warming = false
        pendingWarmUpAfterBackoff = false
        requestedStartLanguageRoute = nil
        confirmedLanguageRoute = nil
        pendingLanguageRouteSync = false
        if state == .listening {
            stopSession()
        }
        sessionLifecycle.cancel()
        if clientConnected {
            client.send(cmd: "shutdown")
            Thread.sleep(forTimeInterval: 0.3)
            client.disconnect()
            clientConnected = false
        }
        if let proc = daemonProcess, proc.isRunning {
            let deadline = Date().addingTimeInterval(3.0)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.1)
            }
            if proc.isRunning {
                AppLogger.log("daemon_shutdown timeout; terminating pid=\(proc.processIdentifier)", level: "WARN")
                proc.terminate()
                Thread.sleep(forTimeInterval: 0.5)
                if proc.isRunning {
                    AppLogger.log("daemon_shutdown SIGKILL pid=\(proc.processIdentifier)", level: "ERROR")
                    kill(proc.processIdentifier, SIGKILL)
                }
            }
        }
        daemonProcess = nil
        AppLogger.log("daemon_shutdown")
    }

    private func handleSessionEvent(_ event: DaemonEvent) {
        precondition(Thread.isMainThread)
        switch event.type {
        case "session_started":
            if let sessionID = event.sessionID {
                let resumed = event.raw["resumed"] as? Bool == true
                let cutoff = resumed ? Date().timeIntervalSince1970 : nil
                if sessionLifecycle.sessionStarted(sessionID, resumedAt: cutoff) {
                    confirmedLanguageRoute = requestedStartLanguageRoute ?? (
                        ConfigManager.shared.language,
                        ConfigManager.shared.outputLanguage
                    )
                    requestedStartLanguageRoute = nil
                    pendingLanguageRouteSync = false
                    if let cutoff {
                        discardCurrentUtterance(sessionID: sessionID, before: cutoff)
                    }
                    AppLogger.log("live_dictation_started session=\(sessionID) resumed=\(resumed)")
                }
            }
        case "session_stopped":
            requestedStartLanguageRoute = nil
            confirmedLanguageRoute = nil
            pendingLanguageRouteSync = false
            if let sessionID = event.sessionID { sessionLifecycle.sessionStopped(sessionID) }
        case "config_updated":
            let inLang = event.inputLanguage ?? confirmedLanguageRoute?.language ?? ConfigManager.shared.language
            let outLang = event.outputLanguage ?? confirmedLanguageRoute?.outputLanguage ?? ConfigManager.shared.outputLanguage
            confirmedLanguageRoute = (inLang, outLang)
            if inLang.caseInsensitiveCompare(ConfigManager.shared.language) == .orderedSame
                && outLang.caseInsensitiveCompare(ConfigManager.shared.outputLanguage) == .orderedSame
            {
                pendingLanguageRouteSync = false
            }
        case "audio_level":
            if let level = event.audioLevel {
                onAudioLevel?(level, event.speaking)
            }
        case "polishing":
            onPolishing?()
        case "final", "filtered":
            onUtteranceSettled?()
        case "calibration_started":
            isRecalibratingNoise = true
            onNoiseCalibrationEvent?(.started(durationSeconds: event.durationSeconds ?? 3.0))
        case "calibration_done":
            isRecalibratingNoise = false
            let floor = event.noiseFloor ?? 0
            let threshold = event.vadThreshold ?? 0
            AppLogger.log("noise_recalibrated noise_floor=\(String(format: "%.5f", floor)) threshold=\(String(format: "%.5f", threshold))")
            onNoiseCalibrationEvent?(.done(noiseFloor: floor, threshold: threshold))
        case "calibration_failed":
            isRecalibratingNoise = false
            let msg = event.message ?? "noise calibration failed"
            AppLogger.log("noise_recalibrate_failed \(msg)", level: "WARN")
            onNoiseCalibrationEvent?(.failed(msg))
        case "error":
            let message = event.message ?? "ASR daemon error"
            if event.code == "mic_open_failed" || event.code == "session_busy" {
                sessionLifecycle.microphoneOpenFailed(message)
            } else if event.code == "session_active" || event.code == "not_ready" {
                if isRecalibratingNoise {
                    isRecalibratingNoise = false
                    onNoiseCalibrationEvent?(.failed(message))
                }
                AppLogger.log("daemon_recoverable_error code=\(event.code ?? "") msg=\(message)", level: "WARN")
            } else {
                markDaemonFailed(message)
            }
        default:
            break
        }
    }

    private func applySessionPhase() {
        let next: DaemonState
        switch sessionLifecycle.phase {
        case .ready: next = .ready
        case .starting: next = .starting
        case .listening: next = .listening
        case .stopping: next = .stopping
        case .failed(let message): next = .error(message)
        }
        if state == next { onStateChange?(state) } // A queued restart changes the menu action.
        else { state = next }
    }

    // MARK: - 内部：spawn + ping 轮询（Unix socket 生命周期统一由 asr_daemon 在实例文件锁内管理）

    private func canAttemptRestartIfNeeded() -> Bool {
        guard case .error = state else { return true }
        if consecutiveRestartFailures >= maxRestartFailures {
            state = .error("daemon 连续失败 \(maxRestartFailures) 次，已停止自动重启；请检查 log/daemon.log")
            return false
        }
        let elapsed = Date().timeIntervalSince(lastRestartFailureAt)
        guard elapsed < restartBackoffSeconds else { return true }
        guard !pendingWarmUpAfterBackoff else { return false }

        pendingWarmUpAfterBackoff = true
        let delay = restartBackoffSeconds - elapsed
        AppLogger.log("daemon_restart_backoff delay=\(String(format: "%.2f", delay))s", level: "WARN")
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self, self.pendingWarmUpAfterBackoff, !self.isShuttingDown else { return }
            self.pendingWarmUpAfterBackoff = false
            self.warmUp()
        }
        return false
    }

    private func recordRestartFailure(_ message: String) {
        consecutiveRestartFailures += 1
        lastRestartFailureAt = Date()
        sessionLifecycle.daemonFailed(message)
    }

    private func markDaemonFailed(_ message: String) {
        Self.onMain { [weak self] in
            guard let self else { return }
            guard !self.isShuttingDown else { return }
            if case .error = self.state { return }
            self.warmUpEpoch &+= 1
            self.warming = false
            self.loadingStatus = nil
            self.isRecalibratingNoise = false
            self.requestedStartLanguageRoute = nil
            self.confirmedLanguageRoute = nil
            self.pendingLanguageRouteSync = false
            self.clientConnected = false
            self.client.disconnect()
            if let proc = self.daemonProcess, proc.isRunning {
                AppLogger.log("daemon_failure terminating stale pid=\(proc.processIdentifier)", level: "WARN")
                proc.terminate()
            }
            self.daemonProcess = nil
            self.recordRestartFailure(message)
        }
    }

    private func ensureDaemonReady(epoch: UInt64, completion: @escaping (Result<Void, Error>) -> Void) {
        guard isCurrentWarmUp(epoch) else { return }
        let deadline = Date().addingTimeInterval(120)
        if FileManager.default.fileExists(atPath: ProjectPaths.socketPath.path) {
            connectAndPing(deadline: deadline, epoch: epoch, completion: completion)
            return
        }
        spawnDaemonAndWait(deadline: deadline, epoch: epoch, completion: completion)
    }

    private func spawnDaemonAndWait(deadline: Date, epoch: UInt64, completion: @escaping (Result<Void, Error>) -> Void) {
        guard isCurrentWarmUp(epoch) else { return }
        launchDaemon { [weak self] launchError in
            guard let self, self.isCurrentWarmUp(epoch) else { return }
            if let launchError {
                completion(.failure(launchError))
                return
            }
            let waitDeadline = max(deadline, Date().addingTimeInterval(120))
            self.waitForSocketThenPing(deadline: waitDeadline, epoch: epoch, completion: completion)
        }
    }

    private func launchDaemon(completion: @escaping (Error?) -> Void) {
        guard case let .success(root) = ProjectPaths.locateRepoRoot() else {
            completion(NSError(domain: "DaemonManager", code: 9, userInfo: [
                NSLocalizedDescriptionKey: ProjectPaths.LocateError.repositoryNotFound.localizedDescription,
            ]))
            return
        }

        let python = ProjectPaths.venvPython
        let pythonExists = FileManager.default.fileExists(atPath: python.path)
        if let bootstrapScript = ProjectPaths.bundledBootstrapScript(),
           !pythonExists || !isRuntimeStampCurrent(venvPython: python, requirementsFile: ProjectPaths.bundledRequirementsFile())
        {
            bootstrapRuntimeAndSpawn(root: root, python: python, script: bootstrapScript, completion: completion)
            return
        }
        if !pythonExists {
            completion(NSError(domain: "DaemonManager", code: 10, userInfo: [
                NSLocalizedDescriptionKey: "Python venv not found. Run ./scripts/setup_env.sh first.",
            ]))
            return
        }

        spawnPythonDaemon(root: root, python: python, completion: completion)
    }

    private func isRuntimeStampCurrent(venvPython: URL, requirementsFile: URL?) -> Bool {
        guard let requirementsFile,
              let reqData = try? Data(contentsOf: requirementsFile)
        else { return true }
        let venvDir = venvPython.deletingLastPathComponent().deletingLastPathComponent()
        let stampURL = venvDir.appendingPathComponent(".runtime-stamp")
        guard let stampText = try? String(contentsOf: stampURL, encoding: .utf8) else {
            return false
        }
        let expected = SHA256.hash(data: reqData).map { String(format: "%02x", $0) }.joined()
        return stampText.trimmingCharacters(in: .whitespacesAndNewlines) == expected
    }

    private func bootstrapRuntimeAndSpawn(
        root: URL,
        python: URL,
        script: URL,
        completion: @escaping (Error?) -> Void
    ) {
        Self.onMain { [weak self] in
            self?.loadingStatus = DaemonLoadingStatus(stage: "bootstrapping", downloadProgress: nil)
        }
        AppLogger.log("runtime_bootstrap_started script=\(script.path)")

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/bin/bash")
            proc.arguments = [script.path]
            var env = ProcessInfo.processInfo.environment
            env["MACOSASR_APP_SUPPORT_DIR"] = ProjectPaths.appSupportDir.path
            env["MACOSASR_HF_ENDPOINT_MODE"] = ConfigManager.shared.hfEndpointMode
            if let reqFile = ProjectPaths.bundledRequirementsFile() {
                env["MACOSASR_REQUIREMENTS_FILE"] = reqFile.path
            }
            proc.environment = env
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice

            do {
                try proc.run()
                proc.waitUntilExit()
                guard proc.terminationStatus == 0,
                      FileManager.default.fileExists(atPath: python.path)
                else {
                    let logPath = ProjectPaths.appSupportDir.appendingPathComponent("log/bootstrap.log").path
                    let err = NSError(domain: "DaemonManager", code: 13, userInfo: [
                        NSLocalizedDescriptionKey: "Runtime bootstrap failed (exit \(proc.terminationStatus)). Check \(logPath)",
                    ])
                    DispatchQueue.main.async { completion(err) }
                    return
                }
                AppLogger.log("runtime_bootstrap_succeeded")
                DispatchQueue.main.async {
                    self?.spawnPythonDaemon(root: root, python: python, completion: completion)
                }
            } catch {
                DispatchQueue.main.async { completion(error) }
            }
        }
    }

    private func spawnPythonDaemon(root: URL, python: URL, completion: @escaping (Error?) -> Void) {
        let fm = FileManager.default
        try? fm.createDirectory(at: ProjectPaths.socketPath.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? fm.createDirectory(at: ProjectPaths.daemonLogFile.deletingLastPathComponent(), withIntermediateDirectories: true)

        let task = Process()
        task.executableURL = python
        task.arguments = [
            "-m", "asr_daemon",
            "--model", ConfigManager.shared.asrModel,
            "--socket", ProjectPaths.socketPath.path,
            "--log-file", ProjectPaths.daemonLogFile.path,
        ]
        task.currentDirectoryURL = root
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = root.path
        env["MACOSASR_ROOT"] = root.path
        env["MACOSASR_PARTIAL_INTERVAL"] = String(format: "%.2f", ConfigManager.shared.partialIntervalSeconds)
        env["MACOSASR_VAD_END_SILENCE"] = String(format: "%.2f", ConfigManager.shared.vadEndSilenceSeconds)
        env["MACOSASR_HF_ENDPOINT_MODE"] = ConfigManager.shared.hfEndpointMode
        env["MACOSASR_EAGER_POLISHER_DOWNLOAD"] = "1"
        if !ConfigManager.shared.customHotwords.isEmpty && env["MACOSASR_CONTEXT"] == nil {
            env["MACOSASR_CONTEXT"] = ConfigManager.shared.customHotwords
        }
        env["MACOSASR_UNIT_NORMALIZATION"] = ConfigManager.shared.unitNormalizationEnabled ? "1" : "0"
        if env["MACOSASR_ORAL_POLISH"] == nil {
            env["MACOSASR_ORAL_POLISH"] = ConfigManager.shared.oralPolishEnabled ? "1" : "0"
        }
        if env["MACOSASR_OUTPUT_LANGUAGE"] == nil {
            env["MACOSASR_OUTPUT_LANGUAGE"] = ConfigManager.shared.outputLanguage
        }
        task.environment = env
        task.standardOutput = FileHandle.nullDevice
        task.standardError = FileHandle.nullDevice
        task.terminationHandler = { [weak self] process in
            self?.handleDaemonTermination(process)
        }

        do {
            try task.run()
            daemonProcess = task
            AppLogger.log("spawned asr_daemon pid=\(task.processIdentifier)")
            completion(nil)
        } catch {
            completion(error)
        }
    }

    private func handleDaemonTermination(_ process: Process) {
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            guard let daemonProcess = self.daemonProcess, daemonProcess === process else { return }
            guard !self.isShuttingDown else { return }
            self.markDaemonFailed("asr_daemon exited unexpectedly status=\(process.terminationStatus)")
        }
    }

    private func waitForSocketThenPing(deadline: Date, epoch: UInt64, completion: @escaping (Result<Void, Error>) -> Void) {
        guard isCurrentWarmUp(epoch) else { return }
        if Date() > deadline {
            completion(.failure(NSError(domain: "DaemonManager", code: 11, userInfo: [
                NSLocalizedDescriptionKey: "等待 daemon socket 超时",
            ])))
            return
        }
        if FileManager.default.fileExists(atPath: ProjectPaths.socketPath.path) {
            connectAndPing(deadline: deadline, epoch: epoch, completion: completion)
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            self?.waitForSocketThenPing(deadline: deadline, epoch: epoch, completion: completion)
        }
    }

    private func connectAndPing(deadline: Date, epoch: UInt64, completion: @escaping (Result<Void, Error>) -> Void) {
        guard isCurrentWarmUp(epoch) else { return }
        if Date() > deadline {
            completion(.failure(NSError(domain: "DaemonManager", code: 12, userInfo: [
                NSLocalizedDescriptionKey: "daemon 模型加载/校准超时（约 120s）",
            ])))
            return
        }

        if !clientConnected {
            do {
                try client.connect(socketPath: ProjectPaths.socketPath)
                clientConnected = true
            } catch {
                client.disconnect()
                clientConnected = false
                if let proc = daemonProcess, proc.isRunning {
                    // Child asr_daemon is still booting and replacing any stale socket under its instance lock.
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in
                        self?.waitForSocketThenPing(deadline: deadline, epoch: epoch, completion: completion)
                    }
                    return
                }
                // Pre-existing stale socket with no child daemon: spawn asr_daemon to reclaim it under lock.
                AppLogger.log("daemon_connect_failed will respawn", level: "WARN")
                spawnDaemonAndWait(deadline: deadline, epoch: epoch, completion: completion)
                return
            }
        }

        client.ping { [weak self] result in
            Self.onMain {
                guard let self, self.isCurrentWarmUp(epoch) else { return }
                switch result {
                case let .success(event):
                    if event.modelLoaded == true, event.calibrated == true {
                        self.loadingStatus = nil
                        self.pushRuntimeDictationSettings()
                        completion(.success(()))
                    } else {
                        let stage = event.stage ?? "loading"
                        self.loadingStatus = DaemonLoadingStatus(
                            stage: stage,
                            downloadProgress: event.downloadProgress
                        )
                        // First-run model download on slower networks should not hit the 120s cold-start cap.
                        let nextDeadline = stage == "downloading"
                            ? max(deadline, Date().addingTimeInterval(120))
                            : deadline
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                            self.connectAndPing(deadline: nextDeadline, epoch: epoch, completion: completion)
                        }
                    }
                case .failure:
                    self.clientConnected = false
                    self.client.disconnect()
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
                        self.connectAndPing(deadline: deadline, epoch: epoch, completion: completion)
                    }
                }
            }
        }
    }

    private func isCurrentWarmUp(_ epoch: UInt64) -> Bool {
        precondition(Thread.isMainThread)
        return warming && warmUpEpoch == epoch && !isShuttingDown
    }

    private static func onMain(_ work: @escaping () -> Void) {
        if Thread.isMainThread { work() } else { DispatchQueue.main.async(execute: work) }
    }
}
