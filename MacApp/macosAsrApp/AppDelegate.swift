import Cocoa

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private let injector = TextInjector()
    private lazy var stateMachine = InjectionStateMachine(injector: injector)
    private lazy var liveDictation = LiveDictationController(stateMachine: stateMachine)

    private var startStopMenuItem: NSMenuItem?
    private var recalibrateMenuItem: NSMenuItem?
    private var statusMenuItem: NSMenuItem?
    private var outputLanguageMenuItems: [NSMenuItem] = []
    private var preDictationApp: NSRunningApplication?
    private let hotkeyMonitor = GlobalHotkeyMonitor()
    /// 1B 可选能力：听写期间临时静音系统外放，结束/异常/退出时精准恢复。
    private let audioMuter = SystemAudioMuter()
    private var didWarnInputMonitoring = false
    private var lastThresholdSummary: String?

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupStatusItem()
        logLaunchStatus()
        if !injector.isAccessibilityTrusted {
            injector.registerForAccessibilityPrompt()
        }
        setupHotkeyMonitor()

        NotificationCenter.default.addObserver(
            self,
            selector: #selector(appDidBecomeActive),
            name: NSApplication.didBecomeActiveNotification,
            object: nil
        )

        // 监听 daemon 状态、下载进度、音量电平与噪音重校准事件，驱动菜单栏 + 悬浮 HUD
        DaemonManager.shared.onStateChange = { [weak self] state in
            self?.applyDaemonState(state)
        }
        DaemonManager.shared.onLoadingStatusChange = { [weak self] status in
            self?.applyLoadingStatus(status)
        }
        DaemonManager.shared.onAudioLevel = { level, speaking in
            FloatingHUDController.shared.updateAudioLevel(level, speaking: speaking)
        }
        DaemonManager.shared.onPolishing = {
            if DaemonManager.shared.state == .listening {
                FloatingHUDController.shared.update(.polishing)
            }
        }
        DaemonManager.shared.onUtteranceSettled = {
            FloatingHUDController.shared.updateDraftPreview(nil)
            if DaemonManager.shared.state == .listening {
                FloatingHUDController.shared.update(.listening(speaking: false))
            }
        }
        DaemonManager.shared.onNoiseCalibrationEvent = { [weak self] event in
            self?.handleNoiseCalibrationEvent(event)
        }
        liveDictation.onDraftPreviewChanged = { text in
            FloatingHUDController.shared.updateDraftPreview(text)
        }
        ConfigManager.shared.onLanguageConfigChanged = { [weak self] in
            self?.refreshOutputLanguageIndicators()
        }
        ConfigManager.shared.onMuteOutputConfigChanged = { [weak self] _ in
            self?.syncSystemAudioMute(for: DaemonManager.shared.state)
        }

        // 启动后立即 warm daemon（不再等用户点 Start）
        DaemonManager.shared.warmUp()
    }

    func applicationWillTerminate(_ notification: Notification) {
        // 无论何时 ⌘Q 退出，优先还原由本 App 接管的系统静音状态，防止遗留静音。
        audioMuter.restoreIfNeeded()
        hotkeyMonitor.stop()
        NotificationCenter.default.removeObserver(self)
        DaemonManager.shared.shutdown()
    }

    @objc private func appDidBecomeActive() {
        if !hotkeyMonitor.isRunning {
            if !hotkeyMonitor.isInputMonitoringGranted {
                _ = hotkeyMonitor.requestInputMonitoringAccess()
            }
            hotkeyMonitor.refresh()
        }
    }

    private func logLaunchStatus() {
        let trusted = injector.isAccessibilityTrusted
        let repoPath: String = {
            if case let .success(url) = ProjectPaths.locateRepoRoot() { return url.path }
            return "not found"
        }()
        let inputMonitoring = hotkeyMonitor.isInputMonitoringGranted
        AppLogger.log("launch trusted=\(trusted) inputMonitoring=\(inputMonitoring) repo=\(repoPath)")
        if !trusted {
            AppLogger.log("accessibility not trusted — enable toggle then Quit and relaunch", level: "WARN")
        }
        if !inputMonitoring {
            AppLogger.log("input monitoring not granted — global ⌥Z unavailable until enabled", level: "WARN")
        }
    }

    private func setupHotkeyMonitor() {
        let dictation = liveDictation
        hotkeyMonitor.onTrigger = { [weak self] in
            self?.toggleLiveDictation()
        }
        hotkeyMonitor.onUserInput = { [weak dictation] in
            dictation?.notifyUserInputInterrupted()
        }
        hotkeyMonitor.shouldIgnoreMouseEvent = { point in
            FloatingHUDController.shared.containsQuartzPoint(point)
        }
        if !hotkeyMonitor.isInputMonitoringGranted {
            _ = hotkeyMonitor.requestInputMonitoringAccess()
        }
        hotkeyMonitor.start()
        if !hotkeyMonitor.isRunning {
            promptInputMonitoringIfNeeded()
        }
    }

    private func setupStatusItem() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)

        let menu = NSMenu()

        let statusItemEntry = NSMenuItem(title: "Status: Initializing…", action: nil, keyEquivalent: "")
        statusItemEntry.isEnabled = false
        menu.addItem(statusItemEntry)
        statusMenuItem = statusItemEntry

        menu.addItem(NSMenuItem.separator())

        let startStop = NSMenuItem(
            title: "Start Live Dictation",
            action: #selector(toggleLiveDictation),
            keyEquivalent: "z"
        )
        startStop.keyEquivalentModifierMask = [.option]
        menu.addItem(startStop)
        startStopMenuItem = startStop

        let recalibrate = NSMenuItem(
            title: "Recalibrate Noise…",
            action: #selector(recalibrateNoise),
            keyEquivalent: ""
        )
        recalibrate.isEnabled = false
        menu.addItem(recalibrate)
        recalibrateMenuItem = recalibrate

        let outputMenuRoot = NSMenuItem(title: "Output Language", action: nil, keyEquivalent: "")
        let outputSubmenu = NSMenu()
        outputLanguageMenuItems.removeAll()
        for lang in OutputLanguage.allCases {
            let item = NSMenuItem(
                title: lang.displayName,
                action: #selector(selectOutputLanguageFromMenu(_:)),
                keyEquivalent: ""
            )
            item.representedObject = lang.rawValue
            item.target = self
            outputSubmenu.addItem(item)
            outputLanguageMenuItems.append(item)
        }
        outputMenuRoot.submenu = outputSubmenu
        menu.addItem(outputMenuRoot)
        syncOutputLanguageMenuCheckmarks()

        menu.addItem(NSMenuItem.separator())
        menu.addItem(
            NSMenuItem(
                title: "Settings…",
                action: #selector(openSettings),
                keyEquivalent: ","
            )
        )
        menu.addItem(
            NSMenuItem(
                title: "Open Accessibility Settings…",
                action: #selector(openAccessibilitySettings),
                keyEquivalent: ""
            )
        )
        let quitItem = NSMenuItem(
            title: "Quit",
            action: #selector(quitApplication),
            keyEquivalent: "q"
        )
        quitItem.target = self
        menu.addItem(quitItem)

        for item in menu.items where item.action != nil && item !== quitItem {
            item.target = self
        }
        statusItem?.menu = menu

        applyDaemonState(.idle)
    }

    // MARK: - 菜单栏四态显示

    private func resetStatusBarButtonStyle() {
        guard let button = statusItem?.button else { return }
        button.attributedTitle = NSAttributedString()
        button.image = nil
        button.imagePosition = .noImage
        button.contentTintColor = nil
    }

    private func syncSystemAudioMute(for state: DaemonState) {
        // .starting / .listening / .stopping 均视为听写周期内，避免开麦瞬间串音或快速重启间出现短暂爆音；
        // 进入 .ready / .idle / .loading / .error 立即恢复用户原有静音状态。
        let dictationActive: Bool
        switch state {
        case .starting, .listening, .stopping:
            dictationActive = true
        case .idle, .loading, .ready, .error:
            dictationActive = false
        }
        audioMuter.sync(
            dictationActive: dictationActive,
            featureEnabled: ConfigManager.shared.muteOutputWhileDictating
        )
    }

    private func applyDaemonState(_ state: DaemonState, updateHUD: Bool = true) {
        syncSystemAudioMute(for: state)
        guard let button = statusItem?.button else { return }
        resetStatusBarButtonStyle()

        switch state {
        case .idle:
            button.title = "⏳ ASR"
            statusMenuItem?.title = "Status: Not started"
            startStopMenuItem?.title = "Start Live Dictation"
            startStopMenuItem?.isEnabled = false
            recalibrateMenuItem?.isEnabled = false
            if updateHUD { FloatingHUDController.shared.update(.hidden) }
        case .loading:
            applyLoadingStatus(DaemonManager.shared.loadingStatus)
            startStopMenuItem?.title = "Start Live Dictation (loading…)"
            startStopMenuItem?.isEnabled = false
            recalibrateMenuItem?.isEnabled = false
        case .ready:
            if DaemonManager.shared.isRecalibratingNoise {
                button.title = "⏳ Calibrating…"
                statusMenuItem?.title = "Status: Calibrating noise (stay quiet)…"
                startStopMenuItem?.title = "Start Live Dictation"
                startStopMenuItem?.isEnabled = false
                recalibrateMenuItem?.isEnabled = false
            } else {
                if let badge = ConfigManager.shared.outputLanguageBadge {
                    button.title = "🎤 ASR → \(badge)"
                } else {
                    button.title = "🎤 ASR"
                }
                let outSuffix = ConfigManager.shared.outputLanguageBadge.map { " · Output \($0)" } ?? ""
                statusMenuItem?.title = lastThresholdSummary.map { "Status: Ready (\($0)\(outSuffix))" }
                    ?? "Status: Ready\(outSuffix)"
                startStopMenuItem?.title = "Start Live Dictation"
                startStopMenuItem?.isEnabled = true
                recalibrateMenuItem?.isEnabled = true
            }
            if updateHUD && !DaemonManager.shared.isRecalibratingNoise {
                FloatingHUDController.shared.update(.hidden)
            }
        case .starting:
            button.title = "⏳ ASR"
            statusMenuItem?.title = DaemonManager.shared.desiredListening ? "Status: Starting…" : "Status: Starting… (stop requested)"
            startStopMenuItem?.title = DaemonManager.shared.desiredListening ? "Cancel Start" : "Resume Start"
            startStopMenuItem?.isEnabled = true
            recalibrateMenuItem?.isEnabled = false
            if updateHUD { FloatingHUDController.shared.update(.starting) }
        case .stopping:
            button.title = "⏳ ASR"
            statusMenuItem?.title = DaemonManager.shared.desiredListening ? "Status: Finishing… Restart queued" : "Status: Finishing…"
            startStopMenuItem?.title = DaemonManager.shared.desiredListening ? "Cancel Queued Restart" : "Start After Finishing"
            startStopMenuItem?.isEnabled = true
            recalibrateMenuItem?.isEnabled = false
            if updateHUD { FloatingHUDController.shared.update(.finishing) }
        case .listening:
            // 绿点用 emoji；文字交给系统着色（深色菜单栏自动变白）
            if let badge = ConfigManager.shared.outputLanguageBadge {
                button.title = "🟢 → \(badge)"
                statusMenuItem?.title = "Status: Dictating → \(ConfigManager.shared.outputLanguage)…"
            } else {
                button.title = "🟢 Dictating…"
                statusMenuItem?.title = "Status: Dictating…"
            }
            startStopMenuItem?.title = "Stop Live Dictation"
            startStopMenuItem?.isEnabled = true
            recalibrateMenuItem?.isEnabled = false
            if updateHUD { FloatingHUDController.shared.update(.listening(speaking: false)) }
        case let .error(msg):
            button.title = "⚠️ ASR"
            statusMenuItem?.title = "Status: Error"
            startStopMenuItem?.title = "Restart ASR Daemon"
            startStopMenuItem?.isEnabled = true
            recalibrateMenuItem?.isEnabled = false
            if updateHUD { FloatingHUDController.shared.update(.hidden) }
            AppLogger.log("daemon_error_state \(msg)", level: "ERROR")
        }
    }

    private func applyLoadingStatus(_ status: DaemonLoadingStatus?) {
        guard DaemonManager.shared.state == .loading, let button = statusItem?.button else { return }
        switch status?.stage {
        case "bootstrapping":
            button.title = "⏳ Setup…"
            statusMenuItem?.title = "Status: Installing Python & MLX runtime (first run)…"
            FloatingHUDController.shared.update(.hidden)
        case "downloading":
            if let progress = status?.downloadProgress {
                let pct = Int(round(max(0, min(1, progress)) * 100))
                button.title = "⏳ \(pct)%"
                statusMenuItem?.title = "Status: Downloading model… \(pct)%"
                FloatingHUDController.shared.update(.downloading(progress: progress))
            } else {
                button.title = "⏳ ASR"
                statusMenuItem?.title = "Status: Downloading model…"
                FloatingHUDController.shared.update(.downloading(progress: 0))
            }
        case "warming_up":
            button.title = "⏳ ASR"
            statusMenuItem?.title = "Status: Warming up…"
            FloatingHUDController.shared.update(.hidden)
        case "calibrating":
            button.title = "⏳ ASR"
            statusMenuItem?.title = "Status: Calibrating noise…"
            FloatingHUDController.shared.update(.hidden)
        default:
            button.title = "⏳ ASR"
            statusMenuItem?.title = "Status: Loading model…"
            FloatingHUDController.shared.update(.hidden)
        }
    }

    private func handleNoiseCalibrationEvent(_ event: NoiseCalibrationEvent) {
        switch event {
        case .started:
            applyDaemonState(DaemonManager.shared.state, updateHUD: false)
            FloatingHUDController.shared.update(.calibrating)
        case let .done(_, threshold):
            lastThresholdSummary = String(format: "VAD %.3f", threshold)
            applyDaemonState(DaemonManager.shared.state, updateHUD: false)
            FloatingHUDController.shared.update(.calibrationDone, autoHideAfter: 1.4)
        case let .failed(message):
            applyDaemonState(DaemonManager.shared.state, updateHUD: false)
            FloatingHUDController.shared.update(.calibrationFailed(message), autoHideAfter: 2.2)
        }
    }

    @objc private func recalibrateNoise() {
        DaemonManager.shared.recalibrateNoise()
    }

    @objc private func selectOutputLanguageFromMenu(_ sender: NSMenuItem) {
        guard let outputLanguage = sender.representedObject as? String else { return }
        do {
            try ConfigManager.shared.saveOutputLanguage(outputLanguage)
            DaemonManager.shared.pushRuntimeDictationSettings()
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
        }
    }

    private func syncOutputLanguageMenuCheckmarks() {
        let current = ConfigManager.shared.outputLanguage
        for item in outputLanguageMenuItems {
            let value = item.representedObject as? String
            item.state = (value == current) ? .on : .off
        }
    }

    private func refreshOutputLanguageIndicators() {
        syncOutputLanguageMenuCheckmarks()
        applyDaemonState(DaemonManager.shared.state, updateHUD: false)
        FloatingHUDController.shared.refreshForLanguageChange()
        SettingsWindowController.refreshIfLoaded()
    }

    // MARK: - 菜单动作

    @objc private func toggleLiveDictation() {
        guard requireAccessibility() else { return }

        switch DaemonManager.shared.state {
        case .listening where DaemonManager.shared.desiredListening,
             .starting where DaemonManager.shared.desiredListening,
             .stopping where DaemonManager.shared.desiredListening:
            liveDictation.stop()
        case .ready, .starting, .stopping:
            preDictationApp = NSWorkspace.shared.frontmostApplication
            let sessionContext = ConfigManager.shared.screenContextEnabled
                ? ScreenContextReader.capture(from: preDictationApp)
                : nil
            liveDictation.start(sessionContext: sessionContext) { [weak self] errorMsg in
                self?.showError("Could Not Start Dictation", text: errorMsg)
            }
            // 把焦点还给目标 App，让 CGEvent 注入对（macOS 14+ API）
            preDictationApp?.activate()
        case .error:
            AppLogger.log("daemon_restart_requested_from_error")
            DaemonManager.shared.warmUp()
        default:
            // loading/idle：菜单本应已禁用，理论上走不到
            return
        }
    }

    private func requireAccessibility() -> Bool {
        if injector.isAccessibilityTrusted { return true }

        let appName = (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? "macosAsr"
        let alert = NSAlert()
        alert.messageText = "Accessibility Permission Required"
        alert.informativeText = """
        Follow these steps (the toggle must be ON / blue):

        1. Click "Open System Settings"
        2. Find \(appName) and turn the switch ON
        3. If ON still fails: remove \(appName) from the list, relaunch the app, and grant access again
        4. Menu bar ASR → Quit (⌘Q), then launch the app again
        """
        alert.addButton(withTitle: "Open System Settings")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() == .alertFirstButtonReturn {
            openAccessibilitySettings()
        }
        return false
    }

    @objc private func openSettings() {
        SettingsWindowController.shared.showWindow()
    }

    @objc private func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    private func promptInputMonitoringIfNeeded() {
        guard !hotkeyMonitor.isInputMonitoringGranted else { return }
        guard !didWarnInputMonitoring else { return }
        didWarnInputMonitoring = true

        let appName = (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? "macosAsr"
        let alert = NSAlert()
        alert.messageText = "Input Monitoring Permission Required"
        alert.informativeText = """
        Global shortcut ⌥Z needs Input Monitoring so macosAsr can Start/Stop while another app is focused — without opening the menu bar first.

        1. Click "Open System Settings"
        2. Find \(appName) under Input Monitoring and turn the switch ON
        3. Menu bar ASR → Quit (⌘Q), then launch the app again
        """
        alert.addButton(withTitle: "Open System Settings")
        alert.addButton(withTitle: "Cancel")
        if alert.runModal() == .alertFirstButtonReturn {
            openInputMonitoringSettings()
        }
    }

    private func openInputMonitoringSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func quitApplication(_ sender: Any?) {
        NSApplication.shared.terminate(sender)
    }

    private func showError(_ title: String, text: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        alert.alertStyle = .warning
        alert.runModal()
    }
}
