import Cocoa

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private var statusItem: NSStatusItem?
    private let injector = TextInjector()
    private lazy var stateMachine = InjectionStateMachine(injector: injector)
    private lazy var liveDictation = LiveDictationController(stateMachine: stateMachine)

    private var startStopMenuItem: NSMenuItem?
    private var recalibrateMenuItem: NSMenuItem?
    private var copyRecoveryMenuItem: NSMenuItem?
    private var dismissRecoveryMenuItem: NSMenuItem?
    private var statusMenuItem: NSMenuItem?
    private var outputLanguageMenuItems: [NSMenuItem] = []
    private var preDictationApp: NSRunningApplication?
    private let hotkeyMonitor = GlobalHotkeyMonitor()
    /// 1B 可选能力：听写期间临时静音系统外放，结束/异常/退出时精准恢复。
    private let audioMuter = SystemAudioMuter()
    private let inputMonitor = DefaultInputMonitor()
    private var didWarnInputMonitoring = false
    private var lastThresholdSummary: String?
    private var recoveryNoticeRestoreWork: DispatchWorkItem?
    private var sigtermSource: DispatchSourceSignal?
    private var sigintSource: DispatchSourceSignal?

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMainMenu()
        setupStatusItem()
        setupTerminationSignalHandlers()
        logLaunchStatus()
        if !injector.isAccessibilityTrusted {
            injector.registerForAccessibilityPrompt()
        }
        setupHotkeyMonitor()
        inputMonitor.start {
            DaemonManager.shared.defaultInputChanged()
        }

        NotificationCenter.default.addObserver(
            self,
            selector: #selector(appDidBecomeActive),
            name: NSApplication.didBecomeActiveNotification,
            object: nil
        )
        NSWorkspace.shared.notificationCenter.addObserver(
            self,
            selector: #selector(systemWillSleep),
            name: NSWorkspace.willSleepNotification,
            object: nil
        )

        // 监听 daemon 状态、下载进度、音量电平与噪音重校准事件，驱动菜单栏 + 悬浮 HUD
        DaemonManager.shared.onStateChange = { [weak self] state in
            self?.applyDaemonState(state)
        }
        DaemonManager.shared.onLoadingStatusChange = { [weak self] status in
            self?.applyLoadingStatus(status)
        }
        DaemonManager.shared.onAudioLevel = { level, _ in
            FloatingHUDController.shared.updateAudioLevel(level)
        }
        DaemonManager.shared.onPolishing = {
            if DaemonManager.shared.state == .listening {
                FloatingHUDController.shared.update(.polishing)
            }
        }
        DaemonManager.shared.onUtteranceSettled = {
            if DaemonManager.shared.state == .listening {
                FloatingHUDController.shared.update(.listening)
            }
        }
        DaemonManager.shared.onNoiseCalibrationEvent = { [weak self] event in
            self?.handleNoiseCalibrationEvent(event)
        }
        liveDictation.onDraftPreviewChanged = { [weak self] text in
            // A recovery banner for the previous sentence must not cover a
            // new preview. Its Copy action remains available in the menu.
            if let self, text != nil, DaemonManager.shared.state == .listening,
               let restore = self.recoveryNoticeRestoreWork {
                restore.cancel()
                self.recoveryNoticeRestoreWork = nil
                FloatingHUDController.shared.update(.listening)
            }
            FloatingHUDController.shared.updateDraftPreview(text)
        }
        liveDictation.onDraftSettled = { text in
            FloatingHUDController.shared.settleDraftPreview(text)
        }
        liveDictation.onRecoveryNotice = { [weak self] message, canCopy in
            self?.presentRecoveryNotice(message: message, canCopy: canCopy)
        }
        liveDictation.recoveryStore.onChange = { [weak self] hasText in
            DispatchQueue.main.async {
                self?.syncRecoveryMenuItems(hasRecoverableText: hasText)
            }
        }
        FloatingHUDController.shared.onCopyRecovery = { [weak self] in
            self?.copyUnconfirmedSentence()
        }
        FloatingHUDController.shared.onDismissRecovery = { [weak self] in
            self?.dismissUnconfirmedSentence()
        }
        ConfigManager.shared.onLanguageConfigChanged = { [weak self] in
            self?.stateMachine.setTranslationMode(ConfigManager.shared.isCrossLanguageOutput)
            self?.refreshOutputLanguageIndicators()
        }
        ConfigManager.shared.onMuteOutputConfigChanged = { [weak self] _ in
            self?.syncSystemAudioMute(for: DaemonManager.shared.state)
        }

        // 启动后立即 warm daemon（不再等用户点 Start）
        DaemonManager.shared.warmUp()
    }

    func applicationWillTerminate(_ notification: Notification) {
        sigtermSource?.cancel()
        sigtermSource = nil
        sigintSource?.cancel()
        sigintSource = nil
        // 退出时立即清空内存中的未确认找回文本，绝不落盘或残留。
        liveDictation.recoveryStore.clear(reason: "app_terminate")
        // 无论何时 ⌘Q 或 SIGTERM 退出，优先还原由本 App 接管的系统静音状态，防止遗留静音。
        audioMuter.restoreIfNeeded()
        inputMonitor.stop()
        hotkeyMonitor.stop()
        NotificationCenter.default.removeObserver(self)
        NSWorkspace.shared.notificationCenter.removeObserver(self)
        DaemonManager.shared.shutdown()
        AppLogger.flush()
    }

    private func setupTerminationSignalHandlers() {
        signal(SIGTERM, SIG_IGN)
        let term = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        term.setEventHandler {
            AppLogger.log("received_signal SIGTERM terminating_cleanly")
            NSApplication.shared.terminate(nil)
        }
        term.resume()
        sigtermSource = term

        signal(SIGINT, SIG_IGN)
        let intr = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        intr.setEventHandler {
            AppLogger.log("received_signal SIGINT terminating_cleanly")
            NSApplication.shared.terminate(nil)
        }
        intr.resume()
        sigintSource = intr
    }

    @objc private func systemWillSleep() {
        if DaemonManager.shared.desiredListening
            || DaemonManager.shared.state == .listening
            || DaemonManager.shared.state == .starting
        {
            AppLogger.log("system_will_sleep stopping_active_dictation")
            liveDictation.stop()
        }
        audioMuter.restoreIfNeeded()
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
        stateMachine.setTranslationMode(ConfigManager.shared.isCrossLanguageOutput)
        hotkeyMonitor.beginFocusNavigation = { [weak stateMachine] in
            stateMachine?.beginFocusNavigation() ?? false
        }
        hotkeyMonitor.endFocusNavigation = { [weak stateMachine] in
            stateMachine?.endFocusNavigation()
        }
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

    private func setupMainMenu() {
        // Accessory (LSUIElement) apps do not display a top menu bar or Dock icon,
        // but installing mainMenu enables standard responder-chain shortcuts
        // (⌘X / ⌘C / ⌘V / ⌘A / ⌘Z / ⌘⇧Z / ⌘W / ⌘Q) in Settings and system dialogs.
        let mainMenu = NSMenu()

        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(
            withTitle: "Close Window",
            action: #selector(NSWindow.performClose(_:)),
            keyEquivalent: "w"
        )
        appMenu.addItem(NSMenuItem.separator())
        let quitMenuItem = NSMenuItem(
            title: "Quit macosAsr",
            action: #selector(quitApplication(_:)),
            keyEquivalent: "q"
        )
        quitMenuItem.target = self
        appMenu.addItem(quitMenuItem)
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redoItem = NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(redoItem)
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        let pastePlainItem = NSMenuItem(
            title: "Paste and Match Style",
            action: #selector(NSTextView.pasteAsPlainText(_:)),
            keyEquivalent: "v"
        )
        pastePlainItem.keyEquivalentModifierMask = [.command, .option, .shift]
        editMenu.addItem(pastePlainItem)
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        NSApplication.shared.mainMenu = mainMenu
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

        let copyRecovery = NSMenuItem(
            title: "Copy Unconfirmed Sentence",
            action: #selector(copyUnconfirmedSentence),
            keyEquivalent: ""
        )
        copyRecovery.isHidden = true
        menu.addItem(copyRecovery)
        copyRecoveryMenuItem = copyRecovery

        let dismissRecovery = NSMenuItem(
            title: "Dismiss Unconfirmed Sentence",
            action: #selector(dismissUnconfirmedSentence),
            keyEquivalent: ""
        )
        dismissRecovery.isHidden = true
        menu.addItem(dismissRecovery)
        dismissRecoveryMenuItem = dismissRecovery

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
        menu.delegate = self
        statusItem?.menu = menu
        if let window = statusItem?.button?.window {
            for name in [NSWindow.didMoveNotification, NSWindow.didResizeNotification, NSWindow.didChangeScreenNotification] {
                NotificationCenter.default.addObserver(self, selector: #selector(updateStatusButtonRect),
                                                       name: name, object: window)
            }
        }
        NotificationCenter.default.addObserver(self, selector: #selector(updateStatusButtonRect),
                                               name: NSApplication.didChangeScreenParametersNotification, object: nil)

        applyDaemonState(.idle)
    }

    @objc private func updateStatusButtonRect() {
        guard let button = statusItem?.button, let window = button.window, let primary = NSScreen.screens.first else {
            hotkeyMonitor.statusMenu.updateButton(.null)
            return
        }
        let frame = window.convertToScreen(button.convert(button.bounds, to: nil))
        hotkeyMonitor.statusMenu.updateButton(HUDMultiScreenLayout.quartzHitRect(
            forAppKitPillFrame: frame, primaryScreenHeight: primary.frame.maxY, expand: 0
        ))
    }

    func menuWillOpen(_ menu: NSMenu) {
        hotkeyMonitor.statusMenu.updateMenu(tracking: true)
    }

    func menu(_ menu: NSMenu, willHighlight item: NSMenuItem?) {
        hotkeyMonitor.statusMenu.updateHighlight(item != nil)
    }

    func menuDidClose(_ menu: NSMenu) {
        hotkeyMonitor.statusMenu.updateMenu(tracking: false)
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
        defer { updateStatusButtonRect() }
        resetStatusBarButtonStyle()

        switch state {
        case .idle:
            recoveryNoticeRestoreWork?.cancel()
            recoveryNoticeRestoreWork = nil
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
            if updateHUD && !DaemonManager.shared.isRecalibratingNoise && recoveryNoticeRestoreWork == nil {
                if liveDictation.recoveryStore.hasRecoverableText {
                    FloatingHUDController.shared.update(.recoveryNotice(message: "Write paused · Copy text", canCopy: true), autoHideAfter: 12.0)
                } else {
                    FloatingHUDController.shared.update(.hidden)
                }
            }
        case .starting:
            button.title = "⏳ ASR"
            statusMenuItem?.title = DaemonManager.shared.desiredListening ? "Status: Starting…" : "Status: Starting… (stop requested)"
            startStopMenuItem?.title = DaemonManager.shared.desiredListening ? "Cancel Start" : "Resume Start"
            startStopMenuItem?.isEnabled = true
            recalibrateMenuItem?.isEnabled = false
            if updateHUD { FloatingHUDController.shared.update(.starting) }
        case .stopping:
            recoveryNoticeRestoreWork?.cancel()
            recoveryNoticeRestoreWork = nil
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
            if updateHUD { FloatingHUDController.shared.update(.listening) }
        case let .error(msg):
            recoveryNoticeRestoreWork?.cancel()
            recoveryNoticeRestoreWork = nil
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

    private func presentRecoveryNotice(message: String, canCopy: Bool) {
        recoveryNoticeRestoreWork?.cancel()
        recoveryNoticeRestoreWork = nil
        syncRecoveryMenuItems(hasRecoverableText: liveDictation.recoveryStore.hasRecoverableText)
        let delay: TimeInterval = canCopy ? 12.0 : 2.5
        FloatingHUDController.shared.update(.recoveryNotice(message: message, canCopy: canCopy))
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.recoveryNoticeRestoreWork = nil
            if DaemonManager.shared.state == .listening {
                FloatingHUDController.shared.update(.listening)
            } else if DaemonManager.shared.state == .ready {
                FloatingHUDController.shared.update(.hidden)
            } else if case .error = DaemonManager.shared.state {
                FloatingHUDController.shared.update(.hidden)
            }
        }
        recoveryNoticeRestoreWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
    }

    private func syncRecoveryMenuItems(hasRecoverableText: Bool) {
        copyRecoveryMenuItem?.isHidden = !hasRecoverableText
        dismissRecoveryMenuItem?.isHidden = !hasRecoverableText
        if !hasRecoverableText && DaemonManager.shared.state == .ready {
            recoveryNoticeRestoreWork?.cancel()
            recoveryNoticeRestoreWork = nil
            FloatingHUDController.shared.update(.hidden)
        }
    }

    @objc private func copyUnconfirmedSentence() {
        recoveryNoticeRestoreWork?.cancel()
        recoveryNoticeRestoreWork = nil
        let copied = liveDictation.recoveryStore.copyToClipboard { text in
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(text, forType: .string)
        }
        syncRecoveryMenuItems(hasRecoverableText: false)
        if copied {
            if DaemonManager.shared.state == .listening {
                FloatingHUDController.shared.update(.listening)
            } else {
                FloatingHUDController.shared.update(.recoveryNotice(message: "Copied to clipboard", canCopy: false), autoHideAfter: 1.5)
            }
        }
    }

    @objc private func dismissUnconfirmedSentence() {
        recoveryNoticeRestoreWork?.cancel()
        recoveryNoticeRestoreWork = nil
        liveDictation.recoveryStore.clear(reason: "user_dismiss")
        syncRecoveryMenuItems(hasRecoverableText: false)
        if DaemonManager.shared.state == .listening {
            FloatingHUDController.shared.update(.listening)
        } else {
            FloatingHUDController.shared.update(.hidden)
        }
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
        switch DaemonManager.shared.state {
        case .listening where DaemonManager.shared.desiredListening,
             .starting where DaemonManager.shared.desiredListening,
             .stopping where DaemonManager.shared.desiredListening:
            liveDictation.stop()
        case .ready, .starting, .stopping:
            guard requireAccessibility() else { return }
            preDictationApp = NSWorkspace.shared.frontmostApplication
            let preferDraftBox = ConfigManager.shared.isCrossLanguageOutput
                || stateMachine.prefersHUDDraftForCurrentTarget()
            FloatingHUDController.shared.prepareDictationSession(preferDraftBox: preferDraftBox)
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
            DaemonManager.shared.resetRestartFailureBudget()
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
