import Cocoa

/// 设置窗口：识别语言、高级听写参数、自定义热词词典与可选屏幕上下文。
final class SettingsWindowController: NSWindowController, NSWindowDelegate, NSTextViewDelegate {
    private static var _shared: SettingsWindowController?
    static var shared: SettingsWindowController {
        if let existing = _shared {
            return existing
        }
        let controller = SettingsWindowController()
        _shared = controller
        return controller
    }

    /// 仅在设置窗口已创建且可见时刷新，避免从菜单栏切换语言时懒加载隐藏窗口。
    static func refreshIfLoaded() {
        _shared?.refreshIfVisible()
    }

    private var hasPresentedWindow = false
    private var isHotwordsDirty = false

    private let languagePopUp = NSPopUpButton(frame: .zero, pullsDown: false)
    private let outputLanguagePopUp = NSPopUpButton(frame: .zero, pullsDown: false)
    private let asrModelPopUp = NSPopUpButton(frame: .zero, pullsDown: false)
    private let vadEndSilencePopUp = NSPopUpButton(frame: .zero, pullsDown: false)
    private let partialIntervalPopUp = NSPopUpButton(frame: .zero, pullsDown: false)
    private let hotwordsTextView = EditablePlainTextView(frame: .zero)
    private let hotwordsStatusLabel = NSTextField(labelWithString: "")
    private let oralPolishPopUp = NSPopUpButton(frame: .zero, pullsDown: false)
    private let unitCheckbox = NSButton(
        checkboxWithTitle: "Format technical units in Chinese dictation (一百兆赫兹 → 100 MHz)",
        target: nil,
        action: nil
    )
    private let screenContextCheckbox = NSButton(
        checkboxWithTitle: "Read active window & cursor context (optional)",
        target: nil,
        action: nil
    )
    private let hudCheckbox = NSButton(
        checkboxWithTitle: "Show floating status HUD capsule while dictating",
        target: nil,
        action: nil
    )
    private let muteOutputCheckbox = NSButton(
        checkboxWithTitle: "Mute system audio output while dictating (optional)",
        target: nil,
        action: nil
    )
    private let hfEndpointPopUp = NSPopUpButton(frame: .zero, pullsDown: false)

    private static let preferredContentWidth: CGFloat = 560
    private static let fullContentHeight: CGFloat = 854

    private init() {
        let visibleHeight = NSScreen.main?.visibleFrame.height ?? 900
        let initialHeight = min(Self.fullContentHeight, max(520, visibleHeight - 60))
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: Self.preferredContentWidth, height: initialHeight),
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.minSize = NSSize(width: Self.preferredContentWidth, height: 520)
        window.maxSize = NSSize(width: Self.preferredContentWidth, height: Self.fullContentHeight)
        window.title = "macosAsr Settings"
        window.center()
        super.init(window: window)
        window.delegate = self
        setupContent()
        reloadFromConfig()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func showWindow() {
        hasPresentedWindow = true
        reloadFromConfig()
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }

    func refreshIfVisible() {
        guard window?.isVisible == true else { return }
        reloadFromConfig()
    }

    func windowWillClose(_ notification: Notification) {
        saveHotwordsIfChanged(showStatus: false)
    }

    func textDidChange(_ notification: Notification) {
        isHotwordsDirty = true
    }

    func textDidEndEditing(_ notification: Notification) {
        saveHotwordsIfChanged(showStatus: true)
    }

    // MARK: - UI

    private func setupContent() {
        guard let windowContent = window?.contentView else { return }

        let outerScroll = NSScrollView()
        outerScroll.hasVerticalScroller = true
        outerScroll.autohidesScrollers = true
        outerScroll.drawsBackground = false
        outerScroll.borderType = .noBorder
        outerScroll.translatesAutoresizingMaskIntoConstraints = false
        windowContent.addSubview(outerScroll)
        NSLayoutConstraint.activate([
            outerScroll.topAnchor.constraint(equalTo: windowContent.topAnchor),
            outerScroll.leadingAnchor.constraint(equalTo: windowContent.leadingAnchor),
            outerScroll.trailingAnchor.constraint(equalTo: windowContent.trailingAnchor),
            outerScroll.bottomAnchor.constraint(equalTo: windowContent.bottomAnchor),
        ])

        let contentView = _FlippedSettingsDocumentView(
            frame: NSRect(x: 0, y: 0, width: Self.preferredContentWidth, height: Self.fullContentHeight)
        )
        contentView.translatesAutoresizingMaskIntoConstraints = false
        outerScroll.documentView = contentView
        NSLayoutConstraint.activate([
            contentView.widthAnchor.constraint(equalTo: outerScroll.contentView.widthAnchor),
        ])

        let label = NSTextField(labelWithString: "Recognition language:")
        label.translatesAutoresizingMaskIntoConstraints = false

        languagePopUp.translatesAutoresizingMaskIntoConstraints = false
        for lang in RecognitionLanguage.allCases {
            languagePopUp.addItem(withTitle: lang.displayName)
            languagePopUp.lastItem?.representedObject = lang.rawValue
        }
        languagePopUp.target = self
        languagePopUp.action = #selector(languageChanged(_:))

        let outputLangLabel = NSTextField(labelWithString: "Output language:")
        outputLangLabel.translatesAutoresizingMaskIntoConstraints = false

        outputLanguagePopUp.translatesAutoresizingMaskIntoConstraints = false
        for lang in OutputLanguage.allCases {
            outputLanguagePopUp.addItem(withTitle: lang.displayName)
            outputLanguagePopUp.lastItem?.representedObject = lang.rawValue
        }
        outputLanguagePopUp.target = self
        outputLanguagePopUp.action = #selector(outputLanguageChanged(_:))

        let outputLangHint = NSTextField(
            wrappingLabelWithString: "Applies immediately. When set differently from Recognition language (e.g. Chinese → English / French), translates locally via Qwen3 1.7B while keeping English technical terms verbatim."
        )
        outputLangHint.font = NSFont.systemFont(ofSize: 11)
        outputLangHint.textColor = .secondaryLabelColor
        outputLangHint.translatesAutoresizingMaskIntoConstraints = false

        let advancedTitle = NSTextField(labelWithString: "Advanced dictation settings")
        advancedTitle.font = NSFont.boldSystemFont(ofSize: 13)
        advancedTitle.translatesAutoresizingMaskIntoConstraints = false

        let modelLabel = NSTextField(labelWithString: "ASR model:")
        modelLabel.translatesAutoresizingMaskIntoConstraints = false

        asrModelPopUp.translatesAutoresizingMaskIntoConstraints = false
        for preset in AsrModelPreset.allCases {
            asrModelPopUp.addItem(withTitle: preset.displayName)
            asrModelPopUp.lastItem?.representedObject = preset.rawValue
        }
        asrModelPopUp.target = self
        asrModelPopUp.action = #selector(advancedSettingChanged(_:))

        let vadLabel = NSTextField(labelWithString: "Sentence end wait:")
        vadLabel.translatesAutoresizingMaskIntoConstraints = false

        vadEndSilencePopUp.translatesAutoresizingMaskIntoConstraints = false
        for preset in VadEndSilencePreset.allCases {
            vadEndSilencePopUp.addItem(withTitle: preset.displayName)
            vadEndSilencePopUp.lastItem?.representedObject = preset.rawValue
        }
        vadEndSilencePopUp.target = self
        vadEndSilencePopUp.action = #selector(advancedSettingChanged(_:))

        let partialLabel = NSTextField(labelWithString: "Live text refresh:")
        partialLabel.translatesAutoresizingMaskIntoConstraints = false

        partialIntervalPopUp.translatesAutoresizingMaskIntoConstraints = false
        for preset in PartialIntervalPreset.allCases {
            partialIntervalPopUp.addItem(withTitle: preset.displayName)
            partialIntervalPopUp.lastItem?.representedObject = preset.rawValue
        }
        partialIntervalPopUp.target = self
        partialIntervalPopUp.action = #selector(advancedSettingChanged(_:))

        let hint = NSTextField(wrappingLabelWithString: "Sentence end wait and live text refresh apply immediately. Changing the ASR model requires restarting the app.")
        hint.font = NSFont.systemFont(ofSize: 11)
        hint.textColor = .secondaryLabelColor
        hint.translatesAutoresizingMaskIntoConstraints = false

        let contextTitle = NSTextField(labelWithString: "Accuracy & context")
        contextTitle.font = NSFont.boldSystemFont(ofSize: 13)
        contextTitle.translatesAutoresizingMaskIntoConstraints = false

        let hotwordsLabel = NSTextField(labelWithString: "Custom hotwords / terms (comma or newline separated):")
        hotwordsLabel.font = NSFont.systemFont(ofSize: 12)
        hotwordsLabel.translatesAutoresizingMaskIntoConstraints = false

        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = true
        scrollView.borderType = .bezelBorder
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        let initialTextWidth = Self.preferredContentWidth - 48
        hotwordsTextView.frame = NSRect(x: 0, y: 0, width: initialTextWidth, height: 80)
        hotwordsTextView.minSize = NSSize(width: 0, height: 80)
        hotwordsTextView.maxSize = NSSize(
            width: CGFloat.greatestFiniteMagnitude,
            height: CGFloat.greatestFiniteMagnitude
        )
        hotwordsTextView.isVerticallyResizable = true
        hotwordsTextView.isHorizontallyResizable = false
        hotwordsTextView.isEditable = true
        hotwordsTextView.isSelectable = true
        hotwordsTextView.isRichText = false
        hotwordsTextView.importsGraphics = false
        hotwordsTextView.allowsUndo = true
        hotwordsTextView.font = NSFont.systemFont(ofSize: 12)
        hotwordsTextView.textColor = .textColor
        hotwordsTextView.drawsBackground = true
        hotwordsTextView.backgroundColor = .textBackgroundColor
        hotwordsTextView.isAutomaticQuoteSubstitutionEnabled = false
        hotwordsTextView.isAutomaticDashSubstitutionEnabled = false
        hotwordsTextView.isAutomaticTextReplacementEnabled = false
        hotwordsTextView.textContainerInset = NSSize(width: 4, height: 6)
        hotwordsTextView.textContainer?.containerSize = NSSize(
            width: initialTextWidth,
            height: CGFloat.greatestFiniteMagnitude
        )
        hotwordsTextView.textContainer?.widthTracksTextView = true
        hotwordsTextView.autoresizingMask = [.width]
        hotwordsTextView.delegate = self
        scrollView.documentView = hotwordsTextView

        let applyHotwordsButton = NSButton(title: "Save & Apply", target: self, action: #selector(applyHotwordsClicked))
        applyHotwordsButton.bezelStyle = .rounded
        applyHotwordsButton.translatesAutoresizingMaskIntoConstraints = false

        let resetHotwordsButton = NSButton(title: "Reset Defaults", target: self, action: #selector(resetHotwordsClicked))
        resetHotwordsButton.bezelStyle = .rounded
        resetHotwordsButton.translatesAutoresizingMaskIntoConstraints = false

        hotwordsStatusLabel.font = NSFont.systemFont(ofSize: 11)
        hotwordsStatusLabel.textColor = .secondaryLabelColor
        hotwordsStatusLabel.translatesAutoresizingMaskIntoConstraints = false

        let oralPolishLabel = NSTextField(labelWithString: "Oral polish:")
        oralPolishLabel.translatesAutoresizingMaskIntoConstraints = false

        oralPolishPopUp.translatesAutoresizingMaskIntoConstraints = false
        for preset in OralPolishPreset.allCases {
            oralPolishPopUp.addItem(withTitle: preset.displayName)
            oralPolishPopUp.lastItem?.representedObject = preset.rawValue
        }
        oralPolishPopUp.target = self
        oralPolishPopUp.action = #selector(oralPolishChanged(_:))

        let oralPolishHint = NSTextField(
            wrappingLabelWithString: "Applies at sentence end to clean fillers, stutters, and punctuation while strictly keeping all English terms and numbers. Off uses 0 extra RAM; Local LLM loads ~1 GB on demand and frees it when turned off."
        )
        oralPolishHint.font = NSFont.systemFont(ofSize: 11)
        oralPolishHint.textColor = .secondaryLabelColor
        oralPolishHint.translatesAutoresizingMaskIntoConstraints = false

        unitCheckbox.target = self
        unitCheckbox.action = #selector(unitNormalizationToggled(_:))
        unitCheckbox.toolTip = "Applies at sentence end, even with oral polish off. Leaves live previews unchanged."
        unitCheckbox.translatesAutoresizingMaskIntoConstraints = false

        screenContextCheckbox.target = self
        screenContextCheckbox.action = #selector(screenContextToggled(_:))
        screenContextCheckbox.translatesAutoresizingMaskIntoConstraints = false

        let screenContextHint = NSTextField(
            wrappingLabelWithString: "Off by default. When enabled, reads active window title and up to 120 chars before the cursor at ⌥Z start (local only, never logged, automatically skips password fields)."
        )
        screenContextHint.font = NSFont.systemFont(ofSize: 11)
        screenContextHint.textColor = .secondaryLabelColor
        screenContextHint.translatesAutoresizingMaskIntoConstraints = false

        hudCheckbox.target = self
        hudCheckbox.action = #selector(hudToggled(_:))
        hudCheckbox.translatesAutoresizingMaskIntoConstraints = false

        let hudHint = NSTextField(
            wrappingLabelWithString: "Non-activating obsidian glass capsule that appears slightly above the cursor on whichever display you start from. Drag freely across displays (double-click to re-anchor near cursor); never steals focus."
        )
        hudHint.font = NSFont.systemFont(ofSize: 11)
        hudHint.textColor = .secondaryLabelColor
        hudHint.translatesAutoresizingMaskIntoConstraints = false

        // 1B 可选开关：听写期间通过 CoreAudio 临时静音系统外放，结束自动恢复原静音状态。
        muteOutputCheckbox.target = self
        muteOutputCheckbox.action = #selector(muteOutputToggled(_:))
        muteOutputCheckbox.translatesAutoresizingMaskIntoConstraints = false

        let muteOutputHint = NSTextField(
            wrappingLabelWithString: "Off by default. Automatically mutes Mac audio output while dictating to prevent speaker bleed, then restores your exact previous mute state when dictation ends (skips if already muted or unsupported)."
        )
        muteOutputHint.font = NSFont.systemFont(ofSize: 11)
        muteOutputHint.textColor = .secondaryLabelColor
        muteOutputHint.translatesAutoresizingMaskIntoConstraints = false

        let hfEndpointLabel = NSTextField(labelWithString: "Model download source:")
        hfEndpointLabel.translatesAutoresizingMaskIntoConstraints = false

        hfEndpointPopUp.translatesAutoresizingMaskIntoConstraints = false
        for preset in HfEndpointPreset.allCases {
            hfEndpointPopUp.addItem(withTitle: preset.displayName)
            hfEndpointPopUp.lastItem?.representedObject = preset.rawValue
        }
        hfEndpointPopUp.target = self
        hfEndpointPopUp.action = #selector(hfEndpointChanged(_:))

        for view in [
            label, languagePopUp, outputLangLabel, outputLanguagePopUp, outputLangHint,
            advancedTitle, modelLabel, asrModelPopUp,
            vadLabel, vadEndSilencePopUp, partialLabel, partialIntervalPopUp, hint,
            contextTitle, hotwordsLabel, scrollView, applyHotwordsButton,
            resetHotwordsButton, hotwordsStatusLabel, oralPolishLabel, oralPolishPopUp,
            oralPolishHint, unitCheckbox, screenContextCheckbox, screenContextHint, hudCheckbox, hudHint,
            muteOutputCheckbox, muteOutputHint, hfEndpointLabel, hfEndpointPopUp,
        ] {
            contentView.addSubview(view)
        }

        NSLayoutConstraint.activate([
            label.topAnchor.constraint(equalTo: contentView.topAnchor, constant: 20),
            label.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            label.widthAnchor.constraint(equalToConstant: 145),

            languagePopUp.centerYAnchor.constraint(equalTo: label.centerYAnchor),
            languagePopUp.leadingAnchor.constraint(equalTo: label.trailingAnchor, constant: 16),
            languagePopUp.widthAnchor.constraint(equalToConstant: 200),

            outputLangLabel.topAnchor.constraint(equalTo: label.bottomAnchor, constant: 14),
            outputLangLabel.leadingAnchor.constraint(equalTo: label.leadingAnchor),
            outputLangLabel.widthAnchor.constraint(equalTo: label.widthAnchor),

            outputLanguagePopUp.centerYAnchor.constraint(equalTo: outputLangLabel.centerYAnchor),
            outputLanguagePopUp.leadingAnchor.constraint(equalTo: languagePopUp.leadingAnchor),
            outputLanguagePopUp.widthAnchor.constraint(equalTo: languagePopUp.widthAnchor),

            outputLangHint.topAnchor.constraint(equalTo: outputLangLabel.bottomAnchor, constant: 6),
            outputLangHint.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            outputLangHint.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),

            advancedTitle.topAnchor.constraint(equalTo: outputLangHint.bottomAnchor, constant: 18),
            advancedTitle.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),

            modelLabel.topAnchor.constraint(equalTo: advancedTitle.bottomAnchor, constant: 14),
            modelLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            modelLabel.widthAnchor.constraint(equalTo: label.widthAnchor),

            asrModelPopUp.centerYAnchor.constraint(equalTo: modelLabel.centerYAnchor),
            asrModelPopUp.leadingAnchor.constraint(equalTo: modelLabel.trailingAnchor, constant: 16),
            asrModelPopUp.widthAnchor.constraint(equalToConstant: 260),

            vadLabel.topAnchor.constraint(equalTo: modelLabel.bottomAnchor, constant: 14),
            vadLabel.leadingAnchor.constraint(equalTo: modelLabel.leadingAnchor),
            vadLabel.widthAnchor.constraint(equalTo: label.widthAnchor),

            vadEndSilencePopUp.centerYAnchor.constraint(equalTo: vadLabel.centerYAnchor),
            vadEndSilencePopUp.leadingAnchor.constraint(equalTo: asrModelPopUp.leadingAnchor),
            vadEndSilencePopUp.widthAnchor.constraint(equalTo: asrModelPopUp.widthAnchor),

            partialLabel.topAnchor.constraint(equalTo: vadLabel.bottomAnchor, constant: 14),
            partialLabel.leadingAnchor.constraint(equalTo: vadLabel.leadingAnchor),
            partialLabel.widthAnchor.constraint(equalTo: label.widthAnchor),

            partialIntervalPopUp.centerYAnchor.constraint(equalTo: partialLabel.centerYAnchor),
            partialIntervalPopUp.leadingAnchor.constraint(equalTo: vadEndSilencePopUp.leadingAnchor),
            partialIntervalPopUp.widthAnchor.constraint(equalTo: asrModelPopUp.widthAnchor),

            hint.topAnchor.constraint(equalTo: partialLabel.bottomAnchor, constant: 14),
            hint.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            hint.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),

            contextTitle.topAnchor.constraint(equalTo: hint.bottomAnchor, constant: 20),
            contextTitle.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),

            hotwordsLabel.topAnchor.constraint(equalTo: contextTitle.bottomAnchor, constant: 10),
            hotwordsLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            hotwordsLabel.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),

            scrollView.topAnchor.constraint(equalTo: hotwordsLabel.bottomAnchor, constant: 6),
            scrollView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            scrollView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),
            scrollView.heightAnchor.constraint(equalToConstant: 82),

            applyHotwordsButton.topAnchor.constraint(equalTo: scrollView.bottomAnchor, constant: 8),
            applyHotwordsButton.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),

            resetHotwordsButton.centerYAnchor.constraint(equalTo: applyHotwordsButton.centerYAnchor),
            resetHotwordsButton.leadingAnchor.constraint(equalTo: applyHotwordsButton.trailingAnchor, constant: 8),

            hotwordsStatusLabel.centerYAnchor.constraint(equalTo: applyHotwordsButton.centerYAnchor),
            hotwordsStatusLabel.leadingAnchor.constraint(equalTo: resetHotwordsButton.trailingAnchor, constant: 12),
            hotwordsStatusLabel.trailingAnchor.constraint(lessThanOrEqualTo: contentView.trailingAnchor, constant: -24),

            oralPolishLabel.topAnchor.constraint(equalTo: applyHotwordsButton.bottomAnchor, constant: 16),
            oralPolishLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            oralPolishLabel.widthAnchor.constraint(equalTo: label.widthAnchor),

            oralPolishPopUp.centerYAnchor.constraint(equalTo: oralPolishLabel.centerYAnchor),
            oralPolishPopUp.leadingAnchor.constraint(equalTo: asrModelPopUp.leadingAnchor),
            oralPolishPopUp.widthAnchor.constraint(equalTo: asrModelPopUp.widthAnchor),

            oralPolishHint.topAnchor.constraint(equalTo: oralPolishLabel.bottomAnchor, constant: 6),
            oralPolishHint.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            oralPolishHint.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),

            unitCheckbox.topAnchor.constraint(equalTo: oralPolishHint.bottomAnchor, constant: 14),
            unitCheckbox.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            unitCheckbox.trailingAnchor.constraint(lessThanOrEqualTo: contentView.trailingAnchor, constant: -24),

            screenContextCheckbox.topAnchor.constraint(equalTo: unitCheckbox.bottomAnchor, constant: 14),
            screenContextCheckbox.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),

            screenContextHint.topAnchor.constraint(equalTo: screenContextCheckbox.bottomAnchor, constant: 4),
            screenContextHint.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 42),
            screenContextHint.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),

            hudCheckbox.topAnchor.constraint(equalTo: screenContextHint.bottomAnchor, constant: 12),
            hudCheckbox.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),

            hudHint.topAnchor.constraint(equalTo: hudCheckbox.bottomAnchor, constant: 4),
            hudHint.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 42),
            hudHint.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),

            muteOutputCheckbox.topAnchor.constraint(equalTo: hudHint.bottomAnchor, constant: 12),
            muteOutputCheckbox.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),

            muteOutputHint.topAnchor.constraint(equalTo: muteOutputCheckbox.bottomAnchor, constant: 4),
            muteOutputHint.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 42),
            muteOutputHint.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -24),

            hfEndpointLabel.topAnchor.constraint(equalTo: muteOutputHint.bottomAnchor, constant: 14),
            hfEndpointLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 24),
            hfEndpointLabel.widthAnchor.constraint(equalTo: label.widthAnchor),

            hfEndpointPopUp.centerYAnchor.constraint(equalTo: hfEndpointLabel.centerYAnchor),
            hfEndpointPopUp.leadingAnchor.constraint(equalTo: asrModelPopUp.leadingAnchor),
            hfEndpointPopUp.widthAnchor.constraint(equalTo: asrModelPopUp.widthAnchor),
            hfEndpointPopUp.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -24),
        ])
    }

    private func reloadFromConfig() {
        let current = ConfigManager.shared.language
        var selectedLanguage = false
        for i in 0 ..< languagePopUp.numberOfItems {
            if let value = languagePopUp.item(at: i)?.representedObject as? String, value == current {
                languagePopUp.selectItem(at: i)
                selectedLanguage = true
                break
            }
        }
        if !selectedLanguage {
            languagePopUp.selectItem(at: 0)
        }

        selectPopup(outputLanguagePopUp, value: ConfigManager.shared.outputLanguage)
        selectPopup(asrModelPopUp, value: ConfigManager.shared.asrModel)
        selectPopup(vadEndSilencePopUp, value: ConfigManager.shared.vadEndSilenceSeconds)
        selectPopup(partialIntervalPopUp, value: ConfigManager.shared.partialIntervalSeconds)
        hotwordsTextView.string = ConfigManager.shared.customHotwords
        isHotwordsDirty = false
        hotwordsStatusLabel.stringValue = "Applies immediately without restart"
        selectPopup(
            oralPolishPopUp,
            value: ConfigManager.shared.oralPolishEnabled ? OralPolishPreset.localLLM.rawValue : OralPolishPreset.off.rawValue
        )
        unitCheckbox.state = ConfigManager.shared.unitNormalizationEnabled ? .on : .off
        screenContextCheckbox.state = ConfigManager.shared.screenContextEnabled ? .on : .off
        hudCheckbox.state = ConfigManager.shared.hudEnabled ? .on : .off
        muteOutputCheckbox.state = ConfigManager.shared.muteOutputWhileDictating ? .on : .off
        selectPopup(hfEndpointPopUp, value: ConfigManager.shared.hfEndpointMode)
    }

    @objc private func languageChanged(_ sender: NSPopUpButton) {
        guard let language = sender.selectedItem?.representedObject as? String else { return }
        do {
            try ConfigManager.shared.saveLanguage(language)
            DaemonManager.shared.pushRuntimeDictationSettings()
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    @objc private func outputLanguageChanged(_ sender: NSPopUpButton) {
        guard let outputLanguage = sender.selectedItem?.representedObject as? String else { return }
        do {
            try ConfigManager.shared.saveOutputLanguage(outputLanguage)
            DaemonManager.shared.pushRuntimeDictationSettings()
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    @objc private func advancedSettingChanged(_ sender: NSPopUpButton) {
        guard
            let asrModel = asrModelPopUp.selectedItem?.representedObject as? String,
            let partial = partialIntervalPopUp.selectedItem?.representedObject as? Double,
            let vad = vadEndSilencePopUp.selectedItem?.representedObject as? Double
        else { return }
        do {
            try ConfigManager.shared.saveAdvancedDictationSettings(
                asrModel: asrModel,
                partialIntervalSeconds: partial,
                vadEndSilenceSeconds: vad
            )
            DaemonManager.shared.pushRuntimeDictationSettings()
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    @objc private func applyHotwordsClicked() {
        saveHotwords(hotwordsTextView.string, showStatus: true)
    }

    @objc private func resetHotwordsClicked() {
        hotwordsTextView.string = AppConfig.defaultCustomHotwords
        saveHotwords(AppConfig.defaultCustomHotwords, showStatus: true)
    }

    @objc private func oralPolishChanged(_ sender: NSPopUpButton) {
        guard let raw = sender.selectedItem?.representedObject as? String,
              let preset = OralPolishPreset(rawValue: raw)
        else { return }
        do {
            try ConfigManager.shared.saveOralPolishEnabled(preset.isEnabled)
            DaemonManager.shared.pushRuntimeDictationSettings()
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    @objc private func unitNormalizationToggled(_ sender: NSButton) {
        do {
            try ConfigManager.shared.saveUnitNormalizationEnabled(sender.state == .on)
            DaemonManager.shared.pushRuntimeDictationSettings()
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            sender.state = ConfigManager.shared.unitNormalizationEnabled ? .on : .off
        }
    }

    @objc private func screenContextToggled(_ sender: NSButton) {
        let enabled = sender.state == .on
        do {
            try ConfigManager.shared.saveScreenContextEnabled(enabled)
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    @objc private func hudToggled(_ sender: NSButton) {
        let enabled = sender.state == .on
        do {
            try ConfigManager.shared.saveHudEnabled(enabled)
            FloatingHUDController.shared.setEnabled(enabled)
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    @objc private func muteOutputToggled(_ sender: NSButton) {
        let enabled = sender.state == .on
        do {
            try ConfigManager.shared.saveMuteOutputWhileDictating(enabled)
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    @objc private func hfEndpointChanged(_ sender: NSPopUpButton) {
        guard let mode = sender.selectedItem?.representedObject as? String else { return }
        do {
            try ConfigManager.shared.saveHfEndpointMode(mode)
            DaemonManager.shared.pushRuntimeDictationSettings()
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            reloadFromConfig()
        }
    }

    private func saveHotwordsIfChanged(showStatus: Bool) {
        guard hasPresentedWindow && isHotwordsDirty else { return }
        let trimmed = hotwordsTextView.string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed != ConfigManager.shared.customHotwords else {
            isHotwordsDirty = false
            return
        }
        saveHotwords(trimmed, showStatus: showStatus)
    }

    private func saveHotwords(_ raw: String, showStatus: Bool) {
        do {
            try ConfigManager.shared.saveCustomHotwords(raw)
            isHotwordsDirty = false
            DaemonManager.shared.pushRuntimeDictationSettings()
            if showStatus {
                hotwordsStatusLabel.stringValue = "Saved & applied immediately"
            }
        } catch {
            AppLogger.log("config_save_failed \(error.localizedDescription)", level: "ERROR")
            if showStatus {
                hotwordsStatusLabel.stringValue = "Save failed"
            }
        }
    }

    private func selectPopup(_ popup: NSPopUpButton, value: Double) {
        for i in 0 ..< popup.numberOfItems {
            if let itemValue = popup.item(at: i)?.representedObject as? Double,
               abs(itemValue - value) < 0.0001 {
                popup.selectItem(at: i)
                return
            }
        }
        popup.selectItem(at: 0)
    }

    private func selectPopup(_ popup: NSPopUpButton, value: String) {
        for i in 0 ..< popup.numberOfItems {
            if let itemValue = popup.item(at: i)?.representedObject as? String,
               itemValue == value {
                popup.selectItem(at: i)
                return
            }
        }
        popup.selectItem(at: 0)
    }
}

private final class _FlippedSettingsDocumentView: NSView {
    override var isFlipped: Bool { true }
}

/// Plain-text editor supporting ⌘V / ⌘C / ⌘X / ⌘A / ⌘Z / ⌘⇧Z and right-click Paste
/// reliably inside an `.accessory` (LSUIElement) menu-bar app, always stripping rich-text styles.
final class EditablePlainTextView: NSTextView {
    /// Isolated pasteboard hook used strictly by automated self-tests so user clipboard is untouched.
    var pasteboardForTesting: NSPasteboard?

    override func paste(_ sender: Any?) {
        if let pb = pasteboardForTesting {
            if let text = pb.string(forType: .string) {
                insertText(text, replacementRange: selectedRange())
            }
            return
        }
        super.pasteAsPlainText(sender)
    }

    override func pasteAsPlainText(_ sender: Any?) {
        if pasteboardForTesting != nil {
            paste(sender)
            return
        }
        super.pasteAsPlainText(sender)
    }

    override func copy(_ sender: Any?) {
        if let pb = pasteboardForTesting {
            let range = selectedRange()
            guard range.length > 0 else { return }
            let selected = (string as NSString).substring(with: range)
            pb.clearContents()
            pb.setString(selected, forType: .string)
            return
        }
        super.copy(sender)
    }

    override func cut(_ sender: Any?) {
        if pasteboardForTesting != nil {
            let range = selectedRange()
            guard range.length > 0 else { return }
            copy(sender)
            insertText("", replacementRange: range)
            return
        }
        super.cut(sender)
    }

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        guard event.type == .keyDown,
              let window,
              window.firstResponder === self
        else {
            return super.performKeyEquivalent(with: event)
        }
        let flags = event.modifierFlags
            .intersection(.deviceIndependentFlagsMask)
            .subtracting([.numericPad, .function, .capsLock])
        guard let key = Self.commandLetter(for: event) else {
            return super.performKeyEquivalent(with: event)
        }

        if flags == .command {
            switch key {
            case "v" where isEditable:
                paste(nil)
                return true
            case "c":
                copy(nil)
                return true
            case "x" where isEditable:
                cut(nil)
                return true
            case "a":
                selectAll(nil)
                return true
            case "z" where isEditable:
                undoManager?.undo()
                return true
            default:
                break
            }
        } else if (flags == [.command, .shift] || flags == [.command, .option, .shift]),
                  key == "v",
                  isEditable
        {
            pasteAsPlainText(nil)
            return true
        } else if flags == [.command, .shift], key == "z", isEditable {
            undoManager?.redo()
            return true
        }
        return super.performKeyEquivalent(with: event)
    }

    private static func commandLetter(for event: NSEvent) -> String? {
        if let chars = event.charactersIgnoringModifiers?.lowercased(),
           chars.count == 1,
           let scalar = chars.unicodeScalars.first,
           scalar.isASCII
        {
            return chars
        }
        switch event.keyCode {
        case 0: return "a" // kVK_ANSI_A
        case 6: return "z" // kVK_ANSI_Z
        case 7: return "x" // kVK_ANSI_X
        case 8: return "c" // kVK_ANSI_C
        case 9: return "v" // kVK_ANSI_V
        default: return nil
        }
    }
}
