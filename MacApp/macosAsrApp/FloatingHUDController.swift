import Cocoa

/// Screen geometry snapshot for deterministic, testable multi-display HUD layout.
struct HUDScreenBounds: Equatable {
    let frame: CGRect
    let visibleFrame: CGRect
}

enum HUDGrowthDirection: Equatable {
    case upward
    case downward
}

struct HUDRollingDraftGeometry: Equatable {
    let labelFrame: CGRect
    let animationStartY: CGFloat?
}

/// Line-by-line vertical rolling viewport geometry (teleprompter / Live Captions style).
/// Keeps lines 1–2 stationary while speaking, then slides smoothly upward by one line height
/// whenever wrapped text grows onto line 3, 4, ... with zero horizontal character crawling.
enum HUDRollingDraftLayout {
    static let lineHeight: CGFloat = 19.0
    static let visibleLines: Int = 2
    static let viewportHeight: CGFloat = lineHeight * CGFloat(visibleLines)

    static func normalize(_ raw: String) -> String {
        raw
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }

    static func geometry(
        contentHeight: CGFloat,
        previousContentHeight: CGFloat,
        viewportWidth: CGFloat,
        viewportHeight: CGFloat = HUDRollingDraftLayout.viewportHeight
    ) -> HUDRollingDraftGeometry {
        let clampedHeight = max(0, ceil(contentHeight))
        let targetY = max(0, viewportHeight - clampedHeight)
        let frame = CGRect(x: 0, y: targetY, width: viewportWidth, height: clampedHeight)
        let startY: CGFloat?
        if clampedHeight > viewportHeight && previousContentHeight > 0 && clampedHeight > previousContentHeight {
            let delta = clampedHeight - max(viewportHeight, previousContentHeight)
            startY = delta > 0.5 ? -delta : nil
        } else {
            startY = nil
        }
        return HUDRollingDraftGeometry(labelFrame: frame, animationStartY: startY)
    }
}

/// Pure multi-display geometry helpers for mouse-anchored HUD placement and
/// seamless cross-display dragging (no invisible single-screen "glass walls").
enum HUDMultiScreenLayout {
    static let defaultVerticalGap: CGFloat = 26
    static let defaultEdgeMargin: CGFloat = 12

    /// Returns the display containing `point`, or the nearest display if `point` lies on a boundary/notch.
    static func screen(for point: CGPoint, screens: [HUDScreenBounds]) -> HUDScreenBounds? {
        if let containing = screens.first(where: { $0.frame.contains(point) }) {
            return containing
        }
        return screens.min { lhs, rhs in
            squaredDistance(from: point, to: lhs.frame) < squaredDistance(from: point, to: rhs.frame)
        }
    }

    /// Places the pill centered horizontally on `mouse` and slightly above it.
    /// Automatically flips below `mouse` if near the top edge (e.g., menu bar) and clamps inside the target screen.
    static func anchoredPillOrigin(
        near mouse: CGPoint,
        pillSize: CGSize,
        screens: [HUDScreenBounds],
        verticalGap: CGFloat = defaultVerticalGap,
        edgeMargin: CGFloat = defaultEdgeMargin
    ) -> CGPoint {
        guard let target = screen(for: mouse, screens: screens) else {
            return CGPoint(
                x: round(mouse.x - pillSize.width / 2.0),
                y: round(mouse.y + verticalGap)
            )
        }
        let visible = target.visibleFrame
        let minX = visible.minX + edgeMargin
        let maxX = max(minX, visible.maxX - pillSize.width - edgeMargin)
        let minY = visible.minY + edgeMargin
        let maxY = max(minY, visible.maxY - pillSize.height - edgeMargin)

        let rawX = mouse.x - pillSize.width / 2.0
        let clampedX = min(max(rawX, minX), maxX)

        let aboveY = mouse.y + verticalGap
        let preferredY: CGFloat
        if aboveY + pillSize.height <= visible.maxY - edgeMargin {
            preferredY = aboveY
        } else {
            preferredY = mouse.y - verticalGap - pillSize.height
        }
        let clampedY = min(max(preferredY, minY), maxY)
        return CGPoint(x: round(clampedX), y: round(clampedY))
    }

    /// Computes free 1:1 panel origin during dragging without clamping across shared display seams.
    static func draggedPanelOrigin(
        startPanelOrigin: CGPoint,
        startMouse: CGPoint,
        currentMouse: CGPoint
    ) -> CGPoint {
        CGPoint(
            x: round(startPanelOrigin.x + (currentMouse.x - startMouse.x)),
            y: round(startPanelOrigin.y + (currentMouse.y - startMouse.y))
        )
    }

    /// Settles a pill cleanly inside the display where the drag/resize ended (prefers pill center, then mouse).
    static func settledPillOrigin(
        pillOrigin: CGPoint,
        pillSize: CGSize,
        mouse: CGPoint?,
        screens: [HUDScreenBounds],
        edgeMargin: CGFloat = defaultEdgeMargin
    ) -> CGPoint {
        let pillCenter = CGPoint(
            x: pillOrigin.x + pillSize.width / 2.0,
            y: pillOrigin.y + pillSize.height / 2.0
        )
        let target: HUDScreenBounds?
        if let byCenter = screens.first(where: { $0.frame.contains(pillCenter) }) {
            target = byCenter
        } else if let mouse, let byMouse = screen(for: mouse, screens: screens) {
            target = byMouse
        } else {
            target = screen(for: pillCenter, screens: screens)
        }
        guard let visible = target?.visibleFrame else {
            return CGPoint(x: round(pillOrigin.x), y: round(pillOrigin.y))
        }
        let minX = visible.minX + edgeMargin
        let maxX = max(minX, visible.maxX - pillSize.width - edgeMargin)
        let minY = visible.minY + edgeMargin
        let maxY = max(minY, visible.maxY - pillSize.height - edgeMargin)

        let clampedX = min(max(pillOrigin.x, minX), maxX)
        let clampedY = min(max(pillOrigin.y, minY), maxY)
        return CGPoint(x: round(clampedX), y: round(clampedY))
    }

    /// Anchors an expanding/collapsing pill along its horizontal center and fixed edge
    /// (bottom edge when above cursor so upward expansion never covers the input box below;
    /// top edge when flipped below cursor near the menu bar).
    static func anchoredResizedPillOrigin(
        anchorCenterX: CGFloat,
        anchorEdgeY: CGFloat,
        growthDirection: HUDGrowthDirection,
        pillSize: CGSize,
        screens: [HUDScreenBounds],
        edgeMargin: CGFloat = defaultEdgeMargin
    ) -> CGPoint {
        let rawOrigin = CGPoint(
            x: anchorCenterX - pillSize.width / 2.0,
            y: growthDirection == .upward ? anchorEdgeY : (anchorEdgeY - pillSize.height)
        )
        let probePoint = CGPoint(
            x: anchorCenterX,
            y: growthDirection == .upward ? (anchorEdgeY + pillSize.height / 2.0) : (anchorEdgeY - pillSize.height / 2.0)
        )
        return settledPillOrigin(
            pillOrigin: rawOrigin,
            pillSize: pillSize,
            mouse: probePoint,
            screens: screens,
            edgeMargin: edgeMargin
        )
    }

    /// Converts an AppKit global pill rect (bottom-left primary origin) into Quartz top-left coordinates.
    static func quartzHitRect(
        forAppKitPillFrame pillGlobal: CGRect,
        primaryScreenHeight: CGFloat,
        expand: CGFloat = 4
    ) -> CGRect {
        CGRect(
            x: pillGlobal.minX,
            y: primaryScreenHeight - pillGlobal.maxY,
            width: pillGlobal.width,
            height: pillGlobal.height
        ).insetBy(dx: -expand, dy: -expand)
    }

    private static func squaredDistance(from point: CGPoint, to rect: CGRect) -> CGFloat {
        let dx: CGFloat
        if point.x < rect.minX {
            dx = rect.minX - point.x
        } else if point.x > rect.maxX {
            dx = point.x - rect.maxX
        } else {
            dx = 0
        }
        let dy: CGFloat
        if point.y < rect.minY {
            dy = rect.minY - point.y
        } else if point.y > rect.maxY {
            dy = point.y - rect.maxY
        } else {
            dy = 0
        }
        return dx * dx + dy * dy
    }
}

/// Product-grade, non-activating, draggable floating status HUD capsule.
/// Renders a dark-obsidian frosted glass pill with soft ambient shadow,
/// live acoustic waveform bars, and smooth cross-display drag without ever stealing focus.
final class FloatingHUDController {
    static let shared = FloatingHUDController()

    enum Presentation: Equatable {
        case hidden
        case downloading(progress: Double)
        case starting
        case listening(speaking: Bool)
        case polishing
        case finishing
        case calibrating
        case calibrationDone
        case calibrationFailed(String)
        case recoveryNotice(message: String, canCopy: Bool)
    }

    var onCopyRecovery: (() -> Void)?
    var onDismissRecovery: (() -> Void)?

    private let panel: _NonActivatingHUDPanel
    private let rootView: _HUDRootView
    private let shadowLayer = CALayer()
    private let pillContainer = NSView()
    private let effectView = NSVisualEffectView()
    private let tintLayer = CAGradientLayer()
    private let glossLayer = CAGradientLayer()
    private let borderLayer = CALayer()

    private let gripView = _DragGripView()
    private let beaconView = _StatusBeaconView()
    private let meterView = _WaveformView()
    private let progressView = _PillProgressView()
    private let label = NSTextField(labelWithString: "")
    private let routeBadgeView = NSView()
    private let routeBadgeLabel = NSTextField(labelWithString: "")
    private let dividerLayer = CALayer()
    private let draftClipView = NSView()
    private let draftPreviewLabel = NSTextField(wrappingLabelWithString: "")
    private let recoveryCopyButton = _NonActivatingHUDButton(title: "Copy")
    private let recoveryDismissButton = _NonActivatingHUDButton(title: "×")

    private var presentation: Presentation = .hidden
    private var draftPreviewText: String?
    private var lastDraftContentHeight: CGFloat = 0
    private var animationTimer: Timer?
    private var autoHideWorkItem: DispatchWorkItem?
    private var targetLevel: CGFloat = 0
    private var smoothedLevel: CGFloat = 0
    private var phase: CGFloat = 0
    private var isDragging = false
    private var sessionAnchorCenterX: CGFloat?
    private var sessionAnchorEdgeY: CGFloat?
    private var sessionGrowthDirection: HUDGrowthDirection = .upward
    private var dragStartPanelOrigin: NSPoint?
    private var dragStartMouse: NSPoint?

    // Thread-safe hit rect in Quartz global display coordinates for GlobalHotkeyMonitor.
    private let hitRectLock = NSLock()
    private var quartzHitRect: CGRect?

    private let compactPillHeight: CGFloat = 32
    private let expandedPillHeight: CGFloat = 82
    private let expandedPillWidth: CGFloat = 300
    private let shadowInsetX: CGFloat = 18
    private let shadowInsetTop: CGFloat = 12
    private let shadowInsetBottom: CGFloat = 22
    private let minPillWidth: CGFloat = 136
    private let maxPillWidth: CGFloat = 310

    private static let legacySavedCenterXKey = "macosAsr.hudCenterX"
    private static let legacySavedCenterYKey = "macosAsr.hudCenterY"

    private init() {
        let initialPillSize = NSSize(width: 156, height: compactPillHeight)
        let initialPanelSize = NSSize(
            width: initialPillSize.width + shadowInsetX * 2,
            height: initialPillSize.height + shadowInsetTop + shadowInsetBottom
        )

        panel = _NonActivatingHUDPanel(
            contentRect: NSRect(origin: .zero, size: initialPanelSize),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isFloatingPanel = true
        panel.becomesKeyOnlyIfNeeded = true
        panel.hidesOnDeactivate = false
        panel.ignoresMouseEvents = false
        panel.isMovableByWindowBackground = false
        panel.level = .statusBar
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.alphaValue = 0
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]

        rootView = _HUDRootView(frame: NSRect(origin: .zero, size: initialPanelSize))
        rootView.wantsLayer = true
        rootView.layer?.masksToBounds = false

        // Soft ambient floating shadow rendered cleanly on a dedicated backing layer.
        shadowLayer.backgroundColor = NSColor(calibratedWhite: 0.04, alpha: 0.92).cgColor
        shadowLayer.cornerRadius = compactPillHeight / 2.0
        shadowLayer.shadowColor = NSColor.black.cgColor
        shadowLayer.shadowOpacity = 0.34
        shadowLayer.shadowRadius = 11
        shadowLayer.shadowOffset = CGSize(width: 0, height: -4)
        rootView.layer?.addSublayer(shadowLayer)

        pillContainer.wantsLayer = true
        pillContainer.layer?.cornerRadius = compactPillHeight / 2.0
        pillContainer.layer?.masksToBounds = true

        // Force dark-obsidian glass so the capsule stays crisp on both Light and Dark themes.
        effectView.appearance = NSAppearance(named: .darkAqua)
        effectView.material = .hudWindow
        effectView.state = .active
        effectView.blendingMode = .behindWindow
        effectView.wantsLayer = true
        effectView.layer?.cornerRadius = compactPillHeight / 2.0
        effectView.layer?.masksToBounds = true

        // Deep obsidian glass gradient tint + subtle top specular highlight.
        tintLayer.colors = [
            NSColor(calibratedRed: 0.11, green: 0.12, blue: 0.15, alpha: 0.86).cgColor,
            NSColor(calibratedRed: 0.06, green: 0.07, blue: 0.09, alpha: 0.92).cgColor,
        ]
        tintLayer.startPoint = CGPoint(x: 0.5, y: 1.0)
        tintLayer.endPoint = CGPoint(x: 0.5, y: 0.0)
        effectView.layer?.addSublayer(tintLayer)

        glossLayer.colors = [
            NSColor.white.withAlphaComponent(0.11).cgColor,
            NSColor.white.withAlphaComponent(0.02).cgColor,
            NSColor.clear.cgColor,
        ]
        glossLayer.locations = [0.0, 0.45, 1.0]
        glossLayer.startPoint = CGPoint(x: 0.5, y: 1.0)
        glossLayer.endPoint = CGPoint(x: 0.5, y: 0.0)
        effectView.layer?.addSublayer(glossLayer)

        borderLayer.cornerRadius = compactPillHeight / 2.0
        borderLayer.borderWidth = 0.75
        borderLayer.borderColor = NSColor.white.withAlphaComponent(0.16).cgColor
        borderLayer.backgroundColor = NSColor.clear.cgColor
        effectView.layer?.addSublayer(borderLayer)

        label.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        label.textColor = NSColor.white.withAlphaComponent(0.94)
        label.lineBreakMode = .byTruncatingTail

        routeBadgeView.wantsLayer = true
        routeBadgeView.layer?.cornerRadius = 8.5
        routeBadgeView.layer?.backgroundColor = NSColor(calibratedRed: 0.20, green: 0.83, blue: 0.60, alpha: 0.16).cgColor
        routeBadgeView.isHidden = true

        routeBadgeLabel.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .semibold)
        routeBadgeLabel.textColor = NSColor(calibratedRed: 0.37, green: 0.92, blue: 0.83, alpha: 0.95)
        routeBadgeLabel.lineBreakMode = .byClipping
        routeBadgeView.addSubview(routeBadgeLabel)

        dividerLayer.backgroundColor = NSColor.white.withAlphaComponent(0.12).cgColor
        dividerLayer.isHidden = true
        effectView.layer?.addSublayer(dividerLayer)

        draftClipView.wantsLayer = true
        draftClipView.layer?.masksToBounds = true
        draftClipView.isHidden = true

        draftPreviewLabel.wantsLayer = true
        draftPreviewLabel.font = NSFont.systemFont(ofSize: 12.5, weight: .regular)
        draftPreviewLabel.textColor = NSColor.white.withAlphaComponent(0.95)
        draftPreviewLabel.maximumNumberOfLines = 0
        draftPreviewLabel.lineBreakMode = .byWordWrapping
        draftPreviewLabel.usesSingleLineMode = false
        draftPreviewLabel.cell?.wraps = true
        draftPreviewLabel.cell?.isScrollable = false
        draftPreviewLabel.isEditable = false
        draftPreviewLabel.isSelectable = false
        draftPreviewLabel.drawsBackground = false
        draftPreviewLabel.isBezeled = false
        draftClipView.addSubview(draftPreviewLabel)

        pillContainer.addSubview(effectView)
        pillContainer.addSubview(gripView)
        pillContainer.addSubview(beaconView)
        pillContainer.addSubview(meterView)
        pillContainer.addSubview(progressView)
        pillContainer.addSubview(label)
        pillContainer.addSubview(routeBadgeView)
        pillContainer.addSubview(draftClipView)

        recoveryCopyButton.isHidden = true
        recoveryCopyButton.target = self
        recoveryCopyButton.action = #selector(copyRecoveryClicked)
        recoveryCopyButton.configurePillStyle(accent: true)
        pillContainer.addSubview(recoveryCopyButton)

        recoveryDismissButton.isHidden = true
        recoveryDismissButton.target = self
        recoveryDismissButton.action = #selector(dismissRecoveryClicked)
        recoveryDismissButton.configurePillStyle(accent: false)
        pillContainer.addSubview(recoveryDismissButton)

        rootView.pillContainer = pillContainer
        rootView.actionButtons = [recoveryCopyButton, recoveryDismissButton]
        rootView.addSubview(pillContainer)
        panel.contentView = rootView

        // Clean up legacy single-screen persisted coordinates so every session anchors cleanly near the cursor.
        UserDefaults.standard.removeObject(forKey: Self.legacySavedCenterXKey)
        UserDefaults.standard.removeObject(forKey: Self.legacySavedCenterYKey)

        rootView.onHoverChanged = { [weak self] hovering in
            self?.applyHoverStyle(hovering)
        }
        rootView.onDragBegan = { [weak self] startMouse in
            self?.beginDrag(at: startMouse)
        }
        rootView.onDragged = { [weak self] currentMouse in
            self?.continueDrag(to: currentMouse)
        }
        rootView.onDragEnded = { [weak self] endMouse in
            self?.endDrag(at: endMouse)
        }
        rootView.onDoubleClick = { [weak self] in
            self?.reanchorNearCurrentMouse(animated: true)
        }
    }

    /// Called synchronously from GlobalHotkeyMonitor's CGEventTap thread so dragging
    /// the HUD capsule during dictation never interrupts or discards the active utterance.
    func containsQuartzPoint(_ point: CGPoint) -> Bool {
        hitRectLock.lock()
        let rect = quartzHitRect
        hitRectLock.unlock()
        return rect?.contains(point) == true
    }

    func setEnabled(_ enabled: Bool) {
        precondition(Thread.isMainThread)
        if !enabled {
            hideImmediately()
        } else if presentation != .hidden {
            render(presentation)
        }
    }

    func refreshForLanguageChange() {
        precondition(Thread.isMainThread)
        if !ConfigManager.shared.isCrossLanguageOutput {
            draftPreviewText = nil
            lastDraftContentHeight = 0
        }
        guard ConfigManager.shared.hudEnabled, presentation != .hidden else { return }
        render(presentation)
    }

    @objc private func copyRecoveryClicked() {
        onCopyRecovery?()
    }

    @objc private func dismissRecoveryClicked() {
        onDismissRecovery?()
    }

    /// Updates or clears the live draft staged inside the expanded Dynamic Island HUD
    /// (used for both cross-language previews and unverifiable non-AX targets).
    func updateDraftPreview(_ text: String?) {
        precondition(Thread.isMainThread)
        let normalized: String? = {
            guard let text else { return nil }
            let cleaned = HUDRollingDraftLayout.normalize(text)
            return cleaned.isEmpty ? nil : cleaned
        }()
        guard draftPreviewText != normalized else { return }
        if normalized == nil {
            lastDraftContentHeight = 0
        }
        draftPreviewText = normalized
        guard ConfigManager.shared.hudEnabled, presentation != .hidden else { return }
        render(presentation)
    }

    func update(_ next: Presentation, autoHideAfter delay: TimeInterval? = nil) {
        precondition(Thread.isMainThread)
        autoHideWorkItem?.cancel()
        autoHideWorkItem = nil

        presentation = next
        guard ConfigManager.shared.hudEnabled else {
            hideImmediately()
            return
        }

        if next == .hidden {
            fadeOut()
            return
        }

        render(next)
        if let delay {
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.presentation == next else { return }
                self.presentation = .hidden
                self.fadeOut()
            }
            autoHideWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
        }
    }

    func updateAudioLevel(_ level: Double, speaking: Bool) {
        precondition(Thread.isMainThread)
        targetLevel = CGFloat(max(0.0, min(1.0, level)))
        if case let .listening(prevSpeaking) = presentation, prevSpeaking != speaking {
            presentation = .listening(speaking: speaking)
            if ConfigManager.shared.hudEnabled {
                render(presentation)
            }
        }
    }

    // MARK: - Rendering & Layout

    private func render(_ state: Presentation) {
        let showMeter: Bool
        let showProgress: Bool
        let accentColor: NSColor
        let text: String
        let steadyTextWidth: CGFloat?

        switch state {
        case .listening, .polishing:
            break
        default:
            draftPreviewText = nil
            lastDraftContentHeight = 0
        }

        let activeDraftText: String? = {
            guard let raw = draftPreviewText, !raw.isEmpty else { return nil }
            return raw
        }()
        let expanded = (activeDraftText != nil) && (state == .polishing || {
            if case .listening = state { return true }
            return false
        }())
        let showRecoveryActions: Bool = {
            if case let .recoveryNotice(_, canCopy) = state { return canCopy }
            return false
        }()

        switch state {
        case .hidden:
            fadeOut()
            return
        case let .downloading(progress):
            showMeter = false
            showProgress = true
            accentColor = NSColor(calibratedRed: 0.24, green: 0.62, blue: 1.0, alpha: 1.0)
            let pct = Int(round(max(0, min(1, progress)) * 100))
            text = "Downloading \(pct)%"
            progressView.progress = CGFloat(progress)
            steadyTextWidth = nil
        case .starting:
            showMeter = false
            showProgress = false
            accentColor = NSColor(calibratedRed: 1.0, green: 0.78, blue: 0.22, alpha: 1.0)
            text = "Starting…"
            steadyTextWidth = nil
        case let .listening(speaking):
            showMeter = true
            showProgress = false
            accentColor = speaking
                ? NSColor(calibratedRed: 0.20, green: 0.85, blue: 0.46, alpha: 1.0)
                : NSColor(calibratedRed: 0.22, green: 0.78, blue: 0.44, alpha: 0.92)
            let baseText = speaking ? "Speaking" : "Listening"
            if expanded {
                text = baseText
                steadyTextWidth = 60
            } else if let badge = ConfigManager.shared.outputLanguageBadge {
                text = "\(baseText) → \(badge)"
                steadyTextWidth = 92
            } else {
                text = baseText
                steadyTextWidth = 55
            }
            meterView.setPalette(
                activeColor: NSColor(calibratedRed: 0.26, green: 0.88, blue: 0.52, alpha: 1.0),
                idleColor: NSColor.white.withAlphaComponent(0.42),
                active: speaking || expanded
            )
        case .polishing:
            showMeter = true
            showProgress = false
            accentColor = NSColor(calibratedRed: 0.73, green: 0.48, blue: 1.0, alpha: 1.0)
            if ConfigManager.shared.isCrossLanguageOutput {
                text = "Translating…"
                steadyTextWidth = expanded ? 76 : 92
            } else {
                text = "Polishing…"
                steadyTextWidth = 55
            }
            meterView.setPalette(
                activeColor: NSColor(calibratedRed: 0.76, green: 0.54, blue: 1.0, alpha: 1.0),
                idleColor: NSColor(calibratedRed: 0.66, green: 0.46, blue: 0.96, alpha: 0.6),
                active: true
            )
        case .finishing:
            showMeter = false
            showProgress = false
            accentColor = NSColor.white.withAlphaComponent(0.65)
            text = "Finishing…"
            steadyTextWidth = nil
        case .calibrating:
            showMeter = false
            showProgress = false
            accentColor = NSColor(calibratedRed: 1.0, green: 0.64, blue: 0.16, alpha: 1.0)
            text = "Calibrating noise… stay quiet"
            steadyTextWidth = nil
        case .calibrationDone:
            showMeter = false
            showProgress = false
            accentColor = NSColor(calibratedRed: 0.20, green: 0.85, blue: 0.46, alpha: 1.0)
            text = "Noise calibrated"
            steadyTextWidth = nil
        case .calibrationFailed:
            showMeter = false
            showProgress = false
            accentColor = NSColor(calibratedRed: 1.0, green: 0.36, blue: 0.34, alpha: 1.0)
            text = "Calibration failed"
            steadyTextWidth = nil
        case let .recoveryNotice(message, canCopy):
            showMeter = false
            showProgress = false
            accentColor = canCopy
                ? NSColor(calibratedRed: 1.0, green: 0.68, blue: 0.20, alpha: 1.0)
                : NSColor(calibratedRed: 1.0, green: 0.38, blue: 0.36, alpha: 1.0)
            text = message
            steadyTextWidth = nil
        }

        beaconView.accentColor = accentColor
        label.attributedStringValue = NSAttributedString(
            string: text,
            attributes: [
                .font: NSFont.systemFont(ofSize: expanded ? 11.5 : 12, weight: .medium),
                .foregroundColor: NSColor.white.withAlphaComponent(expanded ? 0.80 : 0.94),
                .kern: -0.1,
            ]
        )
        label.sizeToFit()
        meterView.isHidden = !showMeter
        progressView.isHidden = !showProgress
        recoveryCopyButton.isHidden = !showRecoveryActions
        recoveryDismissButton.isHidden = !showRecoveryActions

        if let activeDraftText, expanded {
            let routeText = ConfigManager.shared.languageRouteBadge ?? "Draft"
            routeBadgeLabel.stringValue = routeText
            routeBadgeLabel.sizeToFit()
            draftPreviewLabel.attributedStringValue = buildPreviewAttributedString(activeDraftText)
        }

        layoutCapsule(
            showMeter: showMeter,
            showProgress: showProgress,
            showRecoveryActions: showRecoveryActions,
            steadyTextWidth: steadyTextWidth,
            expanded: expanded
        )
        fadeIn()

        if showMeter || state == .calibrating || state == .starting {
            startAnimationTimer()
        } else {
            stopAnimationTimer()
        }
    }

    private func buildPreviewAttributedString(_ text: String) -> NSAttributedString {
        let paragraph = NSMutableParagraphStyle()
        paragraph.minimumLineHeight = HUDRollingDraftLayout.lineHeight
        paragraph.maximumLineHeight = HUDRollingDraftLayout.lineHeight
        paragraph.lineBreakMode = .byWordWrapping
        return NSAttributedString(
            string: text,
            attributes: [
                .font: NSFont.systemFont(ofSize: 12.5, weight: .regular),
                .foregroundColor: NSColor.white.withAlphaComponent(0.95),
                .paragraphStyle: paragraph,
            ]
        )
    }

    private func layoutCapsule(
        showMeter: Bool,
        showProgress: Bool,
        showRecoveryActions: Bool = false,
        steadyTextWidth: CGFloat?,
        expanded: Bool
    ) {
        let paddingLeft: CGFloat = 12
        let paddingRight: CGFloat = 13
        let gripWidth: CGFloat = 6
        let beaconSize: CGFloat = 12
        let meterWidth: CGFloat = showMeter ? 29 : 0
        let progressWidth: CGFloat = showProgress ? 54 : 0
        let recoveryActionsWidth: CGFloat = showRecoveryActions ? 70 : 0
        let measuredTextWidth = ceil(label.frame.width)
        let textSlotWidth = max(measuredTextWidth, steadyTextWidth ?? 0)

        let pillWidth: CGFloat
        let activePillHeight: CGFloat
        let cornerRadius: CGFloat
        if expanded {
            pillWidth = expandedPillWidth
            activePillHeight = expandedPillHeight
            cornerRadius = 15.0
        } else {
            var compactWidth = paddingLeft + gripWidth + 6 + beaconSize + 7 + textSlotWidth + paddingRight
            if showMeter {
                compactWidth += meterWidth + 8
            }
            if showProgress {
                compactWidth += progressWidth + 10
            }
            if showRecoveryActions {
                compactWidth += recoveryActionsWidth + 10
            }
            let effectiveMaxWidth: CGFloat = showRecoveryActions ? 360 : maxPillWidth
            pillWidth = max(minPillWidth, min(effectiveMaxWidth, ceil(compactWidth)))
            activePillHeight = compactPillHeight
            cornerRadius = compactPillHeight / 2.0
        }

        let panelWidth = pillWidth + shadowInsetX * 2
        let panelHeight = activePillHeight + shadowInsetTop + shadowInsetBottom
        let pillSize = CGSize(width: pillWidth, height: activePillHeight)

        let pillOrigin = resolvedPillOrigin(for: pillSize)
        let panelOrigin = NSPoint(
            x: round(pillOrigin.x - shadowInsetX),
            y: round(pillOrigin.y - shadowInsetBottom)
        )

        let targetPanelFrame = NSRect(origin: panelOrigin, size: NSSize(width: panelWidth, height: panelHeight))
        if !panel.frame.equalTo(targetPanelFrame) {
            panel.setFrame(targetPanelFrame, display: true)
            rootView.frame = NSRect(origin: .zero, size: targetPanelFrame.size)
        }

        let pillFrame = NSRect(x: shadowInsetX, y: shadowInsetBottom, width: pillWidth, height: activePillHeight)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        shadowLayer.frame = pillFrame
        shadowLayer.cornerRadius = cornerRadius
        shadowLayer.shadowPath = CGPath(
            roundedRect: CGRect(origin: .zero, size: pillFrame.size),
            cornerWidth: cornerRadius,
            cornerHeight: cornerRadius,
            transform: nil
        )
        pillContainer.frame = pillFrame
        pillContainer.layer?.cornerRadius = cornerRadius
        effectView.frame = pillContainer.bounds
        effectView.layer?.cornerRadius = cornerRadius
        tintLayer.frame = effectView.bounds
        glossLayer.frame = effectView.bounds
        borderLayer.frame = effectView.bounds
        borderLayer.cornerRadius = cornerRadius
        if expanded {
            dividerLayer.isHidden = false
            dividerLayer.frame = CGRect(x: paddingLeft, y: 51.0, width: pillWidth - paddingLeft - paddingRight, height: 0.75)
        } else {
            dividerLayer.isHidden = true
        }
        CATransaction.commit()

        let headerBaseY: CGFloat = expanded ? (activePillHeight - 30.0) : 0.0
        let headerHeight: CGFloat = expanded ? 30.0 : activePillHeight

        var x = paddingLeft
        gripView.frame = NSRect(x: x, y: headerBaseY + (headerHeight - 12) / 2.0, width: gripWidth, height: 12)
        x += gripWidth + 6

        beaconView.frame = NSRect(x: x, y: headerBaseY + (headerHeight - beaconSize) / 2.0, width: beaconSize, height: beaconSize)
        x += beaconSize + 7

        if showMeter {
            meterView.frame = NSRect(x: x, y: headerBaseY + (headerHeight - 16) / 2.0, width: meterWidth, height: 16)
            meterView.render(
                level: smoothedLevel,
                phase: phase * 1.3,
                mode: presentation == .polishing ? .shimmer : .live
            )
            x += meterWidth + 8
        }

        let labelHeight = ceil(label.frame.height)
        if expanded {
            let badgeTextW = ceil(routeBadgeLabel.frame.width)
            let badgeTextH = ceil(routeBadgeLabel.frame.height)
            let badgeW = badgeTextW + 14
            let badgeH: CGFloat = 17
            routeBadgeView.isHidden = false
            routeBadgeView.frame = NSRect(
                x: pillWidth - paddingRight - badgeW,
                y: headerBaseY + round((headerHeight - badgeH) / 2.0),
                width: badgeW,
                height: badgeH
            )
            routeBadgeLabel.frame = NSRect(
                x: 7,
                y: round((badgeH - badgeTextH) / 2.0) + 0.5,
                width: badgeTextW,
                height: badgeTextH
            )

            let availableHeaderTextWidth = max(40, routeBadgeView.frame.minX - x - 8)
            label.frame = NSRect(
                x: x,
                y: headerBaseY + round((headerHeight - labelHeight) / 2.0) + 0.5,
                width: min(measuredTextWidth, availableHeaderTextWidth),
                height: labelHeight
            )

            let previewWidth = pillWidth - paddingLeft - paddingRight - 2
            let viewportHeight = HUDRollingDraftLayout.viewportHeight
            draftClipView.isHidden = false
            draftClipView.frame = NSRect(
                x: paddingLeft + 1,
                y: 8,
                width: previewWidth,
                height: viewportHeight
            )
            draftPreviewLabel.preferredMaxLayoutWidth = previewWidth
            let measuredHeight = draftPreviewLabel.cell?.cellSize(
                forBounds: NSRect(x: 0, y: 0, width: previewWidth, height: 10000)
            ).height ?? HUDRollingDraftLayout.lineHeight
            let geom = HUDRollingDraftLayout.geometry(
                contentHeight: measuredHeight,
                previousContentHeight: lastDraftContentHeight,
                viewportWidth: previewWidth,
                viewportHeight: viewportHeight
            )
            lastDraftContentHeight = geom.labelFrame.height

            if let startY = geom.animationStartY {
                var startFrame = geom.labelFrame
                startFrame.origin.y = startY
                draftPreviewLabel.frame = startFrame
                NSAnimationContext.runAnimationGroup { ctx in
                    ctx.duration = 0.18
                    ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
                    draftPreviewLabel.animator().frame = geom.labelFrame
                }
            } else {
                draftPreviewLabel.frame = geom.labelFrame
            }
        } else {
            routeBadgeView.isHidden = true
            draftClipView.isHidden = true
            lastDraftContentHeight = 0
            let rightReserved = (showProgress ? progressWidth + 10 : 0) + (showRecoveryActions ? recoveryActionsWidth + 10 : 0)
            let availableTextWidth = max(40, pillWidth - x - paddingRight - rightReserved)
            label.frame = NSRect(
                x: x,
                y: headerBaseY + round((headerHeight - labelHeight) / 2.0) + 0.5,
                width: min(measuredTextWidth, availableTextWidth),
                height: labelHeight
            )
            if showRecoveryActions {
                let dismissW: CGFloat = 20
                let copyW: CGFloat = 44
                let btnH: CGFloat = 20
                let btnY = headerBaseY + round((headerHeight - btnH) / 2.0)
                let dismissX = pillWidth - paddingRight - dismissW
                let copyX = dismissX - 6 - copyW
                recoveryCopyButton.frame = NSRect(x: copyX, y: btnY, width: copyW, height: btnH)
                recoveryDismissButton.frame = NSRect(x: dismissX, y: btnY, width: dismissW, height: btnH)
            }
        }

        if showProgress {
            progressView.frame = NSRect(
                x: pillWidth - paddingRight - progressWidth,
                y: headerBaseY + (headerHeight - 4) / 2.0,
                width: progressWidth,
                height: 4
            )
        }

        rootView.refreshTrackingArea()
        updateQuartzHitRect()
    }

    // MARK: - Positioning & Cross-Display Dragging

    private func allScreenBounds() -> [HUDScreenBounds] {
        NSScreen.screens.map { HUDScreenBounds(frame: $0.frame, visibleFrame: $0.visibleFrame) }
    }

    private func primaryDisplayHeight() -> CGFloat {
        if let primary = NSScreen.screens.first(where: { $0.frame.origin == .zero }) {
            return primary.frame.height
        }
        return NSScreen.screens.first?.frame.height ?? 0
    }

    private func resolvedPillOrigin(for pillSize: CGSize) -> CGPoint {
        let screens = allScreenBounds()
        if isDragging {
            return currentPillOrigin()
        }
        if let anchorX = sessionAnchorCenterX, let anchorY = sessionAnchorEdgeY {
            return HUDMultiScreenLayout.anchoredResizedPillOrigin(
                anchorCenterX: anchorX,
                anchorEdgeY: anchorY,
                growthDirection: sessionGrowthDirection,
                pillSize: pillSize,
                screens: screens
            )
        }
        let mouse = NSEvent.mouseLocation
        let anchored = HUDMultiScreenLayout.anchoredPillOrigin(
            near: mouse,
            pillSize: pillSize,
            screens: screens
        )
        sessionAnchorCenterX = anchored.x + pillSize.width / 2.0
        if anchored.y >= mouse.y {
            sessionGrowthDirection = .upward
            sessionAnchorEdgeY = anchored.y
        } else {
            sessionGrowthDirection = .downward
            sessionAnchorEdgeY = anchored.y + pillSize.height
        }
        return anchored
    }

    private func currentPillOrigin() -> CGPoint {
        CGPoint(
            x: panel.frame.minX + shadowInsetX,
            y: panel.frame.minY + shadowInsetBottom
        )
    }

    private func beginDrag(at startMouse: NSPoint) {
        isDragging = true
        dragStartPanelOrigin = panel.frame.origin
        dragStartMouse = startMouse
        applyHoverStyle(true)
    }

    private func continueDrag(to currentMouse: NSPoint) {
        guard let startOrigin = dragStartPanelOrigin, let startMouse = dragStartMouse else { return }
        let nextOrigin = HUDMultiScreenLayout.draggedPanelOrigin(
            startPanelOrigin: startOrigin,
            startMouse: startMouse,
            currentMouse: currentMouse
        )
        panel.setFrameOrigin(nextOrigin)
        updateQuartzHitRect()
    }

    private func endDrag(at endMouse: NSPoint) {
        isDragging = false
        dragStartPanelOrigin = nil
        dragStartMouse = nil

        let pillSize = pillContainer.frame.size
        let settledPill = HUDMultiScreenLayout.settledPillOrigin(
            pillOrigin: currentPillOrigin(),
            pillSize: pillSize,
            mouse: endMouse,
            screens: allScreenBounds()
        )
        let targetOrigin = NSPoint(
            x: round(settledPill.x - shadowInsetX),
            y: round(settledPill.y - shadowInsetBottom)
        )
        let targetFrame = NSRect(origin: targetOrigin, size: panel.frame.size)
        sessionAnchorCenterX = settledPill.x + pillSize.width / 2.0
        sessionAnchorEdgeY = sessionGrowthDirection == .upward
            ? settledPill.y
            : (settledPill.y + pillSize.height)
        if abs(targetOrigin.x - panel.frame.origin.x) > 1 || abs(targetOrigin.y - panel.frame.origin.y) > 1 {
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.14
                ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
                panel.animator().setFrame(targetFrame, display: true)
            }, completionHandler: { [weak self] in
                self?.updateQuartzHitRect()
            })
        } else {
            panel.setFrame(targetFrame, display: true)
            updateQuartzHitRect()
        }
    }

    private func reanchorNearCurrentMouse(animated: Bool) {
        let pillSize = pillContainer.frame.size
        let mouse = NSEvent.mouseLocation
        let anchored = HUDMultiScreenLayout.anchoredPillOrigin(
            near: mouse,
            pillSize: pillSize,
            screens: allScreenBounds()
        )
        sessionAnchorCenterX = anchored.x + pillSize.width / 2.0
        if anchored.y >= mouse.y {
            sessionGrowthDirection = .upward
            sessionAnchorEdgeY = anchored.y
        } else {
            sessionGrowthDirection = .downward
            sessionAnchorEdgeY = anchored.y + pillSize.height
        }
        let targetOrigin = NSPoint(
            x: round(anchored.x - shadowInsetX),
            y: round(anchored.y - shadowInsetBottom)
        )
        let targetFrame = NSRect(origin: targetOrigin, size: panel.frame.size)
        if animated {
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.18
                ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
                panel.animator().setFrame(targetFrame, display: true)
            }, completionHandler: { [weak self] in
                self?.updateQuartzHitRect()
            })
        } else {
            panel.setFrame(targetFrame, display: true)
            updateQuartzHitRect()
        }
    }

    private func updateQuartzHitRect() {
        guard panel.isVisible, presentation != .hidden else {
            clearQuartzHitRect()
            return
        }
        let pillGlobal = CGRect(
            x: panel.frame.minX + shadowInsetX,
            y: panel.frame.minY + shadowInsetBottom,
            width: pillContainer.frame.width,
            height: pillContainer.frame.height
        )
        let quartzRect = HUDMultiScreenLayout.quartzHitRect(
            forAppKitPillFrame: pillGlobal,
            primaryScreenHeight: primaryDisplayHeight()
        )

        hitRectLock.lock()
        quartzHitRect = quartzRect
        hitRectLock.unlock()
    }

    private func clearQuartzHitRect() {
        hitRectLock.lock()
        quartzHitRect = nil
        hitRectLock.unlock()
    }

    private func applyHoverStyle(_ hovering: Bool) {
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.15)
        borderLayer.borderColor = NSColor.white.withAlphaComponent(hovering ? 0.28 : 0.16).cgColor
        gripView.setHighlighted(hovering)
        CATransaction.commit()
    }

    // MARK: - Visibility & Animation

    private func fadeIn() {
        if !panel.isVisible {
            panel.alphaValue = 0
            panel.orderFrontRegardless()
        }
        updateQuartzHitRect()
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.16
            ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
            panel.animator().alphaValue = 1
        }
    }

    private func fadeOut() {
        stopAnimationTimer()
        targetLevel = 0
        smoothedLevel = 0
        draftPreviewText = nil
        lastDraftContentHeight = 0
        sessionAnchorCenterX = nil
        sessionAnchorEdgeY = nil
        sessionGrowthDirection = .upward
        isDragging = false
        dragStartPanelOrigin = nil
        dragStartMouse = nil
        clearQuartzHitRect()
        guard panel.isVisible else { return }
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.18
            ctx.timingFunction = CAMediaTimingFunction(name: .easeIn)
            panel.animator().alphaValue = 0
        }, completionHandler: { [weak self] in
            guard let self, self.presentation == .hidden else { return }
            self.panel.orderOut(nil)
            self.clearQuartzHitRect()
        })
    }

    private func hideImmediately() {
        autoHideWorkItem?.cancel()
        autoHideWorkItem = nil
        stopAnimationTimer()
        targetLevel = 0
        smoothedLevel = 0
        draftPreviewText = nil
        lastDraftContentHeight = 0
        sessionAnchorCenterX = nil
        sessionAnchorEdgeY = nil
        sessionGrowthDirection = .upward
        isDragging = false
        dragStartPanelOrigin = nil
        dragStartMouse = nil
        clearQuartzHitRect()
        panel.alphaValue = 0
        panel.orderOut(nil)
    }

    private func startAnimationTimer() {
        guard animationTimer == nil else { return }
        animationTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            self?.tickAnimation()
        }
    }

    private func stopAnimationTimer() {
        animationTimer?.invalidate()
        animationTimer = nil
    }

    private func tickAnimation() {
        phase += 0.18
        let pulse = 0.5 + 0.5 * sin(phase * 0.9)
        beaconView.setPulse(pulse)

        if presentation == .polishing {
            meterView.render(level: 0.45, phase: phase * 1.4, mode: .shimmer)
            return
        }
        if case .listening = presentation {
            if targetLevel > smoothedLevel {
                smoothedLevel = smoothedLevel * 0.40 + targetLevel * 0.60
            } else {
                smoothedLevel = smoothedLevel * 0.82 + targetLevel * 0.18
            }
            targetLevel *= 0.88
            meterView.render(level: smoothedLevel, phase: phase * 1.3, mode: .live)
        }
    }
}

private final class _NonActivatingHUDPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

/// Root view that limits mouse interaction strictly to the pill area, supports
/// smooth non-activating dragging, hover cursor feedback, and double-click reset.
private final class _NonActivatingHUDButton: NSButton {
    init(title: String) {
        super.init(frame: .zero)
        self.title = title
        isBordered = false
        wantsLayer = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func configurePillStyle(accent: Bool) {
        layer?.cornerRadius = 10
        layer?.backgroundColor = accent
            ? NSColor(calibratedRed: 0.24, green: 0.62, blue: 1.0, alpha: 0.28).cgColor
            : NSColor.white.withAlphaComponent(0.12).cgColor
        attributedTitle = NSAttributedString(
            string: title,
            attributes: [
                .font: NSFont.systemFont(ofSize: 11, weight: .semibold),
                .foregroundColor: NSColor.white.withAlphaComponent(accent ? 0.96 : 0.78),
            ]
        )
    }
}

private final class _HUDRootView: NSView {
    weak var pillContainer: NSView?
    var actionButtons: [NSButton] = []
    var onHoverChanged: ((Bool) -> Void)?
    var onDragBegan: ((NSPoint) -> Void)?
    var onDragged: ((NSPoint) -> Void)?
    var onDragEnded: ((NSPoint) -> Void)?
    var onDoubleClick: (() -> Void)?

    private var trackingArea: NSTrackingArea?
    private var dragStartMouse: NSPoint?
    private var draggedDuringPress = false

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func hitTest(_ point: NSPoint) -> NSView? {
        let localPoint = superview != nil ? convert(point, from: superview) : point
        guard let pill = pillContainer, pill.frame.contains(localPoint) else { return nil }
        let pillPoint = convert(localPoint, to: pill)
        for button in actionButtons where !button.isHidden && button.frame.contains(pillPoint) {
            return button
        }
        return self
    }

    func refreshTrackingArea() {
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        guard let pill = pillContainer else { return }
        let area = NSTrackingArea(
            rect: pill.frame,
            options: [.mouseEnteredAndExited, .activeAlways, .cursorUpdate],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingArea = area
    }

    override func cursorUpdate(with event: NSEvent) {
        if dragStartMouse != nil {
            NSCursor.closedHand.set()
        } else {
            NSCursor.openHand.set()
        }
    }

    override func mouseEntered(with event: NSEvent) {
        onHoverChanged?(true)
        NSCursor.openHand.set()
    }

    override func mouseExited(with event: NSEvent) {
        if dragStartMouse == nil {
            onHoverChanged?(false)
            NSCursor.arrow.set()
        }
    }

    override func mouseDown(with event: NSEvent) {
        if event.clickCount == 2 {
            onDoubleClick?()
            return
        }
        let start = NSEvent.mouseLocation
        dragStartMouse = start
        draggedDuringPress = false
        NSCursor.closedHand.push()
        onDragBegan?(start)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let start = dragStartMouse else { return }
        let current = NSEvent.mouseLocation
        if abs(current.x - start.x) > 0.2 || abs(current.y - start.y) > 0.2 {
            draggedDuringPress = true
        }
        onDragged?(current)
    }

    override func mouseUp(with event: NSEvent) {
        if dragStartMouse != nil {
            NSCursor.pop()
            dragStartMouse = nil
            onDragEnded?(NSEvent.mouseLocation)
        }
        let local = convert(event.locationInWindow, from: nil)
        let inside = pillContainer?.frame.contains(local) == true
        onHoverChanged?(inside)
        if inside {
            NSCursor.openHand.set()
        } else {
            NSCursor.arrow.set()
        }
    }
}

/// Subtle 2x3 micro drag-handle dots on the leading edge of the capsule.
private final class _DragGripView: NSView {
    private var dotLayers: [CALayer] = []

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        for _ in 0 ..< 6 {
            let dot = CALayer()
            dot.cornerRadius = 0.85
            dot.backgroundColor = NSColor.white.withAlphaComponent(0.22).cgColor
            layer?.addSublayer(dot)
            dotLayers.append(dot)
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        let size: CGFloat = 1.7
        let colGap: CGFloat = 2.4
        let rowGap: CGFloat = 2.6
        for row in 0 ..< 3 {
            for col in 0 ..< 2 {
                let idx = row * 2 + col
                let x = CGFloat(col) * (size + colGap)
                let y = CGFloat(row) * (size + rowGap) + 0.5
                dotLayers[idx].frame = CGRect(x: x, y: y, width: size, height: size)
            }
        }
    }

    func setHighlighted(_ highlighted: Bool) {
        let color = NSColor.white.withAlphaComponent(highlighted ? 0.55 : 0.22).cgColor
        for dot in dotLayers {
            dot.backgroundColor = color
        }
    }
}

/// Glowing OLED-style status beacon with a soft feathered radial LED bloom.
private final class _StatusBeaconView: NSView {
    private let bloomLayer = CALayer()
    private let coreLayer = CALayer()

    var accentColor: NSColor = .systemGreen {
        didSet {
            let cg = accentColor.cgColor
            coreLayer.backgroundColor = cg
            coreLayer.shadowColor = cg
            bloomLayer.backgroundColor = cg
            bloomLayer.shadowColor = cg
        }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.masksToBounds = false

        bloomLayer.shadowOffset = .zero
        bloomLayer.shadowRadius = 6.5
        bloomLayer.shadowOpacity = 0.55

        coreLayer.shadowOffset = .zero
        coreLayer.shadowRadius = 2.5
        coreLayer.shadowOpacity = 0.85

        layer?.addSublayer(bloomLayer)
        layer?.addSublayer(coreLayer)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let coreSize: CGFloat = 7
        let coreFrame = CGRect(
            x: (bounds.width - coreSize) / 2.0,
            y: (bounds.height - coreSize) / 2.0,
            width: coreSize,
            height: coreSize
        )
        let circlePath = CGPath(ellipseIn: CGRect(origin: .zero, size: coreFrame.size), transform: nil)
        bloomLayer.frame = coreFrame
        bloomLayer.cornerRadius = coreSize / 2.0
        bloomLayer.shadowPath = circlePath
        coreLayer.frame = coreFrame
        coreLayer.cornerRadius = coreSize / 2.0
        coreLayer.shadowPath = circlePath
        CATransaction.commit()
    }

    func setPulse(_ pulse: CGFloat) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        bloomLayer.shadowOpacity = Float(0.32 + 0.42 * pulse)
        bloomLayer.shadowRadius = 5.0 + 2.5 * pulse
        CATransaction.commit()
    }
}

/// Symmetric 7-bar liquid acoustic waveform meter.
private final class _WaveformView: NSView {
    enum Mode {
        case live
        case shimmer
    }

    private let barCount = 7
    private var barLayers: [CALayer] = []
    private let weights: [CGFloat] = [0.38, 0.68, 0.92, 1.0, 0.90, 0.64, 0.36]
    private var activeColor: NSColor = .systemGreen
    private var idleColor: NSColor = NSColor.white.withAlphaComponent(0.42)
    private var isActive = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        for _ in 0 ..< barCount {
            let bar = CALayer()
            bar.cornerRadius = 1.0
            bar.backgroundColor = idleColor.cgColor
            layer?.addSublayer(bar)
            barLayers.append(bar)
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func setPalette(activeColor: NSColor, idleColor: NSColor, active: Bool) {
        self.activeColor = activeColor
        self.idleColor = idleColor
        self.isActive = active
        let color = (active ? activeColor : idleColor).cgColor
        for layer in barLayers {
            layer.backgroundColor = color
        }
    }

    func render(level: CGFloat, phase: CGFloat, mode: Mode) {
        let barWidth: CGFloat = 2.0
        let gap: CGFloat = 2.5
        let maxHeight = max(12, bounds.height)
        let minHeight: CGFloat = 3.0

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for idx in 0 ..< barCount {
            let x = CGFloat(idx) * (barWidth + gap)
            let normalized: CGFloat
            switch mode {
            case .shimmer:
                normalized = 0.22 + 0.56 * (0.5 + 0.5 * sin(phase + CGFloat(idx) * 0.75)) * weights[idx]
            case .live:
                if level > 0.05 {
                    let wave = 0.78 + 0.22 * sin(phase * 1.45 + CGFloat(idx) * 1.15)
                    normalized = min(1.0, max(0.14, level * weights[idx] * wave))
                } else {
                    // Subtle organic breathing idle ripple so the capsule feels alive.
                    let breath = 0.08 + 0.10 * (0.5 + 0.5 * sin(phase * 0.55 + CGFloat(idx) * 0.65))
                    normalized = breath * (0.65 + 0.35 * weights[idx])
                }
            }
            let h = minHeight + (maxHeight - minHeight) * max(0, min(1, normalized))
            let y = (maxHeight - h) / 2.0
            barLayers[idx].frame = CGRect(x: x, y: y, width: barWidth, height: h)
        }
        CATransaction.commit()
    }
}

private final class _PillProgressView: NSView {
    private let trackLayer = CALayer()
    private let fillLayer = CALayer()

    var progress: CGFloat = 0 {
        didSet {
            needsLayout = true
        }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        trackLayer.cornerRadius = 2.0
        trackLayer.backgroundColor = NSColor.white.withAlphaComponent(0.18).cgColor
        fillLayer.cornerRadius = 2.0
        fillLayer.backgroundColor = NSColor(calibratedRed: 0.28, green: 0.66, blue: 1.0, alpha: 1.0).cgColor
        layer?.addSublayer(trackLayer)
        layer?.addSublayer(fillLayer)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        trackLayer.frame = bounds
        let clamped = max(0, min(1, progress))
        fillLayer.frame = CGRect(x: 0, y: 0, width: bounds.width * clamped, height: bounds.height)
        CATransaction.commit()
    }
}
