import ApplicationServices
import Cocoa

/// The event tap runs off-main. Publish only geometry and menu tracking state from AppKit.
final class StatusMenuInputGuard {
    private let lock = NSLock()
    private var button: CGRect = .null
    private var tracking = false
    private var highlighted = false

    func updateButton(_ rect: CGRect) {
        lock.lock()
        defer { lock.unlock() }
        button = rect
    }

    func updateMenu(tracking: Bool) {
        lock.lock()
        defer { lock.unlock() }
        self.tracking = tracking
        highlighted = false
    }

    func updateHighlight(_ value: Bool) {
        lock.lock()
        defer { lock.unlock() }
        highlighted = tracking && value
    }

    func isMenuInput(mouse: CGPoint?, targetPID: Int64) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if let mouse, button.contains(mouse) { return true }
        guard tracking else { return false }
        // Session taps can run before Quartz assigns the destination PID.
        if targetPID > 0 { return targetPID == Int64(getpid()) }
        return mouse == nil || highlighted
    }
}

/// Global ⌥Z toggle for Start/Stop live dictation (session-level event tap).
final class GlobalHotkeyMonitor {
    let statusMenu = StatusMenuInputGuard()
    var onTrigger: (() -> Void)?
    var onUserInput: (() -> Void)?
    // Return true only for an unwritten translation. Other modes keep the
    // original immediate cancellation, including the daemon discard command.
    var beginFocusNavigation: (() -> Bool)?
    var endFocusNavigation: (() -> Void)?
    private var awaitingMouseUp = false
    private var awaitingCommandUp = false
    var shouldIgnoreMouseEvent: ((CGPoint) -> Bool)?

    private let stateLock = NSLock()
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var tapThread: Thread?
    private var tapRunLoop: CFRunLoop?
    private var _isRunning = false

    private var lastTriggerTime: TimeInterval = 0
    private let debounceInterval: TimeInterval = 0.25

    /// ⌥ 是必需的；这些是「不允许同时按下」的其它修饰键。
    private static let forbiddenCGModifiers: CGEventFlags = [.maskCommand, .maskControl, .maskShift, .maskSecondaryFn]
    private static let zKeyCode: Int64 = 6 // kVK_ANSI_Z

    var isRunning: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _isRunning
    }

    deinit {
        stop()
    }

    var isInputMonitoringGranted: Bool {
        CGPreflightListenEventAccess()
    }

    func start() {
        stop()
        guard canMonitorKeyEvents else {
            stateLock.lock()
            _isRunning = false
            stateLock.unlock()
            AppLogger.log("hotkey_monitor_unavailable — grant Input Monitoring for global ⌥Z", level: "WARN")
            return
        }
        startEventTap()
    }

    func stop() {
        stateLock.lock()
        let tap = eventTap
        let runLoop = tapRunLoop
        let source = runLoopSource
        tapThread = nil
        tapRunLoop = nil
        runLoopSource = nil
        eventTap = nil
        _isRunning = false
        stateLock.unlock()

        if let tap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }
        if let runLoop {
            CFRunLoopPerformBlock(runLoop, CFRunLoopMode.commonModes.rawValue) {
                if let source {
                    CFRunLoopRemoveSource(runLoop, source, .commonModes)
                }
                CFRunLoopStop(runLoop)
            }
            CFRunLoopWakeUp(runLoop)
        }
    }

    func refresh() {
        start()
    }

    @discardableResult
    func requestInputMonitoringAccess() -> Bool {
        if isInputMonitoringGranted { return true }
        return CGRequestListenEventAccess()
    }

    private var canMonitorKeyEvents: Bool {
        isInputMonitoringGranted || AXIsProcessTrusted()
    }

    private func startEventTap() {
        let userInfo = Unmanaged.passUnretained(self).toOpaque()
        // defaultTap：匹配时 return nil 吞掉事件，避免 ⌥Z 在文本框里输出 Ω。
        // 需要辅助功能（AX）权限；本 App 已要求。
        let keyDownMask = CGEventMask(1 << CGEventType.keyDown.rawValue)
        let keyUpMask = CGEventMask(1 << CGEventType.keyUp.rawValue)
        let leftMouseDownMask = CGEventMask(1 << CGEventType.leftMouseDown.rawValue)
        let rightMouseDownMask = CGEventMask(1 << CGEventType.rightMouseDown.rawValue)
        let otherMouseDownMask = CGEventMask(1 << CGEventType.otherMouseDown.rawValue)
        let navigationMask = CGEventMask(1 << CGEventType.leftMouseUp.rawValue)
            | CGEventMask(1 << CGEventType.flagsChanged.rawValue)
        let mask = keyDownMask | keyUpMask | leftMouseDownMask | rightMouseDownMask | otherMouseDownMask | navigationMask
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .defaultTap,
            eventsOfInterest: mask,
            callback: Self.eventTapCallback,
            userInfo: userInfo
        ) else {
            stateLock.lock()
            _isRunning = false
            stateLock.unlock()
            AppLogger.log("hotkey_event_tap_create_failed", level: "ERROR")
            return
        }

        guard let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) else {
            CFMachPortInvalidate(tap)
            stateLock.lock()
            _isRunning = false
            stateLock.unlock()
            AppLogger.log("hotkey_event_tap_source_failed", level: "ERROR")
            return
        }

        stateLock.lock()
        eventTap = tap
        runLoopSource = source
        stateLock.unlock()

        let startupReady = DispatchSemaphore(value: 0)
        let thread = Thread { [weak self] in
            guard let self else {
                startupReady.signal()
                return
            }
            let currentLoop = CFRunLoopGetCurrent()
            self.stateLock.lock()
            let stillActive = (self.eventTap === tap)
            if stillActive {
                self.tapRunLoop = currentLoop
            }
            self.stateLock.unlock()
            guard stillActive else {
                startupReady.signal()
                return
            }

            CFRunLoopAddSource(currentLoop, source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
            if !CGEvent.tapIsEnabled(tap: tap) {
                AppLogger.log("hotkey_event_tap_not_enabled", level: "ERROR")
                CFRunLoopRemoveSource(currentLoop, source, .commonModes)
                CFMachPortInvalidate(tap)
                self.stateLock.lock()
                if self.eventTap === tap {
                    self.eventTap = nil
                    self.runLoopSource = nil
                    self.tapRunLoop = nil
                    self._isRunning = false
                }
                self.stateLock.unlock()
                startupReady.signal()
                return
            }
            self.stateLock.lock()
            if self.eventTap === tap {
                self._isRunning = true
            }
            self.stateLock.unlock()
            AppLogger.log("hotkey_event_tap_started ⌥Z")
            startupReady.signal()
            CFRunLoopRun()
        }
        thread.name = "GlobalHotkeyMonitor"
        stateLock.lock()
        tapThread = thread
        stateLock.unlock()
        thread.start()
        if startupReady.wait(timeout: .now() + 1.0) == .timedOut {
            AppLogger.log("hotkey_event_tap_startup_wait_timed_out", level: "WARN")
        }
    }

    private func currentEventTap() -> CFMachPort? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return eventTap
    }

    /// keyDown：满足 ⌥Z 时触发回调并吞事件；keyUp：仅吞事件，避免 ⌥+Z 的 up 抵达前台 App。
    func handleEvent(type: CGEventType, event: CGEvent) -> Bool {
        guard !isOwnInjectedEvent(event) else { return false }

        if type == .leftMouseUp && awaitingMouseUp {
            awaitingMouseUp = false
            if !awaitingCommandUp { endFocusNavigation?() }
        }
        if type == .flagsChanged && awaitingCommandUp && !event.flags.contains(.maskCommand) {
            awaitingCommandUp = false
            if !awaitingMouseUp { endFocusNavigation?() }
        }
        if (type == .keyDown || type == .keyUp) && matchesHotkey(event) {
            if type == .keyDown {
                let now = ProcessInfo.processInfo.systemUptime
                if now - lastTriggerTime >= debounceInterval {
                    lastTriggerTime = now
                    DispatchQueue.main.async { [weak self] in
                        self?.onTrigger?()
                    }
                }
            }
            return true
        }

        if type == .leftMouseDown || type == .rightMouseDown || type == .otherMouseDown {
            if statusMenu.isMenuInput(mouse: event.location, targetPID: event.getIntegerValueField(.eventTargetUnixProcessID))
                || shouldIgnoreMouseEvent?(event.location) == true {
                return false
            }
            if type == .leftMouseDown && beginFocusNavigation?() == true {
                awaitingMouseUp = true
            } else {
                onUserInput?()
            }
            return false
        }
        if type == .keyDown {
            if statusMenu.isMenuInput(mouse: nil, targetPID: event.getIntegerValueField(.eventTargetUnixProcessID)) {
                return false
            }
            // Cmd-Tab and Cmd-` (including reverse cycling). The switcher can
            // stay open past the final, so wait for Command release.
            let key = event.getIntegerValueField(.keyboardEventKeycode)
            if (key == 48 || key == 50), event.flags.contains(.maskCommand),
               event.flags.intersection([.maskControl, .maskAlternate]).isEmpty,
               beginFocusNavigation?() == true {
                awaitingCommandUp = true
                return false
            }
            // Invalidate injection tokens immediately, before the key reaches the target app.
            onUserInput?()
        }
        return false
    }

    private func isOwnInjectedEvent(_ event: CGEvent) -> Bool {
        event.getIntegerValueField(.eventSourceUserData) == InjectionEventMarker.userData
    }

    private func matchesHotkey(_ event: CGEvent) -> Bool {
        let flags = event.flags
        guard flags.contains(.maskAlternate) else { return false }
        guard flags.intersection(Self.forbiddenCGModifiers).isEmpty else { return false }

        let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
        return keyCode == Self.zKeyCode
    }

    private static let eventTapCallback: CGEventTapCallBack = { _, type, event, userInfo in
        guard let userInfo else { return Unmanaged.passUnretained(event) }

        let monitor = Unmanaged<GlobalHotkeyMonitor>.fromOpaque(userInfo).takeUnretainedValue()

        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let tap = monitor.currentEventTap() {
                CGEvent.tapEnable(tap: tap, enable: true)
            }
            return Unmanaged.passUnretained(event)
        }

        if type == .keyDown || type == .keyUp
            || type == .leftMouseDown || type == .rightMouseDown || type == .otherMouseDown
            || type == .leftMouseUp || type == .flagsChanged
        {
            if monitor.handleEvent(type: type, event: event) {
                return nil // 吞掉 ⌥Z，防止文本框出现 Ω
            }
        }
        return Unmanaged.passUnretained(event)
    }
}
