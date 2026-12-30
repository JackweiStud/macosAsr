import ApplicationServices
import Carbon
import Cocoa

/// Explicit outcome of a protected text injection / draft removal operation.
/// Callers MUST NEVER convert `.blockedSecureInput`, `.targetConflict`, or `.writeUncertain`
/// into blind HID backspaces or duplicate retyping.
enum TextInjectionOutcome: Equatable {
    case succeeded
    case blockedSecureInput
    case axUnsupported(reason: String)
    case targetConflict(reason: String)
    case writeUncertain(reason: String)
    case cancelled
}

enum AXTextWriteResult: Equatable {
    case succeeded
    case unsupported
    case failed
}

/// Non-owning handle for an in-process AppKit text view so tokens never retain windows or views,
/// never release AppKit objects off the main thread, distinguish shared window field editors by
/// their owning control (`textView.delegate`), and never route own-process controls through
/// cross-process `AXUIElement*` IPC (whose in-process `_AXXMIG*` short-circuit invokes AppKit on
/// the caller's background thread and deadlocks `NSViewHierarchyLock` <-> `NSTextContentStorage`).
final class WeakTextViewRef {
    private static var instanceIDKey: UInt8 = 0
    private static let idLock = NSLock()
    private static var nextInstanceID: UInt64 = 1

    fileprivate weak var textView: NSTextView?
    fileprivate weak var fieldEditorOwner: AnyObject?
    let instanceID: UInt64
    let isFieldEditor: Bool
    let ownerInstanceID: UInt64

    /// Must be called on the main thread.
    init(_ textView: NSTextView) {
        precondition(Thread.isMainThread)
        self.textView = textView
        self.instanceID = Self.stableInstanceID(for: textView)
        self.isFieldEditor = textView.isFieldEditor
        if textView.isFieldEditor, let owner = textView.delegate as AnyObject? {
            self.fieldEditorOwner = owner
            self.ownerInstanceID = Self.stableInstanceID(for: owner)
        } else {
            self.fieldEditorOwner = nil
            self.ownerInstanceID = 0
        }
    }

    func matches(_ other: WeakTextViewRef) -> Bool {
        guard instanceID == other.instanceID,
              isFieldEditor == other.isFieldEditor,
              ownerInstanceID == other.ownerInstanceID
        else { return false }
        if isFieldEditor {
            return ownerInstanceID != 0
        }
        return true
    }

    private static func stableInstanceID(for object: AnyObject) -> UInt64 {
        if let existing = objc_getAssociatedObject(object, &instanceIDKey) as? NSNumber {
            return existing.uint64Value
        }
        idLock.lock()
        let assigned = nextInstanceID
        nextInstanceID &+= 1
        idLock.unlock()
        objc_setAssociatedObject(
            object,
            &instanceIDKey,
            NSNumber(value: assigned),
            .OBJC_ASSOCIATION_RETAIN_NONATOMIC
        )
        return assigned
    }
}

/// Commit gate handed to a main-thread transactional closure so the background caller
/// can time out cleanly BEFORE any buffer mutation, while strictly distinguishing
/// pre-commit timeout (`.timedOutBeforeCommit`) from post-commit uncertainty (`.timedOutAfterCommit`).
final class MainThreadCommitGate {
    private enum Phase {
        case pending
        case running
        case committing
        case completed
        case timedOut
    }

    private let lock = NSLock()
    private var phase: Phase = .pending

    fileprivate func tryClaimForExecution() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard phase == .pending else { return false }
        phase = .running
        return true
    }

    /// Called on main thread immediately before mutating the buffer.
    /// Returns `false` if the background caller already timed out before commit.
    func tryBeginCommit() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard phase == .running else { return false }
        phase = .committing
        return true
    }

    var isStillValid: Bool {
        lock.lock()
        defer { lock.unlock() }
        return phase == .running || phase == .committing
    }

    fileprivate func markCompleted() {
        lock.lock()
        phase = .completed
        lock.unlock()
    }

    /// Returns `true` if cancelled strictly BEFORE commit (guaranteed zero buffer mutation),
    /// or `false` if main thread already entered `.committing` / `.completed`.
    fileprivate func tryTimeOutBeforeCommit() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        switch phase {
        case .pending, .running:
            phase = .timedOut
            return true
        case .committing, .completed, .timedOut:
            return false
        }
    }

    fileprivate var hasCompleted: Bool {
        lock.lock()
        defer { lock.unlock() }
        return phase == .completed
    }
}

enum MainThreadExecutionOutcome<T> {
    case completed(T)
    case timedOutBeforeCommit
    case timedOutAfterCommit
}

/// A write and any later edits to it must stay on the same control.
enum InjectionElementIdentity {
    case axElement(AXUIElement)
    case inProcessTextView(WeakTextViewRef)
    case synthetic(String)

    func matches(_ other: InjectionElementIdentity) -> Bool {
        switch (self, other) {
        case let (.axElement(lhs), .axElement(rhs)):
            return CFEqual(lhs, rhs)
        case let (.inProcessTextView(lhs), .inProcessTextView(rhs)):
            return lhs.matches(rhs)
        case let (.synthetic(lhs), .synthetic(rhs)):
            return lhs == rhs
        default:
            return false
        }
    }
}

struct InjectionTargetToken {
    let appPID: pid_t
    let bundleIdentifier: String?
    let element: InjectionElementIdentity?
    let windowTitle: String?
    let supportsVerifiedAX: Bool
    var role: String? = nil
    var acceptsText: Bool = true
    var postToBoundApp = false

    // Some WebKit/Chromium/Electron text areas report AXSelectedText as settable and
    // return success without updating the DOM (or with asynchronous/mismatched caret
    // offsets). Decide before the first write via both DOM attributes and ancestor role.
    static func isWebEditorElement(_ element: AXUIElement, role: String? = nil) -> Bool {
        if role == "AXWebArea" { return true }
        var domClassList: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, "AXDOMClassList" as CFString, &domClassList) == .success {
            return true
        }
        var domID: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, "AXDOMIdentifier" as CFString, &domID) == .success,
           let str = domID as? String, !str.isEmpty
        {
            return true
        }
        var node = element
        for _ in 0..<64 {
            var parent: CFTypeRef?
            guard AXUIElementCopyAttributeValue(node, kAXParentAttribute as CFString, &parent) == .success,
                  let parent, CFGetTypeID(parent) == AXUIElementGetTypeID() else { break }
            node = parent as! AXUIElement
            var roleRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(node, kAXRoleAttribute as CFString, &roleRef) == .success,
                  let parentRole = roleRef as? String else { break }
            if parentRole == "AXWebArea" { return true }
            if parentRole == kAXWindowRole || parentRole == kAXApplicationRole { break }
        }
        return false
    }

    var isInProcess: Bool {
        if case .inProcessTextView = element { return true }
        return false
    }

    var isWebEditor: Bool {
        if role == "AXWebArea" { return true }
        guard case let .axElement(element) = element else { return false }
        return Self.isWebEditorElement(element, role: role)
    }

    var diagnosticApp: String {
        // Bundle IDs only. Avoid localized names, element descriptions and window titles.
        guard let id = bundleIdentifier, id.utf8.count <= 160,
              id.range(of: "^[A-Za-z0-9._-]+$", options: .regularExpression) != nil else { return "unknown" }
        return id
    }

    func withVerifiedAX(_ supportsVerifiedAX: Bool) -> InjectionTargetToken {
        InjectionTargetToken(
            appPID: appPID,
            bundleIdentifier: bundleIdentifier,
            element: element,
            windowTitle: windowTitle,
            supportsVerifiedAX: supportsVerifiedAX,
            role: role,
            acceptsText: acceptsText,
            postToBoundApp: postToBoundApp
        )
    }

    func matches(_ current: InjectionTargetToken) -> Bool {
        guard appPID == current.appPID else { return false }
        if let boundBundle = bundleIdentifier, let currentBundle = current.bundleIdentifier,
           boundBundle != currentBundle
        {
            return false
        }
        if let boundElement = element {
            guard let currentElement = current.element else { return false }
            return boundElement.matches(currentElement)
        }
        if current.element != nil {
            return false
        }
        if let boundTitle = windowTitle, let currentTitle = current.windowTitle,
           !boundTitle.isEmpty, !currentTitle.isEmpty, boundTitle != currentTitle
        {
            return false
        }
        return true
    }
}

/// InjectionStateMachine protects this cache with stateLock for both the main-thread HUD
/// probe and the injection queue. No window, element, or dictated text is retained.
struct TextInputCompatibility {
    private struct Control: Hashable {
        let pid: pid_t
        let bundle: String?
        let role: String?

        init(_ target: InjectionTargetToken) {
            pid = target.appPID
            bundle = target.bundleIdentifier
            role = target.role
        }
    }

    private var previewUntil: [Control: TimeInterval] = [:]

    // Muse 18.2 advertises a writable AXTextArea but fails caret verification even after relaunch.
    static func alwaysPreview(_ bundle: String?) -> Bool { bundle == "com.meta.endo" }

    func previewReason(for target: InjectionTargetToken, now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> String? {
        if Self.alwaysPreview(target.bundleIdentifier) { return "app_compatibility" }
        guard let until = previewUntil[Control(target)], now < until else { return nil }
        return "recent_ax_failure"
    }

    mutating func deferLiveWrites(for target: InjectionTargetToken, now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        guard target.supportsVerifiedAX, target.appPID > 0 else { return }
        previewUntil = previewUntil.filter { $0.value > now }
        previewUntil[Control(target)] = now + 30 * 60
    }
}

enum TargetProbeResult {
    case ready(InjectionTargetToken)
    case blockedSecureInput
    case unavailable(reason: String)
}

struct FocusedTargetSnapshot {
    let token: InjectionTargetToken
    let isSecure: Bool
    let supportsAtomicAX: Bool
}

/// Controllable low-level AX + HID boundary so unit tests can deterministically exercise
/// focus switches, selection changes, suffix mismatches, delayed/failing readbacks, and secure fields.
protocol TextInjectionBackend: AnyObject {
    var isAccessibilityTrusted: Bool { get }
    func registerForAccessibilityPrompt()
    func isSecureEventInputEnabled() -> Bool
    func captureFocusedTarget() -> FocusedTargetSnapshot?
    func readSelectedRange(for token: InjectionTargetToken) -> CFRange?
    func readSuffixBeforeCaret(for token: InjectionTargetToken, caretLocation: Int, utf16Length: Int) -> String?
    func setSelectedRange(_ range: CFRange, for token: InjectionTargetToken) -> Bool
    func setSelectedText(_ text: String, for token: InjectionTargetToken) -> AXTextWriteResult
    func replaceInProcessText(
        removedSuffix: String,
        insertText: String,
        target: InjectionTargetToken,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome?
    func postBackspace(count: Int, shouldContinue: () -> Bool) -> Bool
    func postUnicodeText(_ text: String, targetPID: pid_t?, shouldContinue: () -> Bool, beforeNextChunk: () -> Bool) -> Bool
}

extension TextInjectionBackend {
    func replaceInProcessText(
        removedSuffix: String,
        insertText: String,
        target: InjectionTargetToken,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome? {
        nil
    }
}

/// Simulated keyboard input via verified AX atomic replacement + guarded UTF-16 chunked CGEvent.
protocol TextInjecting: AnyObject {
    func backspace(count: Int, shouldContinue: () -> Bool) -> Bool
    func typeText(_ text: String, shouldContinue: () -> Bool) -> Bool
    func replaceSuffix(removedSuffix: String, insertText: String, shouldContinue: @escaping () -> Bool) -> Bool
    func probeTarget() -> TargetProbeResult
    func replaceSuffixChecked(
        removedSuffix: String,
        insertText: String,
        target: InjectionTargetToken?,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome
    func removeDraftChecked(
        removedSuffix: String,
        target: InjectionTargetToken?,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome
}

extension TextInjecting {
    func replaceSuffix(removedSuffix: String, insertText: String, shouldContinue: @escaping () -> Bool) -> Bool {
        guard backspace(count: removedSuffix.count, shouldContinue: shouldContinue) else {
            return false
        }
        return typeText(insertText, shouldContinue: shouldContinue)
    }

    func probeTarget() -> TargetProbeResult {
        .ready(
            InjectionTargetToken(
                appPID: 0,
                bundleIdentifier: nil,
                element: .synthetic("default-injector"),
                windowTitle: nil,
                supportsVerifiedAX: true
            )
        )
    }

    func replaceSuffixChecked(
        removedSuffix: String,
        insertText: String,
        target: InjectionTargetToken?,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome {
        guard shouldContinue() else { return .cancelled }
        let ok = replaceSuffix(removedSuffix: removedSuffix, insertText: insertText, shouldContinue: shouldContinue)
        if ok { return .succeeded }
        return shouldContinue() ? .targetConflict(reason: "legacy_replace_failed") : .cancelled
    }

    func removeDraftChecked(
        removedSuffix: String,
        target: InjectionTargetToken?,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome {
        guard shouldContinue() else { return .cancelled }
        guard !removedSuffix.isEmpty else { return .succeeded }
        let ok = backspace(count: removedSuffix.count, shouldContinue: shouldContinue)
        if ok { return .succeeded }
        return shouldContinue() ? .targetConflict(reason: "legacy_delete_failed") : .cancelled
    }
}

enum InjectionEventMarker {
    static let userData: Int64 = 0x4D415352494E4A
}

/// Production macOS Accessibility + HID CGEvent backend.
final class SystemTextInjectionBackend: TextInjectionBackend {
    private let backspaceKeyCode: CGKeyCode = 0x33 // kVK_Delete
    private let backspaceDelayMicros: useconds_t = 200
    private let bulkBackspaceDelayMicros: useconds_t = 600
    private let bulkBackspaceThreshold = 6
    private let chunkDelayMicros: useconds_t = 250
    private let ownPID: pid_t
    private let frontmostAppProvider: () -> (pid: pid_t, bundleID: String?)?
    private let keyWindowProvider: () -> NSWindow?
    private let mainThreadTimeout: TimeInterval
    private let menuLock = NSLock()
    private var menuTrackingDepth = 0
    private var menuObservers: [NSObjectProtocol] = []

    private static let blockedCredentialBundleIDs: Set<String> = [
        "com.apple.keychainaccess",
        "com.apple.Passwords",
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "org.keepassxc.keepassxc",
        "com.dashlane.Dashlane",
        "com.lastpass.LastPass",
        "in.sinew.Enpass-Desktop",
    ]

    init(
        ownPID: pid_t = ProcessInfo.processInfo.processIdentifier,
        frontmostAppProvider: (() -> (pid: pid_t, bundleID: String?)?)? = nil,
        keyWindowProvider: (() -> NSWindow?)? = nil,
        mainThreadTimeout: TimeInterval = 0.5
    ) {
        self.ownPID = ownPID
        self.frontmostAppProvider = frontmostAppProvider ?? {
            guard let front = NSWorkspace.shared.frontmostApplication else { return nil }
            return (front.processIdentifier, front.bundleIdentifier)
        }
        self.keyWindowProvider = keyWindowProvider ?? { NSApp?.keyWindow }
        self.mainThreadTimeout = max(0.02, mainThreadTimeout)

        let beginObs = NotificationCenter.default.addObserver(
            forName: NSMenu.didBeginTrackingNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.adjustMenuTracking(delta: 1)
        }
        let endObs = NotificationCenter.default.addObserver(
            forName: NSMenu.didEndTrackingNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.adjustMenuTracking(delta: -1)
        }
        self.menuObservers = [beginObs, endObs]
    }

    deinit {
        for obs in menuObservers {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    var isAccessibilityTrusted: Bool {
        AXIsProcessTrusted()
    }

    func registerForAccessibilityPrompt() {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let options = [key: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
    }

    func isSecureEventInputEnabled() -> Bool {
        IsSecureEventInputEnabled()
    }

    func captureFocusedTarget() -> FocusedTargetSnapshot? {
        guard let frontApp = frontmostAppProvider() else { return nil }
        let appPID = frontApp.pid
        let bundleID = frontApp.bundleID
        let isBlockedCredentialApp = bundleID.map { Self.blockedCredentialBundleIDs.contains($0) } ?? false

        guard appPID > 0 else { return nil }
        if appPID == ownPID {
            return captureInProcessFocusedTarget(
                appPID: appPID,
                bundleID: bundleID,
                isBlockedCredentialApp: isBlockedCredentialApp
            )
        }
        let axApp = AXUIElementCreateApplication(appPID)
        func focusedElement(_ root: AXUIElement) -> AXUIElement? {
            var value: CFTypeRef?
            guard AXUIElementCopyAttributeValue(root, kAXFocusedUIElementAttribute as CFString, &value) == .success,
                  let value, CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
            return (value as! AXUIElement)
        }
        // During activation, system-wide AX can lag behind NSWorkspace or
        // return cannotComplete. The front app can also vend a WebKit proxy
        // owned by its renderer process, so prefer its own focused element.
        var focused = focusedElement(axApp)
        if focused == nil, frontmostAppProvider()?.pid == appPID,
           let fallback = focusedElement(AXUIElementCreateSystemWide()) {
            var owner: pid_t = 0
            guard AXUIElementGetPid(fallback, &owner) == .success,
                  owner == appPID, owner != ownPID else { return nil }
            focused = fallback
        }

        var elementIdentity: InjectionElementIdentity?
        var isSecureElement = isBlockedCredentialApp
        var supportsAtomicAX = false
        var acceptsText = false
        var role: String?

        if let axElement = focused {
            elementIdentity = .axElement(axElement)
            var roleRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(axElement, kAXRoleAttribute as CFString, &roleRef) == .success {
                role = roleRef as? String
            }
            if isAXElementSecure(axElement, role: role) {
                isSecureElement = true
            } else if !isBlockedCredentialApp,
                      !TextInputCompatibility.alwaysPreview(bundleID),
                      !InjectionTargetToken.isWebEditorElement(axElement, role: role),
                      let role {
                supportsAtomicAX = checkAtomicAXSupport(axElement, role: role)
            }
            if !isSecureElement, let role {
                acceptsText = supportsAtomicAX || [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole].contains(role)
                if !acceptsText {
                    var editable: CFTypeRef?
                    acceptsText = AXUIElementCopyAttributeValue(axElement, "AXEditable" as CFString, &editable) == .success
                        && editable as? Bool == true
                }
            }
        }

        var hasFocusedWindow = false
        let windowTitle: String? = {
            // Element identity takes precedence in matches(). Avoid two extra
            // cross-process AX calls on every live update when it is known.
            guard elementIdentity == nil, appPID > 0 else { return nil }
            var windowObj: CFTypeRef?
            guard AXUIElementCopyAttributeValue(axApp, kAXFocusedWindowAttribute as CFString, &windowObj) == .success,
                  let windowObj, CFGetTypeID(windowObj) == AXUIElementGetTypeID()
            else { return nil }
            hasFocusedWindow = true
            let axWindow = windowObj as! AXUIElement
            var titleRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(axWindow, kAXTitleAttribute as CFString, &titleRef) == .success,
                  let title = titleRef as? String
            else { return nil }
            return title
        }()

        guard frontmostAppProvider()?.pid == appPID else { return nil }
        // Keep the existing forward-only keyboard path for opaque web editors.
        // Require an actual focused window, never a button or a menu item.
        if elementIdentity == nil && hasFocusedWindow { acceptsText = true }
        let token = InjectionTargetToken(
            appPID: appPID,
            bundleIdentifier: bundleID,
            element: elementIdentity,
            windowTitle: windowTitle,
            supportsVerifiedAX: supportsAtomicAX && !isSecureElement,
            role: role,
            acceptsText: acceptsText
        )
        return FocusedTargetSnapshot(
            token: token,
            isSecure: isSecureElement,
            supportsAtomicAX: supportsAtomicAX && !isSecureElement
        )
    }

    func readSelectedRange(for token: InjectionTargetToken) -> CFRange? {
        switch token.element {
        case let .inProcessTextView(ref):
            return Self.runOnMain(timeout: mainThreadTimeout) {
                guard let tv = self.liveFocusedInProcessTextView(ref) else { return nil }
                let range = tv.selectedRange()
                guard range.location != NSNotFound else { return nil }
                return CFRange(location: range.location, length: range.length)
            } ?? nil
        case let .axElement(element):
            var rangeRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
                  let axVal = rangeRef,
                  CFGetTypeID(axVal) == AXValueGetTypeID()
            else { return nil }
            var range = CFRange(location: 0, length: 0)
            guard AXValueGetValue(axVal as! AXValue, .cfRange, &range) else { return nil }
            return range
        case .synthetic, .none:
            return nil
        }
    }

    func readSuffixBeforeCaret(for token: InjectionTargetToken, caretLocation: Int, utf16Length: Int) -> String? {
        guard caretLocation >= utf16Length, utf16Length >= 0 else { return nil }
        switch token.element {
        case let .inProcessTextView(ref):
            if utf16Length == 0 { return "" }
            return Self.runOnMain(timeout: mainThreadTimeout) {
                guard let tv = self.liveFocusedInProcessTextView(ref) else { return nil }
                let nsText = tv.string as NSString
                guard caretLocation <= nsText.length else { return nil }
                return nsText.substring(with: NSRange(location: caretLocation - utf16Length, length: utf16Length))
            } ?? nil
        case let .axElement(element):
            if utf16Length == 0 { return "" }

            // Prefer parameterized range lookup so large documents are never copied in full.
            var queryRange = CFRange(location: caretLocation - utf16Length, length: utf16Length)
            if let axRange = AXValueCreate(.cfRange, &queryRange) {
                var sliceObj: CFTypeRef?
                let err = AXUIElementCopyParameterizedAttributeValue(
                    element,
                    kAXStringForRangeParameterizedAttribute as CFString,
                    axRange,
                    &sliceObj
                )
                if err == .success, let slice = sliceObj as? String {
                    return slice
                }
            }

            var valueRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
                  let axText = valueRef as? NSString
            else { return nil }
            if axText.length > 65536 { return nil }
            guard caretLocation <= axText.length else { return nil }
            return axText.substring(with: NSRange(location: caretLocation - utf16Length, length: utf16Length))
        case .synthetic, .none:
            return nil
        }
    }

    func setSelectedRange(_ range: CFRange, for token: InjectionTargetToken) -> Bool {
        switch token.element {
        case let .inProcessTextView(ref):
            guard range.location >= 0, range.length >= 0 else { return false }
            return Self.runOnMain(timeout: mainThreadTimeout) {
                guard let tv = self.liveFocusedInProcessTextView(ref), tv.isEditable, !tv.hasMarkedText() else {
                    return false
                }
                let nsLen = (tv.string as NSString).length
                guard range.location <= nsLen, range.location + range.length <= nsLen else { return false }
                tv.setSelectedRange(NSRange(location: range.location, length: range.length))
                return true
            } ?? false
        case let .axElement(element):
            var mutable = range
            guard let axRange = AXValueCreate(.cfRange, &mutable) else { return false }
            return AXUIElementSetAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, axRange) == .success
        case .synthetic, .none:
            return false
        }
    }

    func setSelectedText(_ text: String, for token: InjectionTargetToken) -> AXTextWriteResult {
        switch token.element {
        case .inProcessTextView:
            // Never bypass the transaction or overwrite a user selection via the AX adapter.
            return replaceInProcessText(removedSuffix: "", insertText: text, target: token,
                                        shouldContinue: { true }) == .succeeded ? .succeeded : .failed
        case let .axElement(element):
            let err = AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, text as CFTypeRef)
            switch err {
            case .success:
                return .succeeded
            case .attributeUnsupported, .actionUnsupported, .notImplemented, .illegalArgument:
                return .unsupported
            default:
                return .failed
            }
        case .synthetic, .none:
            return .unsupported
        }
    }

    /// Executes an in-process AppKit replacement as ONE atomic main-thread transaction:
    /// re-verifies cancellation, secure input, menu tracking, window/responder/field-editor owner,
    /// IME marked text, empty selection, and suffix match immediately before committing, and gates
    /// the actual buffer mutation through `MainThreadCommitGate` so timeouts never produce late writes.
    func replaceInProcessText(
        removedSuffix: String,
        insertText: String,
        target: InjectionTargetToken,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome? {
        guard case let .inProcessTextView(ref) = target.element else { return nil }
        let execution = Self.runOnMainTransactional(timeout: mainThreadTimeout) { gate -> TextInjectionOutcome in
            guard shouldContinue() else { return .cancelled }
            if self.isSecureEventInputEnabled() {
                return .blockedSecureInput
            }
            if self.isMenuTrackingActive() {
                return .targetConflict(reason: "menu_tracking_active")
            }
            guard let tv = self.liveFocusedInProcessTextView(ref) else {
                return .targetConflict(reason: "focus_changed")
            }
            if Self.isInProcessTextViewSecure(tv) {
                return .blockedSecureInput
            }
            guard tv.isEditable else {
                return .targetConflict(reason: "in_process_not_editable")
            }
            guard !tv.hasMarkedText() else {
                return .targetConflict(reason: "ime_marked_text")
            }

            let currentRange = tv.selectedRange()
            guard currentRange.location != NSNotFound else {
                return .targetConflict(reason: "selection_unreadable")
            }
            guard currentRange.length == 0 else {
                return .targetConflict(reason: "non_empty_selection")
            }
            let removedUTF16Len = removedSuffix.utf16.count
            let nsText = tv.string as NSString
            guard currentRange.location >= removedUTF16Len, currentRange.location <= nsText.length else {
                return .targetConflict(reason: "caret_before_suffix")
            }
            let replaceRange = NSRange(location: currentRange.location - removedUTF16Len, length: removedUTF16Len)
            if removedUTF16Len > 0 {
                guard nsText.substring(with: replaceRange) == removedSuffix else {
                    return .targetConflict(reason: "suffix_mismatch")
                }
            }
            if removedSuffix.isEmpty && insertText.isEmpty {
                return shouldContinue() ? .succeeded : .cancelled
            }

            guard shouldContinue(), gate.isStillValid else {
                return shouldContinue() ? .targetConflict(reason: "in_process_main_thread_timeout") : .cancelled
            }
            guard Self.validateEdit(tv, range: replaceRange, replacement: insertText) else {
                return .targetConflict(reason: "in_process_write_vetoed")
            }

            // Re-verify all invariants after delegate returns (in case delegate spun RunLoop or stalled),
            // then acquire the commit gate atomically before mutating textStorage.
            guard shouldContinue() else { return .cancelled }
            if self.isSecureEventInputEnabled() || Self.isInProcessTextViewSecure(tv) {
                return .blockedSecureInput
            }
            if self.isMenuTrackingActive() {
                return .targetConflict(reason: "menu_tracking_active")
            }
            guard self.liveFocusedInProcessTextView(ref) === tv, tv.isEditable else {
                return .targetConflict(reason: "focus_changed")
            }
            guard !tv.hasMarkedText() else {
                return .targetConflict(reason: "ime_marked_text")
            }
            let postDelegateRange = tv.selectedRange()
            guard postDelegateRange == currentRange else {
                return .targetConflict(reason: postDelegateRange.length != 0 ? "non_empty_selection" : "caret_moved")
            }
            let postDelegateNS = tv.string as NSString
            guard postDelegateRange.location <= postDelegateNS.length else {
                return .targetConflict(reason: "caret_before_suffix")
            }
            if removedUTF16Len > 0 {
                guard postDelegateNS.substring(with: replaceRange) == removedSuffix else {
                    return .targetConflict(reason: "suffix_mismatch")
                }
            }
            let previous = tv.allowsUndo ? tv.textStorage?.attributedSubstring(from: replaceRange) : nil
            guard gate.tryBeginCommit() else {
                return .targetConflict(reason: "in_process_main_thread_timeout")
            }
            // The timeout gate is now irrevocable. Authorize the edit against one
            // generation + focus snapshot after all AppKit callbacks. Neither lock
            // is held while talking to the editor or while acquiring the other.
            guard shouldContinue() else { return .cancelled }

            tv.replaceCharacters(in: replaceRange, with: insertText)
            if let previous {
                Self.registerUndo(in: tv, ref: ref, at: replaceRange.location, replacing: insertText, with: previous)
            }
            tv.didChangeText()
            let expectedLocation = replaceRange.location + insertText.utf16.count
            let updatedNS = tv.string as NSString
            let clampedCaret = NSRange(location: min(expectedLocation, updatedNS.length), length: 0)
            tv.setSelectedRange(clampedCaret)
            tv.scrollRangeToVisible(clampedCaret)

            let verifiedRange = tv.selectedRange()
            guard verifiedRange.length == 0, verifiedRange.location == expectedLocation else {
                return .writeUncertain(reason: "post_write_caret_mismatch")
            }
            if !insertText.isEmpty {
                let finalNS = tv.string as NSString
                let insertedLen = insertText.utf16.count
                guard verifiedRange.location >= insertedLen, verifiedRange.location <= finalNS.length else {
                    return .writeUncertain(reason: "post_write_text_unreadable")
                }
                let written = finalNS.substring(with: NSRange(location: verifiedRange.location - insertedLen, length: insertedLen))
                guard written == insertText else {
                    return .writeUncertain(reason: "post_write_text_mismatch")
                }
            }
            return .succeeded
        }

        switch execution {
        case let .completed(outcome):
            return outcome
        case .timedOutBeforeCommit:
            return .targetConflict(reason: "in_process_main_thread_timeout")
        case .timedOutAfterCommit:
            return .writeUncertain(reason: "in_process_write_timeout")
        }
    }

    func postBackspace(count: Int, shouldContinue: () -> Bool) -> Bool {
        guard count > 0 else { return shouldContinue() }
        let source = CGEventSource(stateID: .hidSystemState)
        let delayMicros = count > bulkBackspaceThreshold ? bulkBackspaceDelayMicros : backspaceDelayMicros
        for idx in 0 ..< count {
            guard shouldContinue() else { return false }
            let down = CGEvent(keyboardEventSource: source, virtualKey: backspaceKeyCode, keyDown: true)
            let up = CGEvent(keyboardEventSource: source, virtualKey: backspaceKeyCode, keyDown: false)
            markInjected(down)
            markInjected(up)
            guard shouldContinue() else { return false }
            down?.post(tap: .cghidEventTap)
            up?.post(tap: .cghidEventTap)
            if idx + 1 < count {
                usleep(delayMicros)
            }
        }
        return shouldContinue()
    }

    func postUnicodeText(_ text: String, targetPID: pid_t?, shouldContinue: () -> Bool, beforeNextChunk: () -> Bool) -> Bool {
        guard !text.isEmpty else { return shouldContinue() }
        let source = CGEventSource(stateID: .hidSystemState)
        let chunks = TextInjector.chunkUTF16(text)
        for (idx, chunk) in chunks.enumerated() {
            guard shouldContinue() else { return false }
            if idx > 0 && !beforeNextChunk() { return false }
            var utf16 = chunk
            guard
                let down = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: true),
                let up = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: false)
            else { return false }
            down.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
            up.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
            markInjected(down)
            markInjected(up)
            guard shouldContinue() else { return false }
            if let targetPID {
                guard targetPID > 0, targetPID != ownPID, frontmostAppProvider()?.pid == targetPID,
                      shouldContinue() else { return false }
                down.flags = []
                up.flags = []
                down.postToPid(targetPID)
                up.postToPid(targetPID)
            } else {
                guard let frontPID = frontmostAppProvider()?.pid,
                      frontPID > 0, frontPID != ownPID,
                      shouldContinue() else { return false }
                down.post(tap: .cghidEventTap)
                up.post(tap: .cghidEventTap)
            }
            if idx + 1 < chunks.count {
                usleep(chunkDelayMicros)
            }
        }
        return shouldContinue()
    }

    // MARK: - In-process AppKit helpers (strictly main-thread confined, zero AX IPC)

    // shouldChangeText can register undo before we know whether the edit will commit.
    // Scope suppression to this editor and restore it even when the delegate vetoes.
    private static func validateEdit(_ view: NSTextView, range: NSRange, replacement: String) -> Bool {
        let allowsUndo = view.allowsUndo
        if allowsUndo {
            view.breakUndoCoalescing()
            view.allowsUndo = false
        }
        defer { if allowsUndo { view.allowsUndo = true } }
        return view.shouldChangeText(in: range, replacementString: replacement)
    }

    private static func utf16Digest(_ text: NSString) -> UInt64 {
        var hash: UInt64 = 0xcbf29ce484222325
        let count = text.length
        for idx in 0 ..< count {
            hash ^= UInt64(text.character(at: idx))
            hash &*= 0x100000001b3
        }
        return hash
    }

    // Register only a committed delta. During undo the inverse is recorded as redo
    // by the same manager. Keep the original attributes and never retain the view.
    private static func registerUndo(
        in view: NSTextView, ref: WeakTextViewRef, at location: Int,
        replacing expected: String, with original: NSAttributedString
    ) {
        let range = NSRange(location: location, length: expected.utf16.count)
        let snapshot = view.string as NSString
        let length = snapshot.length
        let digest = utf16Digest(snapshot)
        view.undoManager?.registerUndo(withTarget: view) { editor in
            // A window field editor can be reassigned, and settings can be reloaded.
            func matchesEdit() -> Bool {
                guard editor.isEditable, !editor.hasMarkedText(), !Self.isInProcessTextViewSecure(editor),
                      ref.matches(WeakTextViewRef(editor)) else { return false }
                let current = editor.string as NSString
                return current.length == length && NSMaxRange(range) <= length
                    && current.substring(with: range) == expected
                    && Self.utf16Digest(current) == digest
            }
            guard matchesEdit(), Self.validateEdit(editor, range: range, replacement: original.string),
                  matchesEdit(), let storage = editor.textStorage else { return }
            let inverse = storage.attributedSubstring(from: range)
            storage.replaceCharacters(in: range, with: original)
            registerUndo(in: editor, ref: ref, at: location, replacing: original.string, with: inverse)
            editor.didChangeText()
            let updatedLen = (editor.string as NSString).length
            let caret = NSRange(location: min(location + original.length, updatedLen), length: 0)
            editor.setSelectedRange(caret)
            editor.scrollRangeToVisible(caret)
        }
    }

    private func adjustMenuTracking(delta: Int) {
        menuLock.lock()
        menuTrackingDepth = max(0, menuTrackingDepth + delta)
        menuLock.unlock()
    }

    private func isMenuTrackingActive() -> Bool {
        precondition(Thread.isMainThread)
        menuLock.lock()
        let depth = menuTrackingDepth
        menuLock.unlock()
        return depth > 0 || RunLoop.current.currentMode == .eventTracking
    }

    private static func isInProcessTextViewSecure(_ textView: NSTextView) -> Bool {
        precondition(Thread.isMainThread)
        let className = NSStringFromClass(type(of: textView)).lowercased()
        return (textView.delegate is NSSecureTextField)
            || className.contains("secure")
            || (textView.accessibilitySubrole() == .secureTextField)
    }

    private func captureInProcessFocusedTarget(
        appPID: pid_t,
        bundleID: String?,
        isBlockedCredentialApp: Bool
    ) -> FocusedTargetSnapshot? {
        Self.runOnMain(timeout: mainThreadTimeout) {
            guard self.frontmostAppProvider()?.pid == appPID else { return nil }
            guard !self.isMenuTrackingActive() else { return nil }
            guard let window = self.keyWindowProvider(),
                  window.attachedSheet == nil,
                  window.sheetParent == nil
            else { return nil }
            let responder = window.firstResponder
            var elementIdentity: InjectionElementIdentity?
            var isSecureElement = isBlockedCredentialApp
            var supportsAtomic = false
            var acceptsText = false
            var role: String?

            if let textView = responder as? NSTextView {
                if textView.isFieldEditor && textView.delegate == nil {
                    return nil
                }
                let isSecureText = Self.isInProcessTextViewSecure(textView)
                elementIdentity = .inProcessTextView(WeakTextViewRef(textView))
                role = textView.isFieldEditor ? (kAXTextFieldRole as String) : (kAXTextAreaRole as String)
                if isSecureText {
                    isSecureElement = true
                } else if !isBlockedCredentialApp, textView.isEditable {
                    acceptsText = true
                    let selection = textView.selectedRange()
                    if !TextInputCompatibility.alwaysPreview(bundleID),
                       !textView.hasMarkedText(),
                       selection.location != NSNotFound,
                       selection.length == 0
                    {
                        supportsAtomic = true
                    }
                }
            } else if responder is NSSecureTextField {
                isSecureElement = true
            }

            if !isSecureElement && !acceptsText {
                return nil
            }
            let windowTitle: String? = elementIdentity == nil ? window.title : nil
            guard self.frontmostAppProvider()?.pid == appPID else { return nil }
            let token = InjectionTargetToken(
                appPID: appPID,
                bundleIdentifier: bundleID,
                element: elementIdentity,
                windowTitle: windowTitle,
                supportsVerifiedAX: supportsAtomic && !isSecureElement,
                role: role,
                acceptsText: acceptsText
            )
            return FocusedTargetSnapshot(
                token: token,
                isSecure: isSecureElement,
                supportsAtomicAX: supportsAtomic && !isSecureElement
            )
        } ?? nil
    }

    private func liveFocusedInProcessTextView(_ ref: WeakTextViewRef) -> NSTextView? {
        precondition(Thread.isMainThread)
        guard frontmostAppProvider()?.pid == ownPID,
              !isMenuTrackingActive(),
              let window = keyWindowProvider(),
              window.attachedSheet == nil,
              window.sheetParent == nil,
              let tv = ref.textView,
              tv.window === window,
              window.firstResponder === tv
        else { return nil }
        if ref.isFieldEditor {
            guard tv.isFieldEditor,
                  ref.ownerInstanceID != 0,
                  let expectedOwner = ref.fieldEditorOwner,
                  let currentOwner = tv.delegate as AnyObject?,
                  currentOwner === expectedOwner
            else { return nil }
        } else if tv.isFieldEditor {
            return nil
        }
        return tv
    }

    /// Runs `work` on the main thread with a bounded wait and explicit pre-commit / post-commit gate.
    /// If the wait expires before `gate.tryBeginCommit()`, returns `.timedOutBeforeCommit` and ensures
    /// `tryBeginCommit()` will return `false` when the main thread reaches it (zero late writes).
    static func runOnMainTransactional<T>(
        timeout: TimeInterval,
        postCommitGrace: TimeInterval = 2.0,
        _ work: @escaping (MainThreadCommitGate) -> T
    ) -> MainThreadExecutionOutcome<T> {
        let gate = MainThreadCommitGate()
        if Thread.isMainThread {
            _ = gate.tryClaimForExecution()
            let value = work(gate)
            gate.markCompleted()
            return .completed(value)
        }
        let resultLock = NSLock()
        var result: T?
        let sem = DispatchSemaphore(value: 0)
        DispatchQueue.main.async {
            guard gate.tryClaimForExecution() else { return }
            let value = work(gate)
            resultLock.lock()
            result = value
            resultLock.unlock()
            gate.markCompleted()
            sem.signal()
        }
        if sem.wait(timeout: .now() + timeout) == .timedOut {
            if gate.tryTimeOutBeforeCommit() {
                return .timedOutBeforeCommit
            }
            if !gate.hasCompleted {
                _ = sem.wait(timeout: .now() + postCommitGrace)
            }
            resultLock.lock()
            let maybeResult = result
            resultLock.unlock()
            if let value = maybeResult, gate.hasCompleted {
                return .completed(value)
            }
            return .timedOutAfterCommit
        }
        resultLock.lock()
        let value = result
        resultLock.unlock()
        if let value {
            return .completed(value)
        }
        return .timedOutAfterCommit
    }

    /// Convenience wrapper for read-only main-thread queries.
    static func runOnMain<T>(timeout: TimeInterval, _ work: @escaping () -> T) -> T? {
        switch runOnMainTransactional(timeout: timeout, { _ in work() }) {
        case let .completed(value):
            return value
        case .timedOutBeforeCommit, .timedOutAfterCommit:
            return nil
        }
    }

    // MARK: - Private AX inspection helpers

    private func isAXElementSecure(_ element: AXUIElement, role: String?) -> Bool {
        var subroleRef: CFTypeRef?
        let subrole = (AXUIElementCopyAttributeValue(element, kAXSubroleAttribute as CFString, &subroleRef) == .success)
            ? (subroleRef as? String ?? "")
            : ""
        if subrole == (kAXSecureTextFieldSubrole as String) {
            return true
        }
        let combined = "\(role ?? "") \(subrole)".lowercased()
        return combined.contains("secure") || combined.contains("password")
    }

    private func checkAtomicAXSupport(_ element: AXUIElement, role: String) -> Bool {
        let allowed = [kAXTextAreaRole as String, kAXTextFieldRole as String, kAXComboBoxRole as String]
        if !allowed.contains(role) {
            // A custom role also needs an affirmative editable flag.
            var editable: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, "AXEditable" as CFString, &editable) == .success,
                  editable as? Bool == true else { return false }
        }

        var selectedTextSettable: DarwinBoolean = false
        guard AXUIElementIsAttributeSettable(element, kAXSelectedTextAttribute as CFString, &selectedTextSettable) == .success,
              selectedTextSettable.boolValue
        else { return false }

        var rangeSettable: DarwinBoolean = false
        guard AXUIElementIsAttributeSettable(element, kAXSelectedTextRangeAttribute as CFString, &rangeSettable) == .success,
              rangeSettable.boolValue
        else { return false }

        // Confirm current selection range is actually readable (excludes Electron/WebView fakes).
        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
              let axVal = rangeRef,
              CFGetTypeID(axVal) == AXValueGetTypeID()
        else { return false }

        var probeRange = CFRange(location: 0, length: 0)
        guard AXValueGetValue(axVal as! AXValue, .cfRange, &probeRange),
              probeRange.location >= 0, probeRange.length == 0 else { return false }

        // Confirm text before caret is also readable via parameterized slice or bounded AXValue,
        // so Electron/WebView controls that cannot verify suffixes stage drafts in HUD instead.
        let probeLength = min(2, probeRange.location)
        var sliceRange = CFRange(location: probeRange.location - probeLength, length: probeLength)
        if let axRange = AXValueCreate(.cfRange, &sliceRange) {
            var sliceObj: CFTypeRef?
            if AXUIElementCopyParameterizedAttributeValue(
                element,
                kAXStringForRangeParameterizedAttribute as CFString,
                axRange,
                &sliceObj
            ) == .success, let slice = sliceObj as? String, slice.utf16.count == probeLength {
                return true
            }
        }
        var valueRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
           let axText = valueRef as? NSString,
           axText.length <= 65536, probeRange.location <= axText.length
        {
            return true
        }
        return false
    }

    private func markInjected(_ event: CGEvent?) {
        event?.setIntegerValueField(.eventSourceUserData, value: InjectionEventMarker.userData)
    }
}

final class TextInjector: TextInjecting {
    private let backend: TextInjectionBackend
    static let maxUnicodeChunkCodeUnits = 16

    init(backend: TextInjectionBackend = SystemTextInjectionBackend()) {
        self.backend = backend
    }

    var isAccessibilityTrusted: Bool {
        backend.isAccessibilityTrusted
    }

    /// 首次启动时调用一次，让系统把本 App 加入辅助功能列表（会弹系统对话框）。
    func registerForAccessibilityPrompt() {
        backend.registerForAccessibilityPrompt()
    }

    /// Packs text into UTF-16 chunks (<= 16 code units) without ever splitting a Swift Character
    /// or combining newlines with regular characters. macOS CGEvent supports up to 20 UTF-16 units.
    static func chunkUTF16(_ text: String, maxCodeUnits: Int = maxUnicodeChunkCodeUnits) -> [[UniChar]] {
        let limit = max(1, min(20, maxCodeUnits))
        var chunks: [[UniChar]] = []
        var current: [UniChar] = []
        current.reserveCapacity(limit)

        for char in text {
            let units = Array(String(char).utf16)
            if char.isNewline {
                if !current.isEmpty {
                    chunks.append(current)
                    current.removeAll(keepingCapacity: true)
                }
                chunks.append(units)
                continue
            }
            if !current.isEmpty && current.count + units.count > limit {
                chunks.append(current)
                current.removeAll(keepingCapacity: true)
            }
            if units.count > limit {
                chunks.append(units)
            } else {
                current.append(contentsOf: units)
            }
        }
        if !current.isEmpty {
            chunks.append(current)
        }
        return chunks
    }

    func probeTarget() -> TargetProbeResult {
        if backend.isSecureEventInputEnabled() {
            return .blockedSecureInput
        }
        guard let snapshot = backend.captureFocusedTarget() else {
            return .unavailable(reason: "no_focused_target")
        }
        if snapshot.isSecure {
            return .blockedSecureInput
        }
        return .ready(snapshot.token)
    }

    func replaceSuffix(removedSuffix: String, insertText: String, shouldContinue: @escaping () -> Bool) -> Bool {
        replaceSuffixChecked(
            removedSuffix: removedSuffix,
            insertText: insertText,
            target: nil,
            shouldContinue: shouldContinue
        ) == .succeeded
    }

    func replaceSuffixChecked(
        removedSuffix: String,
        insertText: String,
        target: InjectionTargetToken?,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome {
        guard shouldContinue() else { return .cancelled }

        // Security gate runs FIRST on every injection path (including pure inserts & empty no-ops).
        if backend.isSecureEventInputEnabled() {
            return .blockedSecureInput
        }
        guard let snapshot = backend.captureFocusedTarget() else {
            return .targetConflict(reason: "no_focused_target")
        }
        if snapshot.isSecure {
            return .blockedSecureInput
        }
        if let boundTarget = target, !boundTarget.matches(snapshot.token) {
            return .targetConflict(reason: "focus_changed")
        }

        // In-process AppKit targets MUST execute as a single main-thread atomic transaction
        // and NEVER downgrade to blind CGEvent keystrokes (even if selection/IME/timeout fails).
        if snapshot.token.isInProcess || target?.isInProcess == true {
            guard snapshot.token.isInProcess else {
                return .targetConflict(reason: "focus_changed")
            }
            if let outcome = backend.replaceInProcessText(
                removedSuffix: removedSuffix,
                insertText: insertText,
                target: snapshot.token,
                shouldContinue: shouldContinue
            ) {
                return outcome
            }
            return .targetConflict(reason: "in_process_transaction_unavailable")
        }

        if removedSuffix.isEmpty && insertText.isEmpty {
            return shouldContinue() ? .succeeded : .cancelled
        }

        // Native verified AX path: strictly distinguish AX unsupported, target conflicts,
        // and uncertain post-write readbacks.
        let useVerifiedAX = snapshot.supportsAtomicAX && (target?.supportsVerifiedAX ?? true)
        if useVerifiedAX {
            return tryAtomicAXReplace(
                removedSuffix: removedSuffix,
                insertText: insertText,
                token: snapshot.token,
                shouldContinue: shouldContinue
            )
        }

        // If the utterance was originally bound to an AX-verified control and AX suddenly disappeared,
        // treat as a conflict rather than blindly falling back to simulated keyboard events.
        if let boundTarget = target, boundTarget.supportsVerifiedAX {
            return .targetConflict(reason: "ax_capability_lost")
        }

        // Non-AX target (Electron / WebView / Terminal):
        // NEVER send blind backspaces when we cannot verify what characters sit before the caret!
        if !removedSuffix.isEmpty {
            return .axUnsupported(reason: "unverifiable_delete")
        }

        if let range = backend.readSelectedRange(for: snapshot.token), range.length != 0 {
            return .targetConflict(reason: "non_empty_selection")
        }

        // Pure forward insert on a confirmed non-secure, stable bound target via UTF-16 chunked CGEvent.
        guard shouldContinue() else { return .cancelled }
        var interrupted: TextInjectionOutcome?
        let destination = target?.postToBoundApp == true ? snapshot.token.appPID : nil
        let ok = backend.postUnicodeText(insertText, targetPID: destination, shouldContinue: shouldContinue) {
            // A long final consists of several keyboard events. The app can
            // move focus programmatically without generating a mouse/key tap.
            if backend.isSecureEventInputEnabled() {
                interrupted = .blockedSecureInput
            } else if let current = backend.captureFocusedTarget() {
                if current.isSecure {
                    interrupted = .blockedSecureInput
                } else if !snapshot.token.matches(current.token) {
                    interrupted = .targetConflict(reason: "post_write_focus_changed")
                } else if let range = backend.readSelectedRange(for: current.token), range.length != 0 {
                    interrupted = .writeUncertain(reason: "selection_during_insert")
                }
            } else {
                interrupted = .writeUncertain(reason: "focus_unavailable_during_insert")
            }
            return interrupted == nil && shouldContinue()
        }
        if !shouldContinue() { return .cancelled }
        if let interrupted { return interrupted }
        if ok {
            return .succeeded
        }
        return shouldContinue() ? .writeUncertain(reason: "cgevent_type_interrupted") : .cancelled
    }

    func removeDraftChecked(
        removedSuffix: String,
        target: InjectionTargetToken?,
        shouldContinue: @escaping () -> Bool
    ) -> TextInjectionOutcome {
        guard shouldContinue() else { return .cancelled }
        if backend.isSecureEventInputEnabled() {
            return .blockedSecureInput
        }
        guard !removedSuffix.isEmpty else {
            return .succeeded
        }
        // Filtered draft removal uses the exact same secure + target + suffix verification contract
        // with empty insertText, guaranteeing we NEVER blind-delete user text.
        return replaceSuffixChecked(
            removedSuffix: removedSuffix,
            insertText: "",
            target: target,
            shouldContinue: shouldContinue
        )
    }

    func backspace(count: Int, shouldContinue: () -> Bool) -> Bool {
        guard shouldContinue() else { return false }
        if isSecureTargetActive() { return false }
        guard count > 0 else { return shouldContinue() }
        return backend.postBackspace(count: count, shouldContinue: shouldContinue)
    }

    func typeText(_ text: String, shouldContinue: () -> Bool) -> Bool {
        guard shouldContinue() else { return false }
        if isSecureTargetActive() { return false }
        guard !text.isEmpty else { return shouldContinue() }
        return backend.postUnicodeText(text, targetPID: nil, shouldContinue: shouldContinue) { !isSecureTargetActive() }
    }

    // MARK: - Verified Atomic AX Replacement (No Blind Fallbacks)

    private func isSecureTargetActive() -> Bool {
        if backend.isSecureEventInputEnabled() { return true }
        if let snapshot = backend.captureFocusedTarget(), snapshot.isSecure { return true }
        return false
    }

    private func tryAtomicAXReplace(
        removedSuffix: String,
        insertText: String,
        token: InjectionTargetToken,
        shouldContinue: () -> Bool
    ) -> TextInjectionOutcome {
        guard let currentRange = backend.readSelectedRange(for: token) else {
            return removedSuffix.isEmpty
                ? .axUnsupported(reason: "selection_unreadable")
                : .targetConflict(reason: "selection_unreadable")
        }
        // Never overwrite an active non-empty selection (user selected text or editor autocomplete preview).
        guard currentRange.length == 0 else {
            return .targetConflict(reason: "non_empty_selection")
        }

        let removedUTF16Len = removedSuffix.utf16.count
        guard currentRange.location >= removedUTF16Len else {
            return .targetConflict(reason: "caret_before_suffix")
        }

        if removedUTF16Len > 0 {
            guard let actualSuffix = backend.readSuffixBeforeCaret(
                for: token,
                caretLocation: currentRange.location,
                utf16Length: removedUTF16Len
            ) else {
                return .targetConflict(reason: "suffix_unreadable")
            }
            guard actualSuffix == removedSuffix else {
                return .targetConflict(reason: "suffix_mismatch")
            }
        }

        guard shouldContinue() else { return .cancelled }

        if removedUTF16Len > 0 {
            let replaceRange = CFRange(location: currentRange.location - removedUTF16Len, length: removedUTF16Len)
            guard backend.setSelectedRange(replaceRange, for: token) else {
                return .targetConflict(reason: "select_range_failed")
            }
            guard let selected = backend.readSelectedRange(for: token) else {
                let restored = backend.setSelectedRange(currentRange, for: token)
                return restored ? .targetConflict(reason: "selection_unreadable")
                    : .writeUncertain(reason: "selection_unreadable_caret_unrestored")
            }
            guard selected.location == replaceRange.location, selected.length == replaceRange.length
            else { return .targetConflict(reason: "selection_not_confirmed") }
            guard shouldContinue(), !backend.isSecureEventInputEnabled() else {
                _ = backend.setSelectedRange(currentRange, for: token)
                return shouldContinue() ? .blockedSecureInput : .cancelled
            }
        }

        // Attempt atomic AX text write.
        switch backend.setSelectedText(insertText, for: token) {
        case .succeeded:
            break
        case .unsupported:
            if removedUTF16Len > 0 {
                let restored = backend.setSelectedRange(currentRange, for: token)
                if !restored {
                    return .writeUncertain(reason: "ax_unsupported_caret_unrestored")
                }
                return .targetConflict(reason: "ax_unsupported_with_delete")
            }
            // Confirmed nothing was written and caret never moved.
            return .axUnsupported(reason: "ax_set_selected_text_unsupported")
        case .failed:
            if removedUTF16Len > 0 {
                let restored = backend.setSelectedRange(currentRange, for: token)
                if !restored {
                    // Selection may still cover `removedSuffix` — forbid any blind retry/backspace.
                    return .writeUncertain(reason: "ax_write_failed_caret_unrestored")
                }
            }
            return .targetConflict(reason: "ax_write_failed")
        }

        // The write may already be visible. Only reads are allowed past this point.
        let expectedLocation = currentRange.location - removedUTF16Len + insertText.utf16.count
        return verifyWrite(token: token, expectedLocation: expectedLocation, text: insertText,
                           shouldContinue: shouldContinue)
    }

    private func verifyWrite(
        token: InjectionTargetToken, expectedLocation: Int, text: String,
        shouldContinue: () -> Bool
    ) -> TextInjectionOutcome {
        let start = ProcessInfo.processInfo.systemUptime
        var reason = "post_write_range_unreadable"
        // Most native editors confirm immediately. Allow delayed accessibility
        // updates extra reads on the injection queue, never the event tap.
        for offset in [0.0, 0.030, 0.080, 0.160] {
            guard shouldContinue() else { return .cancelled }
            if offset > 0 {
                let remaining = start + offset - ProcessInfo.processInfo.systemUptime
                if remaining > 0 { Thread.sleep(forTimeInterval: remaining) }
            }
            guard shouldContinue() else { return .cancelled }
            guard !backend.isSecureEventInputEnabled() else { return .blockedSecureInput }
            if offset > 0 {
                guard let current = backend.captureFocusedTarget() else {
                    return .writeUncertain(reason: "focus_unavailable_after_write")
                }
                guard !current.isSecure else { return .blockedSecureInput }
                guard token.matches(current.token) else { return .targetConflict(reason: "post_write_focus_changed") }
                guard shouldContinue() else { return .cancelled }
            }
            guard let range = backend.readSelectedRange(for: token) else {
                reason = "post_write_range_unreadable"
                continue
            }
            guard range.length == 0, range.location == expectedLocation else {
                reason = range.length == 0 ? "post_write_caret_mismatch" : "post_write_selection_active"
                continue
            }
            if !text.isEmpty {
                guard let written = backend.readSuffixBeforeCaret(
                    for: token, caretLocation: range.location, utf16Length: text.utf16.count
                ) else {
                    reason = "post_write_text_unreadable"
                    continue
                }
                guard written == text else {
                    reason = "post_write_text_mismatch"
                    continue
                }
            }
            guard shouldContinue() else { return .cancelled }
            if offset > 0 {
                AppLogger.log("injection_readback_recovered reason=\(reason) retry_ms=\(Int(offset * 1000))")
            }
            return .succeeded
        }
        return shouldContinue() ? .writeUncertain(reason: reason) : .cancelled
    }
}
