import ApplicationServices
import Carbon
import Cocoa

/// Simulated keyboard input via AX atomic replacement + chunked CGEvent (TDD §4.3).
protocol TextInjecting: AnyObject {
    func backspace(count: Int, shouldContinue: () -> Bool) -> Bool
    func typeText(_ text: String, shouldContinue: () -> Bool) -> Bool
    func replaceSuffix(removedSuffix: String, insertText: String, shouldContinue: () -> Bool) -> Bool
}

extension TextInjecting {
    func replaceSuffix(removedSuffix: String, insertText: String, shouldContinue: () -> Bool) -> Bool {
        guard backspace(count: removedSuffix.count, shouldContinue: shouldContinue) else {
            return false
        }
        return typeText(insertText, shouldContinue: shouldContinue)
    }
}

enum InjectionEventMarker {
    static let userData: Int64 = 0x4D415352494E4A
}

final class TextInjector: TextInjecting {
    private let backspaceKeyCode: CGKeyCode = 0x33 // kVK_Delete
    private let backspaceDelayMicros: useconds_t = 200
    private let bulkBackspaceDelayMicros: useconds_t = 600
    private let bulkBackspaceThreshold = 6
    private let chunkDelayMicros: useconds_t = 250
    static let maxUnicodeChunkCodeUnits = 16

    var isAccessibilityTrusted: Bool {
        AXIsProcessTrusted()
    }

    /// 首次启动时调用一次，让系统把本 App 加入辅助功能列表（会弹系统对话框）。
    func registerForAccessibilityPrompt() {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let options = [key: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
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

    func replaceSuffix(removedSuffix: String, insertText: String, shouldContinue: () -> Bool) -> Bool {
        guard shouldContinue() else { return false }
        if removedSuffix.isEmpty && insertText.isEmpty {
            return true
        }
        // Fast Path 1: Atomic verified Accessibility range replace (< 1 ms, zero flicker).
        if tryAtomicAXReplace(removedSuffix: removedSuffix, insertText: insertText, shouldContinue: shouldContinue) {
            return shouldContinue()
        }
        // Fast Path 2: Reliable HID backspace + chunked Unicode CGEvent injection.
        guard backspace(count: removedSuffix.count, shouldContinue: shouldContinue) else {
            return false
        }
        return typeText(insertText, shouldContinue: shouldContinue)
    }

    func backspace(count: Int, shouldContinue: () -> Bool) -> Bool {
        guard count > 0 else { return shouldContinue() }
        let source = CGEventSource(stateID: .hidSystemState)
        // Gently pace whole-sentence replacements (e.g. live Chinese -> translated English)
        // so Electron/Chromium input queues never drop trailing delete events.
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

    func typeText(_ text: String, shouldContinue: () -> Bool) -> Bool {
        guard !text.isEmpty else { return shouldContinue() }
        let source = CGEventSource(stateID: .hidSystemState)
        let chunks = Self.chunkUTF16(text)
        for (idx, chunk) in chunks.enumerated() {
            guard shouldContinue() else { return false }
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
            down.post(tap: .cghidEventTap)
            up.post(tap: .cghidEventTap)
            if idx + 1 < chunks.count {
                usleep(chunkDelayMicros)
            }
        }
        return shouldContinue()
    }

    // MARK: - Verified Atomic AX Fast Path

    private func tryAtomicAXReplace(
        removedSuffix: String,
        insertText: String,
        shouldContinue: () -> Bool
    ) -> Bool {
        // Never attempt AX mutation on password/secure fields or when huge documents would copy slowly.
        if IsSecureEventInputEnabled() { return false }
        let systemWide = AXUIElementCreateSystemWide()
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
              let focused = focusedRef
        else { return false }
        let element = focused as! AXUIElement

        if isSecureOrUnsupportedAXElement(element) { return false }

        var selectedTextSettable: DarwinBoolean = false
        guard AXUIElementIsAttributeSettable(element, kAXSelectedTextAttribute as CFString, &selectedTextSettable) == .success,
              selectedTextSettable.boolValue
        else { return false }

        var rangeSettable: DarwinBoolean = false
        if !removedSuffix.isEmpty {
            guard AXUIElementIsAttributeSettable(element, kAXSelectedTextRangeAttribute as CFString, &rangeSettable) == .success,
                  rangeSettable.boolValue
            else { return false }
        }

        guard let currentRange = readSelectedRange(element), currentRange.length == 0 else {
            return false
        }

        let removedUTF16Len = removedSuffix.utf16.count
        guard currentRange.location >= removedUTF16Len else { return false }

        // Require exact verification of the text directly before the caret when replacing characters.
        var valueRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let axText = valueRef as? NSString
        else { return false }
        // Avoid copying huge multi-megabyte documents on every partial.
        if axText.length > 65536 { return false }
        guard currentRange.location <= axText.length else { return false }

        if removedUTF16Len > 0 {
            let checkRange = NSRange(location: currentRange.location - removedUTF16Len, length: removedUTF16Len)
            let actualSuffix = axText.substring(with: checkRange)
            guard actualSuffix == removedSuffix else { return false }
        }

        guard shouldContinue() else { return false }

        if removedUTF16Len > 0 {
            var replaceRange = CFRange(location: currentRange.location - removedUTF16Len, length: removedUTF16Len)
            guard let axRange = AXValueCreate(.cfRange, &replaceRange),
                  AXUIElementSetAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, axRange) == .success
            else { return false }
        }

        guard AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, insertText as CFTypeRef) == .success else {
            // Restore collapsed caret if write failed so fallback CGEvent behaves predictably.
            if removedUTF16Len > 0 {
                var restore = currentRange
                if let axRestore = AXValueCreate(.cfRange, &restore) {
                    _ = AXUIElementSetAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, axRestore)
                }
            }
            return false
        }

        // Verify post-write caret position actually updated (catches Electron/WebViews that fake AX success).
        let expectedLocation = currentRange.location - removedUTF16Len + insertText.utf16.count
        guard let afterRange = readSelectedRange(element),
              afterRange.length == 0,
              afterRange.location == expectedLocation
        else { return false }

        return true
    }

    private func isSecureOrUnsupportedAXElement(_ element: AXUIElement) -> Bool {
        var subroleRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXSubroleAttribute as CFString, &subroleRef) == .success,
           let subrole = subroleRef as? String,
           subrole == (kAXSecureTextFieldSubrole as String)
        {
            return true
        }
        var roleRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success,
           let role = roleRef as? String
        {
            // Only use atomic AX write on standard native text fields/areas/combo boxes.
            let allowed: Set<String> = [
                kAXTextAreaRole as String,
                kAXTextFieldRole as String,
                kAXComboBoxRole as String,
            ]
            if !allowed.contains(role) {
                return true
            }
        }
        return false
    }

    private func readSelectedRange(_ element: AXUIElement) -> CFRange? {
        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
              let axVal = rangeRef,
              CFGetTypeID(axVal) == AXValueGetTypeID()
        else { return nil }
        var range = CFRange(location: 0, length: 0)
        guard AXValueGetValue(axVal as! AXValue, .cfRange, &range) else { return nil }
        return range
    }

    private func markInjected(_ event: CGEvent?) {
        event?.setIntegerValueField(.eventSourceUserData, value: InjectionEventMarker.userData)
    }
}
