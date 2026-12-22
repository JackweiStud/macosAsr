import CoreAudio
import Foundation

/// CoreAudio observes the real default route even when PortAudio's device list is stale.
final class DefaultInputMonitor {
    private var address = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultInputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    private let system = AudioObjectID(kAudioObjectSystemObject)
    private var listener: AudioObjectPropertyListenerBlock?
    private var pending: DispatchWorkItem?

    func start(onChange: @escaping () -> Void) {
        guard listener == nil else { return }
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self, self.listener != nil else { return }
            self.pending?.cancel()
            // USB and Bluetooth can publish several intermediate routes during a switch.
            let work = DispatchWorkItem(block: onChange)
            self.pending = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25, execute: work)
        }
        if AudioObjectAddPropertyListenerBlock(system, &address, .main, block) == noErr {
            listener = block
        } else {
            AppLogger.log("default_input_listener_unavailable", level: "WARN")
        }
    }

    func stop() {
        pending?.cancel()
        guard let listener else { return }
        AudioObjectRemovePropertyListenerBlock(system, &address, .main, listener)
        self.listener = nil
    }
}

/// 抽象系统默认音频输出设备的静音控制边界，便于生产走 CoreAudio、自测注入可控假实现。
protocol SystemAudioOutputControlling: AnyObject {
    func defaultOutputDeviceID() -> AudioDeviceID?
    /// 返回 `nil` 表示该设备不支持可写的 CoreAudio 静音属性（例如部分 HDMI / 虚拟声卡）。
    func isMuted(deviceID: AudioDeviceID) -> Bool?
    @discardableResult
    func setMuted(_ muted: Bool, deviceID: AudioDeviceID) -> Bool
}

/// 基于 macOS 原生 CoreAudio 的输出设备静音控制器（零第三方依赖、无子进程、无需自动化权限）。
final class CoreAudioOutputController: SystemAudioOutputControlling {
    func defaultOutputDeviceID() -> AudioDeviceID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var deviceID = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &size,
            &deviceID
        )
        guard status == noErr, deviceID != kAudioObjectUnknown else {
            return nil
        }
        return deviceID
    }

    func isMuted(deviceID: AudioDeviceID) -> Bool? {
        let elements = settableMuteElements(for: deviceID)
        guard !elements.isEmpty else { return nil }

        // 只有全部受控通道都处于静音态，才认为该输出设备原本已静音。
        for element in elements {
            var address = muteAddress(element: element)
            var mutedValue: UInt32 = 0
            var size = UInt32(MemoryLayout<UInt32>.size)
            let status = AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, &mutedValue)
            guard status == noErr else { return nil }
            if mutedValue == 0 {
                return false
            }
        }
        return true
    }

    @discardableResult
    func setMuted(_ muted: Bool, deviceID: AudioDeviceID) -> Bool {
        let elements = settableMuteElements(for: deviceID)
        guard !elements.isEmpty else { return false }

        var allSucceeded = true
        for element in elements {
            var address = muteAddress(element: element)
            var mutedValue: UInt32 = muted ? 1 : 0
            let size = UInt32(MemoryLayout<UInt32>.size)
            let status = AudioObjectSetPropertyData(deviceID, &address, 0, nil, size, &mutedValue)
            if status != noErr {
                allSucceeded = false
            }
        }
        return allSucceeded
    }

    // MARK: - Private CoreAudio Helpers

    private func muteAddress(element: AudioObjectPropertyElement) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyMute,
            mScope: kAudioObjectPropertyScopeOutput,
            mElement: element
        )
    }

    /// 优先使用主通道（Element 0）；部分外置 USB DAC / 多声道设备仅在左右声道（1/2）暴露可写静音属性。
    private func settableMuteElements(for deviceID: AudioDeviceID) -> [AudioObjectPropertyElement] {
        if isMuteSettable(deviceID: deviceID, element: kAudioObjectPropertyElementMain) {
            return [kAudioObjectPropertyElementMain]
        }
        let stereoChannels: [AudioObjectPropertyElement] = [1, 2]
        return stereoChannels.filter { isMuteSettable(deviceID: deviceID, element: $0) }
    }

    private func isMuteSettable(deviceID: AudioDeviceID, element: AudioObjectPropertyElement) -> Bool {
        var address = muteAddress(element: element)
        guard AudioObjectHasProperty(deviceID, &address) else { return false }
        var settable: DarwinBoolean = false
        let status = AudioObjectIsPropertySettable(deviceID, &address, &settable)
        return status == noErr && settable.boolValue
    }
}

/// 1B 可选能力：听写期间临时静音 Mac 系统音频输出，结束后精准还原原状。
///
/// 核心不变量（防误操作与防泄漏）：
/// 1. 仅记录“由本组件主动执行的静音”对应的 `mutedDeviceID`；若用户听写前原本就已静音，
///    绝不接管、结束后也绝不会误解除静音。
/// 2. 对不支持 CoreAudio 静音属性的设备（如部分 HDMI 显示器/虚拟声卡）静默跳过，绝不阻塞听写。
/// 3. `muteIfNeeded()` / `restoreIfNeeded()` / `sync(...)` 均严格幂等，重复调用安全无副作用。
/// 4. 听写停止、daemon 异常退出、用户在 Settings 中关闭开关或 App ⌘Q 退出时均保证立刻还原。
final class SystemAudioMuter {
    private let controller: SystemAudioOutputControlling
    private let log: (String, String) -> Void
    private var mutedDeviceID: AudioDeviceID?

    init(
        controller: SystemAudioOutputControlling = CoreAudioOutputController(),
        log: @escaping (String, String) -> Void = { message, level in AppLogger.log(message, level: level) }
    ) {
        self.controller = controller
        self.log = log
    }

    /// 仅当本组件确实将一台未静音设备置为静音且尚未恢复时为 `true`。
    var hasActiveMuteOverride: Bool {
        mutedDeviceID != nil
    }

    /// 声明式同步：根据「当前是否处于听写态」与「用户是否勾选自动静音」决定静音或立即还原。
    func sync(dictationActive: Bool, featureEnabled: Bool) {
        if dictationActive && featureEnabled {
            muteIfNeeded()
        } else {
            restoreIfNeeded()
        }
    }

    func muteIfNeeded() {
        guard mutedDeviceID == nil else { return }

        guard let deviceID = controller.defaultOutputDeviceID() else {
            log("system_audio_mute_skipped reason=no_default_output", "WARN")
            return
        }
        guard let alreadyMuted = controller.isMuted(deviceID: deviceID) else {
            log("system_audio_mute_skipped reason=unsupported_device device=\(deviceID)", "INFO")
            return
        }
        if alreadyMuted {
            // 用户听写前本就处于静音态：不接管控制权，避免结束听写时把用户本意静音的设备解除静音。
            log("system_audio_mute_skipped reason=already_muted device=\(deviceID)", "INFO")
            return
        }
        if controller.setMuted(true, deviceID: deviceID) {
            mutedDeviceID = deviceID
            log("system_audio_muted device=\(deviceID)", "INFO")
        } else {
            log("system_audio_mute_failed device=\(deviceID)", "WARN")
        }
    }

    func restoreIfNeeded() {
        guard let deviceID = mutedDeviceID else { return }
        // 先清空状态再执行恢复，保证即使设备热拔出失败也不会陷入重复恢复死循环。
        mutedDeviceID = nil
        let restored = controller.setMuted(false, deviceID: deviceID)
        log("system_audio_restored device=\(deviceID) ok=\(restored)", restored ? "INFO" : "WARN")
    }
}
