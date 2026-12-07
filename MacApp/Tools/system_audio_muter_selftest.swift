import CoreAudio
import Foundation

/// 可控的 CoreAudio 假实现，覆盖正常静音/还原、原本已静音、不支持设备、热切换设备等全部边界。
private final class FakeAudioOutputController: SystemAudioOutputControlling {
    var defaultDevice: AudioDeviceID? = 100
    /// nil 表示该设备不支持可写静音属性（如部分 HDMI / 虚拟声卡）。
    var deviceMuteState: [AudioDeviceID: Bool?] = [100: false]
    var failSetForDevices: Set<AudioDeviceID> = []
    private(set) var setCalls: [(deviceID: AudioDeviceID, muted: Bool)] = []

    func defaultOutputDeviceID() -> AudioDeviceID? {
        defaultDevice
    }

    func isMuted(deviceID: AudioDeviceID) -> Bool? {
        guard let state = deviceMuteState[deviceID] else { return nil }
        return state
    }

    @discardableResult
    func setMuted(_ muted: Bool, deviceID: AudioDeviceID) -> Bool {
        setCalls.append((deviceID: deviceID, muted: muted))
        guard !failSetForDevices.contains(deviceID) else { return false }
        guard let current = deviceMuteState[deviceID], current != nil else { return false }
        deviceMuteState[deviceID] = muted
        return true
    }
}

@main
enum SystemAudioMuterSelfTest {
    private static var passedCases = 0

    private static func expect(_ condition: @autoclosure () -> Bool, _ message: String) {
        if !condition() {
            fputs("FAIL: \(message)\n", stderr)
            exit(1)
        }
    }

    private static func runCase(_ name: String, _ body: () -> Void) {
        body()
        passedCases += 1
    }

    static func main() {
        // 1. 默认关闭（featureEnabled = false）时绝不触碰任何 CoreAudio 状态。
        runCase("disabled_never_touches_audio") {
            let fake = FakeAudioOutputController()
            let muter = SystemAudioMuter(controller: fake, log: { _, _ in })

            muter.sync(dictationActive: true, featureEnabled: false)
            muter.sync(dictationActive: false, featureEnabled: false)

            expect(fake.setCalls.isEmpty, "disabled mode must never call setMuted")
            expect(!muter.hasActiveMuteOverride, "disabled mode must not hold mute override")
        }

        // 2. 正常启停 + 重复调用严格幂等。
        runCase("normal_mute_and_restore_idempotent") {
            let fake = FakeAudioOutputController()
            let muter = SystemAudioMuter(controller: fake, log: { _, _ in })

            muter.sync(dictationActive: true, featureEnabled: true)
            muter.sync(dictationActive: true, featureEnabled: true) // .starting -> .listening 重复同步
            expect(muter.hasActiveMuteOverride, "should hold active mute override")
            expect(fake.deviceMuteState[100] == true, "device should be muted")
            expect(fake.setCalls.count == 1, "repeated active sync must be idempotent")

            muter.sync(dictationActive: false, featureEnabled: true)
            muter.sync(dictationActive: false, featureEnabled: true)
            expect(!muter.hasActiveMuteOverride, "override should clear on stop")
            expect(fake.deviceMuteState[100] == false, "device should be restored to unmuted")
            expect(fake.setCalls.count == 2, "repeated restore must be idempotent")
        }

        // 3. 用户听写前原本就已静音：绝不接管、结束听写后绝不误解除静音。
        runCase("preserves_preexisting_user_mute") {
            let fake = FakeAudioOutputController()
            fake.deviceMuteState[100] = true
            let muter = SystemAudioMuter(controller: fake, log: { _, _ in })

            muter.sync(dictationActive: true, featureEnabled: true)
            expect(!muter.hasActiveMuteOverride, "must not take ownership of pre-muted device")
            expect(fake.setCalls.isEmpty, "must not call setMuted when already muted")

            muter.sync(dictationActive: false, featureEnabled: true)
            expect(fake.deviceMuteState[100] == true, "must keep user's original mute intact")
            expect(fake.setCalls.isEmpty, "must never unmute pre-muted device")
        }

        // 4. 不支持静音属性的设备（HDMI/虚拟声卡）静默跳过，不报错。
        runCase("unsupported_device_skips_cleanly") {
            let fake = FakeAudioOutputController()
            fake.deviceMuteState[100] = nil
            let muter = SystemAudioMuter(controller: fake, log: { _, _ in })

            muter.sync(dictationActive: true, featureEnabled: true)
            muter.sync(dictationActive: false, featureEnabled: true)

            expect(!muter.hasActiveMuteOverride, "unsupported device should not hold override")
            expect(fake.setCalls.isEmpty, "unsupported device should not call setMuted")
        }

        // 5. 无默认输出设备时静默跳过。
        runCase("no_default_device_skips_cleanly") {
            let fake = FakeAudioOutputController()
            fake.defaultDevice = nil
            let muter = SystemAudioMuter(controller: fake, log: { _, _ in })

            muter.sync(dictationActive: true, featureEnabled: true)
            muter.restoreIfNeeded()

            expect(!muter.hasActiveMuteOverride, "missing output device should not hold override")
            expect(fake.setCalls.isEmpty, "missing output device should not call setMuted")
        }

        // 6. 听写中途在 Settings 关闭开关 → 立刻解除静音；中途打开开关 → 立刻静音并在结束恢复。
        runCase("mid_dictation_settings_toggle") {
            let fake = FakeAudioOutputController()
            let muter = SystemAudioMuter(controller: fake, log: { _, _ in })

            muter.sync(dictationActive: true, featureEnabled: true)
            expect(fake.deviceMuteState[100] == true, "should mute when enabled")

            // 用户听写中途取消勾选 Settings 开关：应立即恢复音频。
            muter.sync(dictationActive: true, featureEnabled: false)
            expect(fake.deviceMuteState[100] == false, "disabling mid-dictation must restore immediately")
            expect(!muter.hasActiveMuteOverride, "override cleared after disabling mid-dictation")

            // 用户再次勾选：立即静音；停止听写后恢复。
            muter.sync(dictationActive: true, featureEnabled: true)
            expect(fake.deviceMuteState[100] == true, "enabling mid-dictation should mute immediately")
            muter.sync(dictationActive: false, featureEnabled: true)
            expect(fake.deviceMuteState[100] == false, "stopping dictation should restore audio")
        }

        // 7. 听写中途插入新设备切换默认输出：结束时精准恢复原先被静音的设备 A，不乱动新设备 B。
        runCase("hot_swapped_output_device_restores_original_device") {
            let fake = FakeAudioOutputController()
            fake.deviceMuteState[200] = false
            let muter = SystemAudioMuter(controller: fake, log: { _, _ in })

            muter.sync(dictationActive: true, featureEnabled: true)
            expect(fake.deviceMuteState[100] == true, "device 100 should be muted")

            // 模拟听写期间插入耳机，默认输出切换到 200。
            fake.defaultDevice = 200
            muter.sync(dictationActive: false, featureEnabled: true)

            expect(fake.deviceMuteState[100] == false, "original device 100 must be restored")
            expect(fake.deviceMuteState[200] == false, "new device 200 must remain untouched")
            expect(fake.setCalls.last?.deviceID == 100 && fake.setCalls.last?.muted == false, "restore must target device 100")
        }

        // 8. AppConfig 向下兼容旧版 config.json（无 muteOutputWhileDictating 字段）且往返序列化正确。
        runCase("app_config_backwards_compatible_decoding") {
            let legacyJSON = """
            {
              "language": "Chinese",
              "outputLanguage": "English",
              "asrModel": "mlx-community/Qwen3-ASR-0.6B-8bit",
              "partialIntervalSeconds": 0.5,
              "vadEndSilenceSeconds": 1.5,
              "customHotwords": "Swift",
              "screenContextEnabled": false,
              "oralPolishEnabled": true,
              "hudEnabled": true
            }
            """.data(using: .utf8)!

            let decoded = try! JSONDecoder().decode(AppConfig.self, from: legacyJSON)
            expect(decoded.muteOutputWhileDictating == false, "legacy config must default muteOutputWhileDictating to false")
            expect(decoded.outputLanguage == "English", "legacy fields must decode unchanged")

            var updated = decoded
            updated.muteOutputWhileDictating = true
            let encoded = try! JSONEncoder().encode(updated)
            let roundTripped = try! JSONDecoder().decode(AppConfig.self, from: encoded)
            expect(roundTripped.muteOutputWhileDictating == true, "round-trip config must preserve muteOutputWhileDictating=true")
        }

        print("PASS: SystemAudioMuter CoreAudio guardrails & AppConfig compatibility self-test (\(passedCases) cases)")
    }
}
