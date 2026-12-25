import Foundation

/// 读写 ~/Library/Application Support/macosAsr/config.json
final class ConfigManager {
    static let shared = ConfigManager()

    private(set) var config: AppConfig

    private let configURL: URL

    private init() {
        let dir = ProjectPaths.appSupportDir
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        configURL = dir.appendingPathComponent("config.json")
        config = Self.load(from: configURL) ?? AppConfig.defaults
    }

    var onLanguageConfigChanged: (() -> Void)?
    /// 1B：用户在设置页热切换「听写自动静音」开关时回调，便于听写中途立刻生效或解除静音。
    var onMuteOutputConfigChanged: ((Bool) -> Void)?

    var language: String { config.language }
    var outputLanguage: String { config.outputLanguage }
    var isCrossLanguageOutput: Bool {
        config.outputLanguage.caseInsensitiveCompare(config.language) != .orderedSame
    }
    var outputLanguageBadge: String? {
        guard isCrossLanguageOutput else { return nil }
        return OutputLanguage(asrValue: config.outputLanguage)?.badge
    }
    var languageRouteBadge: String? {
        guard isCrossLanguageOutput else { return nil }
        let src = RecognitionLanguage(asrValue: config.language)?.badge ?? String(config.language.prefix(2)).uppercased()
        let dst = OutputLanguage(asrValue: config.outputLanguage)?.badge ?? String(config.outputLanguage.prefix(2)).uppercased()
        return "\(src) → \(dst)"
    }
    var asrModel: String { config.asrModel }
    var partialIntervalSeconds: Double { config.partialIntervalSeconds }
    var vadEndSilenceSeconds: Double { config.vadEndSilenceSeconds }
    var customHotwords: String { config.customHotwords }
    var screenContextEnabled: Bool { config.screenContextEnabled }
    var unitNormalizationEnabled: Bool { config.unitNormalizationEnabled }
    var oralPolishEnabled: Bool { config.oralPolishEnabled }
    var hudEnabled: Bool { config.hudEnabled }
    var muteOutputWhileDictating: Bool { config.muteOutputWhileDictating }
    var hfEndpointMode: String { config.hfEndpointMode }

    func saveLanguage(_ language: String) throws {
        guard RecognitionLanguage(asrValue: language) != nil else {
            throw ConfigError.invalidLanguage
        }
        config.language = language
        try save()
        AppLogger.log("config_saved language=\(language) path=\(configURL.path)")
        onLanguageConfigChanged?()
    }

    func saveOutputLanguage(_ outputLanguage: String) throws {
        guard OutputLanguage(asrValue: outputLanguage) != nil else {
            throw ConfigError.invalidOutputLanguage
        }
        config.outputLanguage = outputLanguage
        try save()
        AppLogger.log("config_saved output_language=\(outputLanguage) path=\(configURL.path)")
        onLanguageConfigChanged?()
    }

    func saveAdvancedDictationSettings(
        asrModel: String,
        partialIntervalSeconds: Double,
        vadEndSilenceSeconds: Double
    ) throws {
        guard AsrModelPreset.allCases.contains(where: { $0.rawValue == asrModel }) else {
            throw ConfigError.invalidAsrModel
        }
        guard PartialIntervalPreset.allCases.contains(where: { $0.rawValue == partialIntervalSeconds }) else {
            throw ConfigError.invalidPartialInterval
        }
        guard VadEndSilencePreset.allCases.contains(where: { $0.rawValue == vadEndSilenceSeconds }) else {
            throw ConfigError.invalidVadEndSilence
        }
        config.asrModel = asrModel
        config.partialIntervalSeconds = partialIntervalSeconds
        config.vadEndSilenceSeconds = vadEndSilenceSeconds
        try save()
        AppLogger.log(
            "config_saved asr_model=\(asrModel) partial_interval=\(partialIntervalSeconds) vad_end_silence=\(vadEndSilenceSeconds) path=\(configURL.path)"
        )
    }

    func saveCustomHotwords(_ hotwords: String) throws {
        let trimmed = hotwords.trimmingCharacters(in: .whitespacesAndNewlines)
        config.customHotwords = trimmed
        try save()
        AppLogger.log("config_saved custom_hotwords_chars=\(trimmed.count) path=\(configURL.path)")
    }

    func saveScreenContextEnabled(_ enabled: Bool) throws {
        config.screenContextEnabled = enabled
        try save()
        AppLogger.log("config_saved screen_context_enabled=\(enabled) path=\(configURL.path)")
    }

    func saveUnitNormalizationEnabled(_ enabled: Bool) throws {
        let previous = config.unitNormalizationEnabled
        config.unitNormalizationEnabled = enabled
        do {
            try save()
        } catch {
            config.unitNormalizationEnabled = previous
            throw error
        }
    }

    func saveOralPolishEnabled(_ enabled: Bool) throws {
        config.oralPolishEnabled = enabled
        try save()
        AppLogger.log("config_saved oral_polish_enabled=\(enabled) path=\(configURL.path)")
    }

    func saveHudEnabled(_ enabled: Bool) throws {
        config.hudEnabled = enabled
        try save()
        AppLogger.log("config_saved hud_enabled=\(enabled) path=\(configURL.path)")
    }

    func saveMuteOutputWhileDictating(_ enabled: Bool) throws {
        config.muteOutputWhileDictating = enabled
        try save()
        AppLogger.log("config_saved mute_output_while_dictating=\(enabled) path=\(configURL.path)")
        onMuteOutputConfigChanged?(enabled)
    }

    func saveHfEndpointMode(_ mode: String) throws {
        guard HfEndpointPreset(rawValue: mode) != nil else {
            throw ConfigError.invalidHfEndpointMode
        }
        config.hfEndpointMode = mode
        try save()
        AppLogger.log("config_saved hf_endpoint_mode=\(mode) path=\(configURL.path)")
    }

    // MARK: - Private

    private enum ConfigError: LocalizedError {
        case invalidLanguage
        case invalidOutputLanguage
        case invalidAsrModel
        case invalidPartialInterval
        case invalidVadEndSilence
        case invalidHfEndpointMode

        var errorDescription: String? {
            switch self {
            case .invalidLanguage: return "不支持的识别语言"
            case .invalidOutputLanguage: return "不支持的输出语言"
            case .invalidAsrModel: return "不支持的 ASR 模型"
            case .invalidPartialInterval: return "不支持的实时文字刷新速度"
            case .invalidVadEndSilence: return "不支持的断句等待时间"
            case .invalidHfEndpointMode: return "不支持的模型下载源"
            }
        }
    }

    private static func load(from url: URL) -> AppConfig? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(AppConfig.self, from: data)
    }

    private func save() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(config)
        try data.write(to: configURL, options: .atomic)
    }
}
