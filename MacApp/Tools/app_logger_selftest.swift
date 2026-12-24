import Foundation

private func check(_ condition: @autoclosure () -> Bool, _ message: String) {
    if !condition() {
        fputs("FAIL: \(message)\n", stderr)
        exit(1)
    }
}

@main
struct AppLoggerSelfTest {
    static func main() throws {
        let dir = URL(fileURLWithPath: "/tmp/macosasr-logger-test-" + String(UUID().uuidString.prefix(8)), isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer {
            AppLogger.configureForTesting(logFile: nil)
            try? FileManager.default.removeItem(at: dir)
        }

        let logFile = dir.appendingPathComponent("macapp.log")
        let backup1 = URL(fileURLWithPath: logFile.path + ".1")
        let backup2 = URL(fileURLWithPath: logFile.path + ".2")
        let backup3 = URL(fileURLWithPath: logFile.path + ".3")

        // Case 1: Pre-existing oversized log rotates automatically on first write.
        let oversized = Data(repeating: UInt8(ascii: "X"), count: 1400)
        try oversized.write(to: logFile)
        AppLogger.configureForTesting(logFile: logFile, maxBytes: 1024, backupCount: 2)

        AppLogger.log("first_line_after_startup_rotate")
        AppLogger.flush(timeout: 2.0)

        check(FileManager.default.fileExists(atPath: backup1.path), "oversized pre-existing log did not rotate to .1")
        let activeText1 = try String(contentsOf: logFile, encoding: .utf8)
        check(activeText1.contains("first_line_after_startup_rotate"), "new log line missing after startup rotation")
        // Verify local timestamp format (YYYY-MM-DD HH:MM:SS.SSS, no trailing UTC 'Z').
        check(!activeText1.contains("Z INFO "), "timestamp should use local time instead of UTC Z")
        print("PASS: AppLogger auto-rotates oversized pre-existing log and uses local timestamps")

        // Case 2: Continuous burst rotates circularly with bounded disk usage and never creates .3.
        let payload = String(repeating: "日志测试", count: 25) // ~300 UTF-8 bytes per line
        for idx in 0 ..< 40 {
            AppLogger.log("seq=\(idx) \(payload)")
        }
        AppLogger.log("debug_should_be_ignored", level: "DEBUG")
        AppLogger.flush(timeout: 2.0)

        check(FileManager.default.fileExists(atPath: logFile.path), "active log missing")
        check(FileManager.default.fileExists(atPath: backup1.path), "backup .1 missing")
        check(FileManager.default.fileExists(atPath: backup2.path), "backup .2 missing")
        check(!FileManager.default.fileExists(atPath: backup3.path), "backup .3 exceeded backupCount=2")

        let fm = FileManager.default
        for file in [logFile, backup1, backup2] {
            let attrs = try fm.attributesOfItem(atPath: file.path)
            let size = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
            check(size > 0 && size <= 1024, "rotated file \(file.lastPathComponent) exceeded 1024B cap: \(size) bytes")
            let decoded = try String(contentsOf: file, encoding: .utf8)
            check(!decoded.contains("\u{FFFD}"), "corrupted UTF-8 found in \(file.lastPathComponent)")
        }
        let latestText = try String(contentsOf: logFile, encoding: .utf8)
        check(latestText.contains("seq=39"), "latest log record missing from active log")
        check(!latestText.contains("debug_should_be_ignored"), "DEBUG line leaked into log file")

        // Case 3: Single oversized record (>1024B) stays intact without splitting UTF-8, and next line rotates.
        let hugeLine = "OVER_" + String(repeating: "超长中文日志", count: 90) // ~1625 bytes
        AppLogger.log(hugeLine)
        AppLogger.log("after_huge_record")
        AppLogger.flush(timeout: 2.0)

        let activeAfterHuge = try String(contentsOf: logFile, encoding: .utf8)
        let backupAfterHuge = try String(contentsOf: backup1, encoding: .utf8)
        check(activeAfterHuge.contains("after_huge_record"), "record after oversized line did not rotate into fresh active log")
        check(backupAfterHuge.contains(hugeLine), "oversized single record was truncated or corrupted")
        print("PASS: AppLogger async circular rotation & oversized-line policy verified (3 cases)")
    }
}
