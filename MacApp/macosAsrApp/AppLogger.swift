import Foundation

/// Non-blocking, size-capped rotating logger to `<runtime>/log/macapp.log`.
/// Uses a dedicated utility serial queue, a reused local-time DateFormatter, and a persistent
/// FileHandle so UI, hotkey, and audio paths never block on disk I/O.
enum AppLogger {
    private static let queue = DispatchQueue(label: "com.macosasr.applogger", qos: .utility)

    /// Default per-file cap (2 MiB) and rotated backup count (2 -> max ~6 MiB on disk).
    static let defaultMaxBytes: UInt64 = 2 * 1024 * 1024
    static let defaultBackupCount: Int = 2

    private static var configuredMaxBytes: UInt64 = {
        if let raw = ProcessInfo.processInfo.environment["MACOSASR_LOG_MAX_BYTES"],
           let parsed = UInt64(raw), parsed >= 4096
        {
            return parsed
        }
        return defaultMaxBytes
    }()

    private static var configuredBackupCount: Int = {
        if let raw = ProcessInfo.processInfo.environment["MACOSASR_LOG_BACKUP_COUNT"],
           let parsed = Int(raw), parsed >= 0, parsed <= 10
        {
            return parsed
        }
        return defaultBackupCount
    }()

    private static var customLogURL: URL?
    private static var cachedDefaultLogURL: URL?
    private static var activeURL: URL?
    private static var fileHandle: FileHandle?
    private static var currentFileSize: UInt64 = 0

    // Accessed strictly on `queue` — DateFormatter is not thread-safe.
    private static let timestampFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone.current
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        return formatter
    }()

    /// 默认 INFO；DEBUG 仅 verbose 排查时写入文件。
    static func log(_ message: String, level: String = "INFO") {
        if level == "DEBUG" { return }
        let now = Date()
        queue.async {
            writeRecord(now: now, level: level, message: message)
        }
    }

    /// Wait briefly for queued async log writes to drain (intended for clean app shutdown and tests).
    static func flush(timeout: TimeInterval = 0.5) {
        let sem = DispatchSemaphore(value: 0)
        queue.async {
            sem.signal()
        }
        _ = sem.wait(timeout: .now() + max(0.01, timeout))
    }

    /// Reconfigure log target/limits (used by isolated self-tests).
    static func configureForTesting(
        logFile: URL?,
        maxBytes: UInt64 = defaultMaxBytes,
        backupCount: Int = defaultBackupCount
    ) {
        queue.sync {
            closeActiveHandle()
            customLogURL = logFile
            cachedDefaultLogURL = nil
            configuredMaxBytes = max(256, maxBytes)
            configuredBackupCount = max(0, min(10, backupCount))
        }
    }

    // MARK: - Queue-confined I/O

    private static func resolvedLogURL() -> URL {
        if let customLogURL {
            return customLogURL
        }
        if let cachedDefaultLogURL {
            return cachedDefaultLogURL
        }
        let url = ProjectPaths.logFile
        cachedDefaultLogURL = url
        return url
    }

    private static func writeRecord(now: Date, level: String, message: String) {
        let url = resolvedLogURL()
        let line = "\(timestampFormatter.string(from: now)) \(level) \(message)\n"
        guard let data = line.data(using: .utf8) else { return }

        if activeURL != url || fileHandle == nil {
            openLogHandle(for: url)
        }

        // Single-record policy: rotate before writing if appending exceeds maxBytes on a
        // non-empty file; a single oversized record is written intact (no mid-UTF-8 truncation)
        // and the next record immediately rotates.
        if currentFileSize > 0, currentFileSize + UInt64(data.count) > configuredMaxBytes {
            rotateLogFiles(at: url)
            openLogHandle(for: url)
        }

        if let handle = fileHandle {
            do {
                try handle.write(contentsOf: data)
                currentFileSize &+= UInt64(data.count)
                return
            } catch {
                // Reopen once in case the log file was moved or removed externally.
                closeActiveHandle()
                openLogHandle(for: url)
                if let retryHandle = fileHandle {
                    try? retryHandle.write(contentsOf: data)
                    currentFileSize &+= UInt64(data.count)
                }
            }
        }
    }

    private static func openLogHandle(for url: URL) {
        closeActiveHandle()
        let fm = FileManager.default
        let dir = url.deletingLastPathComponent()
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)

        if fm.fileExists(atPath: url.path) {
            let existingSize = fileSize(at: url)
            if existingSize >= configuredMaxBytes {
                rotateLogFiles(at: url)
            }
        }

        if !fm.fileExists(atPath: url.path) {
            fm.createFile(atPath: url.path, contents: nil)
        }

        guard let handle = try? FileHandle(forWritingTo: url) else { return }
        do {
            let endOffset = try handle.seekToEnd()
            fileHandle = handle
            activeURL = url
            currentFileSize = endOffset
        } catch {
            try? handle.close()
        }
    }

    private static func rotateLogFiles(at url: URL) {
        closeActiveHandle()
        let fm = FileManager.default
        let backups = configuredBackupCount

        if backups == 0 {
            try? fm.removeItem(at: url)
            return
        }

        let oldest = backupURL(for: url, index: backups)
        if fm.fileExists(atPath: oldest.path) {
            try? fm.removeItem(at: oldest)
        }

        if backups > 1 {
            for idx in stride(from: backups - 1, through: 1, by: -1) {
                let src = backupURL(for: url, index: idx)
                let dst = backupURL(for: url, index: idx + 1)
                if fm.fileExists(atPath: src.path) {
                    try? fm.removeItem(at: dst)
                    try? fm.moveItem(at: src, to: dst)
                }
            }
        }

        if fm.fileExists(atPath: url.path) {
            let firstBackup = backupURL(for: url, index: 1)
            try? fm.removeItem(at: firstBackup)
            try? fm.moveItem(at: url, to: firstBackup)
        }
    }

    private static func backupURL(for url: URL, index: Int) -> URL {
        URL(fileURLWithPath: "\(url.path).\(index)")
    }

    private static func fileSize(at url: URL) -> UInt64 {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber
        else { return 0 }
        return size.uint64Value
    }

    private static func closeActiveHandle() {
        if let handle = fileHandle {
            try? handle.close()
        }
        fileHandle = nil
        activeURL = nil
        currentFileSize = 0
    }
}
