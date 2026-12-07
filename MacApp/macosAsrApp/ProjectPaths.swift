import Darwin
import Foundation

enum ProjectPaths {
    enum LocateError: LocalizedError {
        case repositoryNotFound

        var errorDescription: String? {
            """
            Cannot locate macosAsr Python runtime files.
            Reinstall macosAsr.app or set MACOSASR_ROOT to your clone path.
            """
        }
    }

    static var appSupportDir: URL {
        if let env = ProcessInfo.processInfo.environment["MACOSASR_APP_SUPPORT_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return support.appendingPathComponent("macosAsr", isDirectory: true)
    }

    static func bundledPythonRoot() -> URL? {
        guard let res = Bundle.main.resourceURL else { return nil }
        let candidate = res.appendingPathComponent("python", isDirectory: true)
        return isValidRepoRoot(candidate) ? candidate : nil
    }

    static func bundledBootstrapScript() -> URL? {
        guard let res = Bundle.main.resourceURL else { return nil }
        let script = res.appendingPathComponent("bootstrap_runtime.sh")
        return FileManager.default.fileExists(atPath: script.path) ? script : nil
    }

    static func bundledRequirementsFile() -> URL? {
        if let pyRoot = bundledPythonRoot() {
            let bundled = pyRoot.appendingPathComponent("requirements.txt")
            if FileManager.default.fileExists(atPath: bundled.path) {
                return bundled
            }
        }
        if case let .success(root) = locateRepoRoot() {
            let repoReq = root.appendingPathComponent("requirements.txt")
            if FileManager.default.fileExists(atPath: repoReq.path) {
                return repoReq
            }
        }
        return nil
    }

    static var isStandaloneBundle: Bool {
        if let env = ProcessInfo.processInfo.environment["MACOSASR_ROOT"], !env.isEmpty {
            let url = URL(fileURLWithPath: env, isDirectory: true)
            if isValidRepoRoot(url) { return false }
        }
        return bundledPythonRoot() != nil
    }

    static func locateRepoRoot() -> Result<URL, LocateError> {
        if let env = ProcessInfo.processInfo.environment["MACOSASR_ROOT"], !env.isEmpty {
            let url = URL(fileURLWithPath: env, isDirectory: true)
            if isValidRepoRoot(url) { return .success(url) }
        }

        if let bundled = bundledPythonRoot() {
            return .success(bundled)
        }

        // MacApp/build/macosAsrApp.app → three levels up to repo root
        var candidate = Bundle.main.bundleURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        if isValidRepoRoot(candidate) { return .success(candidate) }

        // Walk up from the app bundle (covers non-standard install layouts)
        candidate = Bundle.main.bundleURL
        for _ in 0 ..< 8 {
            if isValidRepoRoot(candidate) { return .success(candidate) }
            let parent = candidate.deletingLastPathComponent()
            if parent.path == candidate.path { break }
            candidate = parent
        }

        return .failure(.repositoryNotFound)
    }

    static var repoRoot: URL {
        switch locateRepoRoot() {
        case let .success(url):
            return url
        case let .failure(error):
            fatalError(error.localizedDescription)
        }
    }

    private static var runtimeBaseDir: URL {
        if isStandaloneBundle {
            return appSupportDir
        }
        if case let .success(root) = locateRepoRoot() {
            return root
        }
        return appSupportDir
    }

    static var logFile: URL {
        runtimeBaseDir.appendingPathComponent("log/macapp.log")
    }

    static var daemonLogFile: URL {
        runtimeBaseDir.appendingPathComponent("log/daemon.log")
    }

    static var socketPath: URL {
        let preferred = runtimeBaseDir.appendingPathComponent("run/macosasr.sock")
        // macOS sockaddr_un.sun_path has a 104-byte limit.
        if preferred.path.utf8.count < 100 {
            return preferred
        }
        return URL(fileURLWithPath: "/tmp/macosasr-\(getuid()).sock")
    }

    static var venvPython: URL {
        if !isStandaloneBundle, case let .success(root) = locateRepoRoot() {
            let devVenv = root.appendingPathComponent(".venv/bin/python")
            if FileManager.default.fileExists(atPath: devVenv.path) {
                return devVenv
            }
        }
        return appSupportDir.appendingPathComponent("venv/bin/python")
    }

    private static func isValidRepoRoot(_ url: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: url.appendingPathComponent("asr_daemon").path)
            && fm.fileExists(atPath: url.appendingPathComponent("asr").path)
    }
}
