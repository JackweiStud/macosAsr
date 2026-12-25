import Darwin
import Foundation

struct DaemonEvent {
    let type: String
    let raw: [String: Any]
    var text: String? { raw["text"] as? String }
    var inputLanguage: String? { raw["language"] as? String }
    var outputLanguage: String? { raw["output_language"] as? String }
    var translationActive: Bool? { raw["translation_active"] as? Bool }
    var speechEndedAt: Double? { raw["speech_ended_at"] as? Double }
    var emittedAt: Double? { raw["emitted_at"] as? Double }
    var message: String? { raw["message"] as? String }
    var code: String? { raw["code"] as? String }
    var modelLoaded: Bool? { raw["model_loaded"] as? Bool }
    var calibrated: Bool? { raw["calibrated"] as? Bool }
    var stage: String? { raw["stage"] as? String }
    var downloadProgress: Double? { raw["download_progress"] as? Double }
    var audioLevel: Double? { raw["level"] as? Double }
    var speaking: Bool { raw["speaking"] as? Bool == true }
    var durationSeconds: Double? { raw["duration_seconds"] as? Double }
    var noiseFloor: Double? { raw["noise_floor"] as? Double }
    var vadThreshold: Double? { raw["threshold"] as? Double }
    var sessionID: String? { raw["session_id"] as? String }
    var utterance: DictationUtterance? {
        guard let sessionID, !sessionID.isEmpty,
              let utteranceID = raw["utterance_id"] as? Int,
              let startedAt = raw["utterance_started_at"] as? Double,
              utteranceID > 0, startedAt.isFinite, startedAt > 0
        else { return nil }
        return DictationUtterance(sessionID: sessionID, utteranceID: utteranceID, startedAt: startedAt)
    }
}

/// Unix socket JSON-lines client (SDD §5). Keeps one connection for session broadcasts.
final class DaemonClient {
    private var socketFD: Int32 = -1
    private let connectionLock = NSLock()
    private var connectionGeneration: UInt64 = 0
    private var readSource: DispatchSourceRead?
    private let writeQueue = DispatchQueue(label: "com.macosasr.daemon.write")
    private var readBuffer = Data()
    private let pingLock = NSLock()
    private var nextPingToken: UInt64 = 0
    private var pendingPings: [UInt64: (DaemonEvent) -> Void] = [:]
    private var pendingPingFailers: [UInt64: (Error) -> Void] = [:]
    var onEvent: ((DaemonEvent) -> Void)?
    var onConnectionFailure: ((Error) -> Void)?

    deinit {
        disconnect()
    }

    func connect(socketPath: URL) throws {
        precondition(Thread.isMainThread)
        disconnect()
        let path = socketPath.path
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        var noSigPipe: Int32 = 1
        if setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size)) != 0 {
            AppLogger.log("daemon_client SO_NOSIGPIPE setup failed errno=\(errno)", level: "WARN")
        }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = path.utf8CString
        guard pathBytes.count <= MemoryLayout.size(ofValue: addr.sun_path) else {
            close(fd)
            throw NSError(domain: "DaemonClient", code: 1, userInfo: [NSLocalizedDescriptionKey: "socket path too long"])
        }
        _ = withUnsafeMutablePointer(to: &addr.sun_path.0) { dst in
            pathBytes.withUnsafeBytes { raw in
                memcpy(dst, raw.baseAddress!, min(raw.count, 104))
            }
        }

        let result = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.connect(fd, sa, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard result == 0 else {
            let err = errno
            close(fd)
            throw POSIXError(POSIXErrorCode(rawValue: err) ?? .ECONNREFUSED)
        }

        connectionLock.lock()
        socketFD = fd
        let generation = connectionGeneration
        connectionLock.unlock()
        let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: DispatchQueue.main)
        source.setEventHandler { [weak self] in self?.readAvailable(fd: fd, generation: generation) }
        source.setCancelHandler { [fd] in close(fd) }
        source.resume()
        readSource = source
        AppLogger.log("daemon_client connected path=\(path)", level: "DEBUG")
    }

    func disconnect() {
        connectionLock.lock()
        connectionGeneration &+= 1
        let disconnectedFD = socketFD
        socketFD = -1
        connectionLock.unlock()
        if let source = readSource {
            readSource = nil
            source.cancel()
        } else if disconnectedFD >= 0 {
            close(disconnectedFD)
        }
        readBuffer.removeAll(keepingCapacity: false)
        failAllPendingPings(NSError(domain: "DaemonClient", code: 6, userInfo: [
            NSLocalizedDescriptionKey: "daemon socket disconnected",
        ]))
    }

    func send(
        cmd: String,
        extra: [String: Any] = [:],
        completion: ((Result<Void, Error>) -> Void)? = nil
    ) {
        var payload: [String: Any] = ["protocol": 1, "cmd": cmd]
        extra.forEach { payload[$0.key] = $0.value }
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              var line = String(data: data, encoding: .utf8)
        else {
            let error = NSError(domain: "DaemonClient", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "failed to serialize daemon command",
            ])
            completion?(.failure(error))
            return
        }
        line.append("\n")
        connectionLock.lock()
        let generation = connectionGeneration
        // Keep queued writes attached to their original socket even if its fd is reused.
        let fd = socketFD >= 0 ? dup(socketFD) : -1
        connectionLock.unlock()
        let lineByteCount = line.utf8.count
        guard fd >= 0 else {
            let error = NSError(domain: "DaemonClient", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "daemon socket is not connected",
            ])
            reportConnectionFailure(error, generation: generation)
            completion?(.failure(error))
            return
        }
        writeQueue.async { [weak self] in
            defer { close(fd) }
            guard let self else { return }
            guard self.isCurrentConnection(generation) else {
                completion?(.failure(NSError(domain: "DaemonClient", code: 7, userInfo: [
                    NSLocalizedDescriptionKey: "daemon command belongs to a closed connection",
                ])))
                return
            }
            let writeResult = line.withUTF8 { raw in
                write(fd, raw.baseAddress!, raw.count)
            }
            if writeResult < 0 || writeResult != lineByteCount {
                let err = errno
                let error = POSIXError(POSIXErrorCode(rawValue: err) ?? .EIO)
                AppLogger.log(
                    "daemon_client_send_failed cmd=\(cmd) bytes=\(lineByteCount) wrote=\(writeResult) errno=\(err)",
                    level: "ERROR"
                )
                self.reportConnectionFailure(error, generation: generation)
                completion?(.failure(error))
                return
            }
            completion?(.success(()))
        }
    }

    func ping(completion: @escaping (Result<DaemonEvent, Error>) -> Void) {
        let token: UInt64 = {
            pingLock.lock()
            defer { pingLock.unlock() }
            nextPingToken &+= 1
            return nextPingToken
        }()
        let finishLock = NSLock()
        var pendingCompletion: ((Result<DaemonEvent, Error>) -> Void)? = completion
        var timeoutWork: DispatchWorkItem?
        let finish: (Result<DaemonEvent, Error>) -> Void = { [weak self] result in
            finishLock.lock()
            let callback = pendingCompletion
            pendingCompletion = nil
            let work = timeoutWork
            timeoutWork = nil
            finishLock.unlock()
            work?.cancel()
            guard let callback else { return }

            if let self {
                self.pingLock.lock()
                self.pendingPings.removeValue(forKey: token)
                self.pendingPingFailers.removeValue(forKey: token)
                self.pingLock.unlock()
            }
            if Thread.isMainThread {
                callback(result)
            } else {
                DispatchQueue.main.async {
                    callback(result)
                }
            }
        }

        let work = DispatchWorkItem {
            finish(.failure(NSError(domain: "DaemonClient", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "ping timeout",
            ])))
        }
        finishLock.lock()
        timeoutWork = work
        finishLock.unlock()

        pingLock.lock()
        pendingPings[token] = { event in
            if event.type == "pong" {
                finish(.success(event))
            } else if event.type == "error" {
                finish(.failure(NSError(domain: "DaemonClient", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: event.message ?? "daemon error",
                ])))
            }
        }
        pendingPingFailers[token] = { error in
            finish(.failure(error))
        }
        pingLock.unlock()

        send(cmd: "ping") { result in
            if case let .failure(error) = result {
                finish(.failure(error))
            }
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 15, execute: work)
    }

    private func readAvailable(fd: Int32, generation: UInt64) {
        guard isCurrentConnection(generation) else { return }
        var chunk = [UInt8](repeating: 0, count: 4096)
        let n = read(fd, &chunk, chunk.count)
        guard n > 0 else {
            let error: Error
            if n == 0 {
                error = NSError(domain: "DaemonClient", code: 6, userInfo: [
                    NSLocalizedDescriptionKey: "daemon socket closed",
                ])
            } else {
                error = POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            AppLogger.log("daemon_client_read_failed n=\(n)", level: "ERROR")
            disconnect()
            onConnectionFailure?(error)
            return
        }
        // Accumulate raw UTF-8 bytes before splitting on 0x0A so multi-byte characters
        // (such as 3-byte Chinese UTF-8 sequences) spanning 4KB read boundaries stay intact.
        readBuffer.append(contentsOf: chunk.prefix(n))
        while let newlineIndex = readBuffer.firstIndex(of: 0x0A) {
            let rawLine = Data(readBuffer[..<newlineIndex])
            readBuffer.removeSubrange(...newlineIndex)
            guard !rawLine.isEmpty,
                  let obj = try? JSONSerialization.jsonObject(with: rawLine) as? [String: Any],
                  let type = obj["type"] as? String
            else { continue }
            let event = DaemonEvent(type: type, raw: obj)
            DispatchQueue.main.async { [weak self] in
                guard let self, self.isCurrentConnection(generation) else { return }
                self.dispatchEvent(event)
            }
        }
    }

    private func dispatchEvent(_ event: DaemonEvent) {
        onEvent?(event)
        pingLock.lock()
        let handlers = Array(pendingPings.values)
        pingLock.unlock()
        for handler in handlers {
            handler(event)
        }
    }

    private func failAllPendingPings(_ error: Error) {
        pingLock.lock()
        let failers = Array(pendingPingFailers.values)
        pendingPings.removeAll()
        pendingPingFailers.removeAll()
        pingLock.unlock()
        for fail in failers {
            fail(error)
        }
    }

    var pendingPingCountForTesting: Int {
        pingLock.lock()
        defer { pingLock.unlock() }
        return max(pendingPings.count, pendingPingFailers.count)
    }

    private func isCurrentConnection(_ generation: UInt64) -> Bool {
        connectionLock.lock()
        defer { connectionLock.unlock() }
        return connectionGeneration == generation
    }

    private func reportConnectionFailure(_ error: Error, generation: UInt64) {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.isCurrentConnection(generation) else { return }
            self.disconnect()
            self.onConnectionFailure?(error)
        }
    }
}
