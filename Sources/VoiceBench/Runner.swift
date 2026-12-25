import Foundation

public struct BenchmarkTimeout: Error, CustomStringConvertible {
    public var description: String { "timeout" }
}

private final class ChunkRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var chunkList: [ChunkEvent] = []
    private var sampleList: [Float] = []
    private var cumulative = 0
    private var peakRSS: Double = 0

    func record(_ chunk: [Float], sampleRate: Int, arrivalMs: Double) {
        lock.lock()
        defer { lock.unlock() }
        if let rss = ProcessMemory.residentMB(), rss > peakRSS { peakRSS = rss }
        // Empty chunks must not count as the first block and contribute no audio.
        guard !chunk.isEmpty else { return }
        cumulative += chunk.count
        chunkList.append(ChunkEvent(index: chunkList.count, arrivalMs: arrivalMs, samples: chunk.count,
                                    sampleRate: sampleRate, cumulativeSamples: cumulative))
        sampleList.append(contentsOf: chunk)
    }

    func noteRSS() {
        lock.lock()
        if let rss = ProcessMemory.residentMB(), rss > peakRSS { peakRSS = rss }
        lock.unlock()
    }

    func snapshot() -> (chunks: [ChunkEvent], samples: [Float], peakRSSMB: Double) {
        lock.lock()
        defer { lock.unlock() }
        return (chunkList, sampleList, peakRSS)
    }
}

private struct ConfigSnapshot: Codable {
    let config: BenchmarkConfig
    let backendMetadata: [String: String]
    let startedAt: String
    let operatingSystem: String
    let processorCount: Int
    let machine: String?
    let memoryBytes: UInt64?
    let commandLine: [String]
}

private func sysctlString(_ name: String) -> String? {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var value = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
    return String(cString: value)
}

private func sysctlUInt64(_ name: String) -> UInt64? {
    var value: UInt64 = 0
    var size = MemoryLayout<UInt64>.size
    guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
    return value
}

private func withTimeout(seconds: Double, operation: @escaping @Sendable () async throws -> Void) async throws {
    try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            let nanos = UInt64(max(0.001, seconds) * 1_000_000_000.0)
            try await Task.sleep(nanoseconds: nanos)
            throw BenchmarkTimeout()
        }
        do {
            try await group.next()
            group.cancelAll()
        } catch {
            group.cancelAll()
            throw error
        }
    }
}

extension Benchmark {
    @discardableResult
    public static func execute(_ factory: @escaping BackendFactory, config: BenchmarkConfig) async throws -> RunSummary {
        let corpus = try Corpus.load(path: config.corpusPath)
        let entries = try corpus.select(ids: config.sampleIDs)
        let fm = FileManager.default
        let outURL = URL(fileURLWithPath: config.outputDir, isDirectory: true)
        let audioDir = outURL.appendingPathComponent("audio", isDirectory: true)
        let chunksDir = outURL.appendingPathComponent("chunks", isDirectory: true)
        try fm.createDirectory(at: audioDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: chunksDir, withIntermediateDirectories: true)
        let csvURL = outURL.appendingPathComponent("sentences.csv")
        try CSV.ensureHeader(at: csvURL)

        let startedAt = ISO8601DateFormatter().string(from: Date())
        let backend = try await factory(config.backendConfig)
        let meta = backend.metadata
        try writeConfigSnapshot(outURL: outURL, config: config, meta: meta, startedAt: startedAt)

        var records: [RunRecord] = []
        var stop = false
        for entry in entries where !stop {
            let seed = StableSeed.derive(sampleID: entry.id, round: config.round,
                                         seedGroup: config.seedGroup, explicit: config.seed)
            let request = Request(id: entry.id, lang: entry.lang, text: entry.text,
                                  seed: seed, stream: config.stream)
            let recorder = ChunkRecorder()
            let sampler = PeakRSSSampler()
            let startNanos = DispatchTime.now().uptimeNanoseconds
            sampler.start()
            var status = "ok"
            var errorMessage: String?
            do {
                try await withTimeout(seconds: config.timeoutSeconds) {
                    try await backend.generate(request) { chunk, sampleRate in
                        let arrivalMs = Double(DispatchTime.now().uptimeNanoseconds &- startNanos) / 1_000_000.0
                        recorder.record(chunk, sampleRate: sampleRate, arrivalMs: arrivalMs)
                    }
                }
            } catch is BenchmarkTimeout {
                status = "timeout"
                errorMessage = "timeout after \(config.timeoutSeconds)s"
                stop = true
            } catch is CancellationError {
                status = "error"
                errorMessage = "cancelled"
            } catch {
                status = "error"
                errorMessage = String(describing: error)
            }
            let totalMs = Double(DispatchTime.now().uptimeNanoseconds &- startNanos) / 1_000_000.0
            sampler.stop()
            recorder.noteRSS()
            let snapshot = recorder.snapshot()
            let measured = SpeechMeasurement.analyze(samples: snapshot.samples, chunks: snapshot.chunks,
                                                      totalMs: totalMs, streamRequested: config.stream)
            if status == "ok" { status = measured.status }

            let base = "\(entry.id)-r\(config.round)-a\(config.attempt)"
            let audioRel = "audio/\(base).wav"
            let chunksRel = "chunks/\(base).jsonl"
            let audioURL = outURL.appendingPathComponent(audioRel)
            let chunksURL = outURL.appendingPathComponent(chunksRel)
            if !snapshot.samples.isEmpty {
                try? WAVWriter.write(samples: snapshot.samples, sampleRate: measured.sampleRate, to: audioURL)
            }
            let encoder = JSONEncoder()
            var lines = ""
            for c in snapshot.chunks {
                if let data = try? encoder.encode(c), let s = String(data: data, encoding: .utf8) {
                    lines += s + "\n"
                }
            }
            try? lines.write(to: chunksURL, atomically: true, encoding: .utf8)

            var record = RunRecord(
                runID: config.runID, configID: config.configID,
                backend: meta["backend"] ?? config.backendName,
                modelID: meta["model_id"] ?? "unknown",
                modelRevision: meta["model_revision"] ?? "unknown",
                voice: meta["voice"] ?? "unknown",
                lang: entry.lang, group: entry.group, phase: config.phase,
                loadCondition: config.loadCondition,
                round: config.round, attempt: config.attempt,
                seedGroup: config.seedGroup, seed: seed, sampleID: entry.id,
                status: status, streaming: config.stream, totalMs: totalMs,
                samples: measured.samples, sampleRate: measured.sampleRate,
                channels: measured.channels, rtf: measured.rtf,
                chunkCount: measured.chunkCount, audioPath: audioRel, chunksPath: chunksRel)
            record.firstChunkMs = measured.firstChunkMs
            record.firstSpeechBlockMs = measured.firstSpeechBlockMs
            record.speechOnsetMs = measured.speechOnsetMs
            record.leadingSilenceMs = measured.leadingSilenceMs
            record.bufferReadyMs = measured.bufferReadyMs
            record.underruns = measured.underruns
            record.rssMB = ProcessMemory.residentMB()
            record.peakRSSMB = snapshot.peakRSSMB > 0 ? snapshot.peakRSSMB : nil
            record.error = errorMessage
            try CSV.append(record, to: csvURL)
            records.append(record)

            let handler = FileHandle.standardError
            let msg = "[\(config.runID)] \(entry.id) \(status) total=\(String(format: "%.1f", totalMs))ms " +
                "firstSpeech=\(measured.firstSpeechBlockMs.map { String(format: "%.1f", $0) } ?? "-")ms\n"
            if let d = msg.data(using: .utf8) { try? handler.write(contentsOf: d) }
        }

        let groups = Summary.summarize(records)
        let summaryName = "summary-\(config.phase)-r\(config.round)-a\(config.attempt).json"
        let summaryURL = outURL.appendingPathComponent(summaryName)
        let okCount = records.filter { $0.status == "ok" }.count
        let summary = RunSummary(runID: config.runID, configID: config.configID,
                                 outputDir: config.outputDir, attempted: records.count,
                                 ok: okCount, failed: records.count - okCount,
                                 summaryPath: summaryName, groups: groups)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(summary).write(to: summaryURL, options: .atomic)
        return summary
    }

    private static func writeConfigSnapshot(outURL: URL, config: BenchmarkConfig,
                                             meta: [String: String], startedAt: String) throws {
        let snapshot = ConfigSnapshot(
            config: config, backendMetadata: meta, startedAt: startedAt,
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            processorCount: ProcessInfo.processInfo.activeProcessorCount,
            machine: sysctlString("machdep.cpu.brand_string"),
            memoryBytes: sysctlUInt64("hw.memsize"),
            commandLine: ProcessInfo.processInfo.arguments)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let name = "config-\(config.phase)-r\(config.round)-a\(config.attempt).json"
        var url = outURL.appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: url.path) {
            url = outURL.appendingPathComponent("config-\(config.phase)-r\(config.round)-a\(config.attempt)-\(Int(Date().timeIntervalSince1970)).json")
        }
        try encoder.encode(snapshot).write(to: url, options: .atomic)
    }
}
