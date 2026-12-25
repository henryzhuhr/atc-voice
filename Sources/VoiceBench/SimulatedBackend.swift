import Foundation

public enum SimulatedError: Error, LocalizedError, CustomStringConvertible {
    case message(String)

    public var errorDescription: String? {
        switch self {
        case .message(let m): return m
        }
    }

    public var description: String {
        switch self {
        case .message(let m): return "SimulatedError: \(m)"
        }
    }
}

/// Deterministic synthetic backend used to validate the measurement pipeline. It never
/// touches a model or the network and is always tagged simulated.
public struct SimulatedBackend: SpeechBackend {
    public let metadata: [String: String]
    private let scenario: String
    private let sampleRate: Int
    private let totalSamples: Int
    private let chunkSamples: Int
    private let leadingSilenceSamples: Int
    private let delayPerChunkMs: Double
    private let emptyChunksBefore: Int
    private let failAfterChunks: Int
    private let timeoutSleepSeconds: Double

    public init(config: [String: String]) {
        func intValue(_ key: String, _ defaultValue: Int) -> Int {
            Int(config[key] ?? "") ?? defaultValue
        }
        func doubleValue(_ key: String, _ defaultValue: Double) -> Double {
            Double(config[key] ?? "") ?? defaultValue
        }
        let scenario = config["scenario"] ?? "ok"
        self.scenario = scenario
        self.sampleRate = intValue("sampleRate", 24000)
        self.totalSamples = max(1, intValue("samples", 24000))
        self.chunkSamples = max(1, intValue("chunkSamples", 4800))
        self.leadingSilenceSamples = intValue("leadingSilenceSamples", scenario == "leadingSilence" ? 7200 : 0)
        self.delayPerChunkMs = doubleValue("delayPerChunkMs", 0)
        self.emptyChunksBefore = intValue("emptyChunksBefore", scenario == "emptyChunks" ? 2 : 0)
        self.failAfterChunks = intValue("failAfterChunks", scenario == "truncated" ? 2 : -1)
        self.timeoutSleepSeconds = doubleValue("timeoutSleepSeconds", 10)
        self.metadata = [
            "backend": "simulator",
            "model_id": "simulated-sine-v1",
            "model_revision": "sim",
            "voice": "sim",
            "sample_rate": String(sampleRate),
            "simulated": "true",
            "scenario": scenario
        ]
    }

    public func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void) async throws {
        if scenario == "error" {
            throw SimulatedError.message("simulated generation failure")
        }
        if scenario == "timeout" {
            try await Task.sleep(nanoseconds: UInt64(max(0.001, timeoutSleepSeconds) * 1_000_000_000))
            throw SimulatedError.message("simulated timeout body returned")
        }
        let sr = sampleRate
        if emptyChunksBefore > 0 {
            for _ in 0..<emptyChunksBefore { emit([], sr) }
        }
        let silent = scenario == "silence"
        let changeRate = scenario == "sampleRateChange"
        var produced = 0
        var chunkIndex = 0
        while produced < totalSamples {
            if Task.isCancelled { throw CancellationError() }
            if failAfterChunks >= 0 && chunkIndex >= failAfterChunks {
                throw SimulatedError.message("simulated truncated output after \(chunkIndex) chunks")
            }
            let n = min(chunkSamples, totalSamples - produced)
            var chunk = [Float](repeating: 0, count: n)
            if !silent {
                for j in 0..<n {
                    let i = produced + j
                    if i >= leadingSilenceSamples {
                        chunk[j] = 0.1 * Float(sin(2.0 * Double.pi * 1000.0 * Double(i) / Double(sr)))
                    }
                }
            }
            if delayPerChunkMs > 0 {
                try await Task.sleep(nanoseconds: UInt64(delayPerChunkMs * 1_000_000))
            }
            var emitRate = sr
            if changeRate && chunkIndex == 1 { emitRate = sr * 2 }
            emit(chunk, emitRate)
            produced += n
            chunkIndex += 1
        }
    }
}

public enum SimulatedBackendFactory {
    public static func make(_ config: [String: String]) async throws -> any SpeechBackend {
        if (config["scenario"] ?? "ok") == "loadFailure" {
            throw SimulatedError.message("simulated model load failure")
        }
        return SimulatedBackend(config: config)
    }
}
