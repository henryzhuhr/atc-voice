import Foundation

// MARK: - Corpus

public struct CorpusEntry: Codable, Sendable, Equatable {
    public let id: String
    public let text: String
    public let lang: String
    public let group: String
    public let order: Int

    public init(id: String, text: String, lang: String, group: String, order: Int) {
        self.id = id
        self.text = text
        self.lang = lang
        self.group = group
        self.order = order
    }
}

public struct CorpusFile: Codable, Sendable {
    public let version: String
    public let source: String?
    public let sourceSha256: String?
    public let entries: [CorpusEntry]
    public let prescreen: [String]?
    public let alternatingOrder: [String]?

    enum CodingKeys: String, CodingKey {
        case version, source, entries, prescreen, alternatingOrder
        case sourceSha256 = "source_sha256"
    }

    public init(version: String, source: String?, sourceSha256: String?, entries: [CorpusEntry],
                prescreen: [String]?, alternatingOrder: [String]?) {
        self.version = version
        self.source = source
        self.sourceSha256 = sourceSha256
        self.entries = entries
        self.prescreen = prescreen
        self.alternatingOrder = alternatingOrder
    }
}

// MARK: - Benchmark configuration

/// All values that could influence a measurement must be frozen in this struct before a run.
public struct BenchmarkConfig: Codable, Sendable {
    public var runID: String
    public var configID: String
    public var outputDir: String
    public var corpusPath: String
    public var sampleIDs: [String]?
    public var phase: String
    public var round: Int
    public var attempt: Int
    public var seedGroup: String
    public var seed: UInt64?
    public var stream: Bool
    public var timeoutSeconds: Double
    public var simulated: Bool
    public var backendName: String
    public var backendConfig: [String: String]
    public var loadCondition: String
    public var extra: [String: String]

    public init(runID: String,
                configID: String = "default",
                outputDir: String = "results/runs/run",
                corpusPath: String = "Resources/corpus.v1.json",
                sampleIDs: [String]? = nil,
                phase: String = "formal",
                round: Int = 0,
                attempt: Int = 1,
                seedGroup: String = "fixed",
                seed: UInt64? = nil,
                stream: Bool = false,
                timeoutSeconds: Double = 60,
                simulated: Bool = false,
                backendName: String = "simulator",
                backendConfig: [String: String] = [:],
                loadCondition: String = "none",
                extra: [String: String] = [:]) {
        self.runID = runID
        self.configID = configID
        self.outputDir = outputDir
        self.corpusPath = corpusPath
        self.sampleIDs = sampleIDs
        self.phase = phase
        self.round = round
        self.attempt = attempt
        self.seedGroup = seedGroup
        self.seed = seed
        self.stream = stream
        self.timeoutSeconds = timeoutSeconds
        self.simulated = simulated
        self.backendName = backendName
        self.backendConfig = backendConfig
        self.loadCondition = loadCondition
        self.extra = extra
    }

    public static func fromEnvironment(_ env: [String: String] = ProcessInfo.processInfo.environment) throws -> BenchmarkConfig {
        if let path = env["VOICEBENCH_CONFIG"], !path.isEmpty {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            return try JSONDecoder().decode(BenchmarkConfig.self, from: data)
        }
        let now = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
            .replacingOccurrences(of: "-", with: "")
        return BenchmarkConfig(runID: env["VOICEBENCH_RUN_ID"] ?? "run-\(now)",
                               outputDir: env["VOICEBENCH_OUT"] ?? "results/runs/run-\(now)")
    }
}

// MARK: - Chunk and measurement records

public struct ChunkEvent: Codable, Sendable {
    public let index: Int
    public let arrivalMs: Double
    public let samples: Int
    public let sampleRate: Int
    public let cumulativeSamples: Int

    public init(index: Int, arrivalMs: Double, samples: Int, sampleRate: Int, cumulativeSamples: Int) {
        self.index = index
        self.arrivalMs = arrivalMs
        self.samples = samples
        self.sampleRate = sampleRate
        self.cumulativeSamples = cumulativeSamples
    }
}

public struct MeasurementResult: Codable, Sendable {
    public var status: String
    public var firstChunkMs: Double?
    public var firstSpeechBlockMs: Double?
    public var speechOnsetMs: Double?
    public var leadingSilenceMs: Double?
    public var bufferReadyMs: Double?
    public var samples: Int
    public var sampleRate: Int
    public var channels: Int
    public var totalMs: Double
    public var rtf: Double?
    public var streamingApplicable: Bool
    public var underruns: Int?
    public var chunkCount: Int
    public var notes: [String]

    public init(status: String, firstChunkMs: Double? = nil, firstSpeechBlockMs: Double? = nil,
                speechOnsetMs: Double? = nil, leadingSilenceMs: Double? = nil,
                bufferReadyMs: Double? = nil, samples: Int, sampleRate: Int, channels: Int = 1,
                totalMs: Double = 0, rtf: Double? = nil, streamingApplicable: Bool = false,
                underruns: Int? = nil, chunkCount: Int, notes: [String] = []) {
        self.status = status
        self.firstChunkMs = firstChunkMs
        self.firstSpeechBlockMs = firstSpeechBlockMs
        self.speechOnsetMs = speechOnsetMs
        self.leadingSilenceMs = leadingSilenceMs
        self.bufferReadyMs = bufferReadyMs
        self.samples = samples
        self.sampleRate = sampleRate
        self.channels = channels
        self.totalMs = totalMs
        self.rtf = rtf
        self.streamingApplicable = streamingApplicable
        self.underruns = underruns
        self.chunkCount = chunkCount
        self.notes = notes
    }
}

public struct RunRecord: Codable, Sendable {
    public var runID: String
    public var configID: String
    public var backend: String
    public var modelID: String
    public var modelRevision: String
    public var voice: String
    public var lang: String
    public var group: String
    public var phase: String
    public var loadCondition: String
    public var round: Int
    public var attempt: Int
    public var seedGroup: String
    public var seed: UInt64
    public var sampleID: String
    public var status: String
    public var streaming: Bool
    public var firstChunkMs: Double?
    public var firstSpeechBlockMs: Double?
    public var speechOnsetMs: Double?
    public var leadingSilenceMs: Double?
    public var bufferReadyMs: Double?
    public var totalMs: Double
    public var samples: Int
    public var sampleRate: Int
    public var channels: Int
    public var rtf: Double?
    public var underruns: Int?
    public var chunkCount: Int
    public var rssMB: Double?
    public var peakRSSMB: Double?
    public var error: String?
    public var audioPath: String
    public var chunksPath: String

    public init(runID: String, configID: String, backend: String, modelID: String, modelRevision: String,
                voice: String, lang: String, group: String, phase: String, loadCondition: String = "none",
                round: Int, attempt: Int,
                seedGroup: String, seed: UInt64, sampleID: String, status: String, streaming: Bool,
                totalMs: Double, samples: Int, sampleRate: Int, channels: Int, rtf: Double?,
                chunkCount: Int, audioPath: String, chunksPath: String) {
        self.runID = runID
        self.configID = configID
        self.backend = backend
        self.modelID = modelID
        self.modelRevision = modelRevision
        self.voice = voice
        self.lang = lang
        self.group = group
        self.phase = phase
        self.loadCondition = loadCondition
        self.round = round
        self.attempt = attempt
        self.seedGroup = seedGroup
        self.seed = seed
        self.sampleID = sampleID
        self.status = status
        self.streaming = streaming
        self.totalMs = totalMs
        self.samples = samples
        self.sampleRate = sampleRate
        self.channels = channels
        self.rtf = rtf
        self.chunkCount = chunkCount
        self.audioPath = audioPath
        self.chunksPath = chunksPath
    }
}

public struct RunSummary: Codable, Sendable {
    public let runID: String
    public let configID: String
    public let outputDir: String
    public let attempted: Int
    public let ok: Int
    public let failed: Int
    public let summaryPath: String?
    public let groups: [GroupSummary]
}
