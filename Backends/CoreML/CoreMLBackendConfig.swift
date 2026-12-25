import CoreML
import Foundation
import TTSKit
import VoiceBench

// MARK: - Errors

/// Every failure raised by the Core ML / TTSKit adapter is surfaced with an explicit
/// `CoreMLBackendError[...]` prefix so the benchmark CSV/`error` column identifies the cause.
public enum CoreMLBackendError: Error, LocalizedError, CustomStringConvertible, Sendable {
    case invalidConfiguration(String)
    case unsupportedLanguage(String, supported: [String])
    case unsupportedVoice(String, supported: [String])
    case modelNotPrepared(String)
    case tokenizerNotPrepared(String)
    case generationFailed(String)
    case protocolViolation(String)
    case downloadFailed(String)

    public var errorDescription: String? { description }

    public var description: String {
        switch self {
        case .invalidConfiguration(let message):
            return "CoreMLBackendError[invalid_configuration]: \(message)"
        case .unsupportedLanguage(let language, let supported):
            return "CoreMLBackendError[unsupported_language]: Request.lang='\(language)' is not mapped by this backend; supported: \(supported.joined(separator: ", "))"
        case .unsupportedVoice(let voice, let supported):
            return "CoreMLBackendError[unsupported_voice]: voice='\(voice)' is not a Qwen3-TTS speaker; supported: \(supported.joined(separator: ", "))"
        case .modelNotPrepared(let message):
            return "CoreMLBackendError[model_not_prepared]: \(message)"
        case .tokenizerNotPrepared(let message):
            return "CoreMLBackendError[tokenizer_not_prepared]: \(message)"
        case .generationFailed(let message):
            return "CoreMLBackendError[generation_failed]: \(message)"
        case .protocolViolation(let message):
            return "CoreMLBackendError[protocol_violation]: \(message)"
        case .downloadFailed(let message):
            return "CoreMLBackendError[download_failed]: \(message)"
        }
    }
}

// MARK: - Constants

/// Frozen facts about the adapter, the pinned TTSKit checkout and the pinned model sources.
/// Values are recorded in `SpeechBackend.metadata` and in the download manifest so a run can
/// be traced back to exact weights and code.
public enum CoreMLBackendConstants {
    /// `--backend` name used by this executable's CLI.
    public static let backendName = "coreml"
    /// Value written to `metadata["backend"]` (the real execution backend).
    public static let backendIdentifier = "coreml-ttskit"
    /// Version of this adapter. Bump when metadata, seed, streaming or prompt-cache behaviour changes.
    public static let adapterVersion = "1"
    public static let ttskitPackage = "argmax-oss-swift"
    /// Local checkout `.local/coreml/argmax-oss-swift`, revision 65e902c3126d23ee1c0bfe1bbecea5216b108a68.
    public static let ttskitRevision = "65e902c3126d23ee1c0bfe1bbecea5216b108a68"
    public static let ttskitRevisionShort = "65e902c"
    public static let modelRepo = "argmaxinc/ttskit-coreml"
    /// Hugging Face commit SHA of `modelRepo` resolved on 2026-12-25 and used for the prescreen.
    public static let pinnedModelRevision = "065712357592bc0d194cf7cd91852c5cde3eb1b8"
    public static let tokenizerRepo = "Qwen/Qwen3-0.6B"
    /// Hugging Face commit SHA of `tokenizerRepo` resolved on 2026-12-25.
    public static let pinnedTokenizerRevision = "c1899de289a04d12100db370d81485cdf75e47ca"
    public static let defaultDownloadBase = ".local/coreml/models"
    public static let defaultVoice = "vivian"
    public static let expectedSampleRate = 24000
    public static let modelFamilyDir = "qwen3_tts"
    public static let downloadMarkerName = ".ttskit-download.json"
}

// MARK: - Compute settings

public enum CoreMLComputeSetting: String, CaseIterable, Sendable {
    case all
    case cpuOnly
    case cpuAndGPU
    case cpuAndNeuralEngine

    public var mlComputeUnits: MLComputeUnits {
        switch self {
        case .all: return .all
        case .cpuOnly: return .cpuOnly
        case .cpuAndGPU: return .cpuAndGPU
        case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        }
    }

    public static let allowedList = CoreMLComputeSetting.allCases.map(\.rawValue).joined(separator: "|")
}

public enum CoreMLSpeechDecoderModeSetting: String, CaseIterable, Sendable {
    case latency
    case throughput

    public var ttsKitMode: Qwen3SpeechDecoderMode {
        switch self {
        case .latency: return .latencyOptimized
        case .throughput: return .throughputOptimized
        }
    }

    public static let allowedList = CoreMLSpeechDecoderModeSetting.allCases.map(\.rawValue).joined(separator: "|")
}

public enum CoreMLMultiCodeDecoderModeSetting: String, CaseIterable, Sendable {
    case stepped
    case fused

    public var ttsKitMode: Qwen3MultiCodeDecoderMode {
        switch self {
        case .stepped: return .stepped
        case .fused: return .fused
        }
    }

    public static let allowedList = CoreMLMultiCodeDecoderModeSetting.allCases.map(\.rawValue).joined(separator: "|")
}

/// Controls how TTSKit's single-slot prompt cache is treated across requests.
///
/// - `multi` (default): keep one TTSKit prefix cache per (voice, language) and restore it
///   before each request. Both supported languages are built once during backend load.
/// - `single`: leave TTSKit's own single-slot cache untouched (rebuild when voice/language changes).
/// - `off`: clear the cache before every request so the full prefix is prefilled each time.
public enum CoreMLPromptCachePolicy: String, CaseIterable, Sendable {
    case multi
    case single
    case off

    public static let allowedList = CoreMLPromptCachePolicy.allCases.map(\.rawValue).joined(separator: "|")
}

// MARK: - Configuration

/// Parsed, validated `--backend-config` for the Core ML backend.
///
/// Unknown keys and invalid values throw `CoreMLBackendError.invalidConfiguration`:
/// no option is silently ignored and no model/voice/language is silently substituted.
public struct CoreMLBackendConfiguration: Sendable {
    public let model: TTSModelVariant
    public let modelKey: String
    public let voice: String

    public let compute: CoreMLComputeSetting
    public let embedderCompute: CoreMLComputeSetting
    public let codeDecoderCompute: CoreMLComputeSetting
    public let multiCodeDecoderCompute: CoreMLComputeSetting
    public let speechDecoderCompute: CoreMLComputeSetting
    public let speechDecoderMode: CoreMLSpeechDecoderModeSetting
    public let multiCodeDecoderMode: CoreMLMultiCodeDecoderModeSetting
    public let promptCachePolicy: CoreMLPromptCachePolicy

    public let downloadBase: String
    public let downloadRevision: String
    public let tokenizerFolder: String
    public let tokenizerRevision: String
    public let prewarm: Bool
    public let seedDefault: UInt64?
    public let verifyStreamDigest: Bool
    public let verbose: Bool

    /// Keys accepted in `--backend-config` / `BenchmarkConfig.backendConfig`.
    public static let supportedKeys: Set<String> = [
        "model", "voice", "compute",
        "embedder_compute", "code_decoder_compute", "multi_code_decoder_compute", "speech_decoder_compute",
        "speech_decoder_mode", "multi_code_decoder_mode", "prompt_cache",
        "download_base", "download_revision", "tokenizer_folder", "tokenizer_revision",
        "prewarm", "seed", "verify_stream_digest", "verbose"
    ]

    /// Languages accepted in `Request.lang` and the exact TTSKit/Qwen3 language passed for each.
    public static let languageMap: [(request: String, ttsKit: String)] = [
        ("zh-CN", "chinese"),
        ("en-US", "english")
    ]
    public static let supportedRequestLanguages = languageMap.map(\.request)
    public static let supportedVoices = Qwen3Speaker.allCases.map(\.rawValue)

    public init(_ raw: [String: String]) throws {
        let unknown = Set(raw.keys).subtracting(Self.supportedKeys)
        if !unknown.isEmpty {
            throw CoreMLBackendError.invalidConfiguration(
                "unknown backendConfig key(s): \(unknown.sorted().joined(separator: ", ")). Supported: \(Self.supportedKeys.sorted().joined(separator: ", "))")
        }
        func value(_ key: String) throws -> String? {
            guard let v = raw[key] else { return nil }
            let t = v.trimmingCharacters(in: .whitespacesAndNewlines)
            if t.isEmpty {
                throw CoreMLBackendError.invalidConfiguration("backendConfig '\(key)' is empty")
            }
            return t
        }
        func requiredEnum<T: RawRepresentable & Sendable>(_ key: String, _ type: T.Type, allowed: String) throws -> T? where T.RawValue == String {
            guard let v = try value(key) else { return nil }
            guard let parsed = T(rawValue: v) else {
                throw CoreMLBackendError.invalidConfiguration("invalid value '\(v)' for '\(key)'; allowed: \(allowed)")
            }
            return parsed
        }
        func bool(_ key: String) throws -> Bool? {
            guard let v = try value(key) else { return nil }
            switch v.lowercased() {
            case "true", "1": return true
            case "false", "0": return false
            default:
                throw CoreMLBackendError.invalidConfiguration("invalid boolean '\(v)' for '\(key)'; allowed: true|false")
            }
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        func absolutePath(_ path: String) -> String {
            if path.hasPrefix("/") { return URL(fileURLWithPath: path).standardizedFileURL.path }
            return URL(fileURLWithPath: path, relativeTo: cwd).standardizedFileURL.path
        }

        // Model.
        let modelKey = try value("model") ?? "0.6b"
        switch modelKey {
        case "0.6b": self.model = .qwen3TTS_0_6b
        case "1.7b": self.model = .qwen3TTS_1_7b
        default:
            throw CoreMLBackendError.invalidConfiguration("invalid value '\(modelKey)' for 'model'; allowed: 0.6b|1.7b")
        }
        self.modelKey = modelKey

        // Voice: validated against the Qwen3 speaker table before TTSKit can fall back to `.ryan`.
        let voice = try value("voice") ?? CoreMLBackendConstants.defaultVoice
        guard Self.supportedVoices.contains(voice) else {
            throw CoreMLBackendError.unsupportedVoice(voice, supported: Self.supportedVoices)
        }
        self.voice = voice

        // Compute: default to cpuAndNeuralEngine for decoders and cpuOnly for embedders
        // (matching TTSKit's optimal default for small table lookups). If the caller passes
        // `compute=...` explicitly without `embedder_compute=...`, embedderCompute follows
        // `compute` so same-graph compute-unit ablation experiments stay accurate.
        let explicitCompute = try requiredEnum("compute", CoreMLComputeSetting.self, allowed: CoreMLComputeSetting.allowedList)
        let compute = explicitCompute ?? .cpuAndNeuralEngine
        self.compute = compute
        let explicitEmbedderCompute = try requiredEnum("embedder_compute", CoreMLComputeSetting.self, allowed: CoreMLComputeSetting.allowedList)
        self.embedderCompute = explicitEmbedderCompute ?? (explicitCompute ?? .cpuOnly)
        self.codeDecoderCompute = try requiredEnum("code_decoder_compute", CoreMLComputeSetting.self, allowed: CoreMLComputeSetting.allowedList) ?? compute
        self.multiCodeDecoderCompute = try requiredEnum("multi_code_decoder_compute", CoreMLComputeSetting.self, allowed: CoreMLComputeSetting.allowedList) ?? compute
        self.speechDecoderCompute = try requiredEnum("speech_decoder_compute", CoreMLComputeSetting.self, allowed: CoreMLComputeSetting.allowedList) ?? compute

        self.speechDecoderMode = try requiredEnum("speech_decoder_mode", CoreMLSpeechDecoderModeSetting.self, allowed: CoreMLSpeechDecoderModeSetting.allowedList) ?? .latency
        self.multiCodeDecoderMode = try requiredEnum("multi_code_decoder_mode", CoreMLMultiCodeDecoderModeSetting.self, allowed: CoreMLMultiCodeDecoderModeSetting.allowedList) ?? .stepped
        self.promptCachePolicy = try requiredEnum("prompt_cache", CoreMLPromptCachePolicy.self, allowed: CoreMLPromptCachePolicy.allowedList) ?? .multi

        // Paths.
        let downloadBaseRaw = try value("download_base") ?? CoreMLBackendConstants.defaultDownloadBase
        self.downloadBase = absolutePath(downloadBaseRaw)
        self.downloadRevision = try value("download_revision") ?? CoreMLBackendConstants.pinnedModelRevision
        let tokenizerDefault = URL(fileURLWithPath: self.downloadBase, isDirectory: true)
            .appendingPathComponent("tokenizer", isDirectory: true)
            .appendingPathComponent("qwen3-0.6b", isDirectory: true).path
        self.tokenizerFolder = absolutePath(try value("tokenizer_folder") ?? tokenizerDefault)
        self.tokenizerRevision = try value("tokenizer_revision") ?? CoreMLBackendConstants.pinnedTokenizerRevision

        self.prewarm = try bool("prewarm") ?? false
        if let seedValue = try value("seed") {
            guard let parsed = UInt64(seedValue) else {
                throw CoreMLBackendError.invalidConfiguration("invalid value '\(seedValue)' for 'seed'; expected unsigned 64-bit integer")
            }
            self.seedDefault = parsed
        } else {
            self.seedDefault = nil
        }
        self.verifyStreamDigest = try bool("verify_stream_digest") ?? false
        self.verbose = try bool("verbose") ?? false
    }

    // MARK: Derived

    /// Hub cache layout used by TTSKit's vendored HubApi:
    /// `<downloadBase>/models/<owner>/<repo>` (no `snapshots/<sha>` directory).
    public var modelFolderPath: String {
        URL(fileURLWithPath: downloadBase, isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent(CoreMLBackendConstants.modelRepo, isDirectory: true).path
    }

    public var downloadBaseURL: URL { URL(fileURLWithPath: downloadBase, isDirectory: true) }
    public var modelFolderURL: URL { URL(fileURLWithPath: modelFolderPath, isDirectory: true) }
    public var tokenizerFolderURL: URL { URL(fileURLWithPath: tokenizerFolder, isDirectory: true) }

    public var modelVersionDir: String { model.versionDir }
    public var modelID: String { "\(CoreMLBackendConstants.modelRepo)/\(model.versionDir)" }

    public var computeOptions: ComputeOptions {
        ComputeOptions(
            embedderComputeUnits: embedderCompute.mlComputeUnits,
            codeDecoderComputeUnits: codeDecoderCompute.mlComputeUnits,
            multiCodeDecoderComputeUnits: multiCodeDecoderCompute.mlComputeUnits,
            speechDecoderComputeUnits: speechDecoderCompute.mlComputeUnits
        )
    }

    /// The six CoreML components and the quantisation variant selected for each by TTSKit.
    public var componentVariants: [(component: String, variant: String)] {
        [
            ("text_projector", model.textProjectorVariant),
            ("code_embedder", model.codeEmbedderVariant),
            ("multi_code_embedder", model.multiCodeEmbedderVariant),
            ("code_decoder", model.codeDecoderVariant),
            ("multi_code_decoder", model.multiCodeDecoderVariant),
            ("speech_decoder", model.speechDecoderVariant)
        ]
    }

    /// Frozen TTSKit/Qwen generation parameters. All values are the TTSKit defaults except
    /// `chunkingStrategy = .none` (one prescreen sentence = one generation request).
    public var generationOptions: GenerationOptions {
        GenerationOptions(
            temperature: GenerationOptions.defaultTemperature,
            topK: GenerationOptions.defaultTopK,
            repetitionPenalty: GenerationOptions.defaultRepetitionPenalty,
            maxNewTokens: GenerationOptions.defaultMaxNewTokens,
            concurrentWorkerCount: 0,
            chunkingStrategy: TextChunkingStrategy.none,
            targetChunkSize: nil,
            minChunkSize: nil,
            instruction: nil,
            forceLegacyEmbedPath: false
        )
    }

    /// Effective seed for a request. `Request.seed` is authoritative (see `RequestSeededTTSKit`);
    /// the optional `seed` backend key is only a default for a zero `Request.seed`, which the
    /// benchmark's `StableSeed.derive` never produces in practice.
    public func effectiveSeed(for request: Request) -> UInt64 {
        if request.seed == 0, let fallback = seedDefault { return fallback }
        return request.seed
    }
}

// MARK: - Request validation

public enum CoreMLRequestValidation {
    /// Maps `Request.lang` to the exact `Qwen3Language` raw value. Throws instead of letting
    /// TTSKit's internal `Qwen3Language(rawValue:) ?? .english` fallback hide a bad request.
    public static func ttsKitLanguage(for requestLanguage: String) throws -> String {
        if let match = CoreMLBackendConfiguration.languageMap.first(where: { $0.request == requestLanguage }) {
            return match.ttsKit
        }
        throw CoreMLBackendError.unsupportedLanguage(requestLanguage, supported: CoreMLBackendConfiguration.supportedRequestLanguages)
    }

    /// Rejects an unsupported voice before TTSKit's `Qwen3Speaker(rawValue:) ?? .ryan` fallback.
    public static func validateVoice(_ voice: String) throws {
        guard CoreMLBackendConfiguration.supportedVoices.contains(voice) else {
            throw CoreMLBackendError.unsupportedVoice(voice, supported: CoreMLBackendConfiguration.supportedVoices)
        }
    }

    public static func validate(_ request: Request, voice: String) throws {
        try validateVoice(voice)
        _ = try ttsKitLanguage(for: request.lang)
        if request.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw CoreMLBackendError.invalidConfiguration("Request.text is empty (sample \(request.id))")
        }
    }
}
