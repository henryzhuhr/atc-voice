import Foundation
import CryptoKit
import MLX
import MLXAudioCore
import MLXAudioTTS
import VoiceBench

// MARK: - Public constants

/// Facts about the pinned Swift MLX toolchain used by this adapter.
///
/// The package dependency is pinned in the root `Package.swift`; the values below are
/// compile-time documentation of that pin and are copied into every run's config snapshot.
public enum MLXBackendInfo {
    public static let backendName = "mlx-swift"
    public static let defaultModelID = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
    public static let defaultModelRevision = "049ef77fe8816b536193c0c25f9a214d17921282"
    public static let defaultVoice = "Vivian"
    public static let expectedSampleRate = 24000
    public static let mlxAudioSwiftRevision = "ea001a1087a813abd1d73d7267fb9f807bddb319"
    public static let mlxAudioSwiftRepository = "https://github.com/Neywa-Labs/mlx-audio-swift.git"
    public static let mlxSwiftVersion = "0.33.1"
    public static let mlxSwiftRevision = "4838dd67987ffb10bfa75005cdf5f8766171d3e8"
    public static let toolchain = "Apple Swift 6.4.4 (swiftlang-6.4.4.3.6), arm64-apple-macosx27.3.0"
    public static let defaultStreamingInterval: Double = 0.16
}

// MARK: - Errors

public enum MLXBackendError: Error, LocalizedError, CustomStringConvertible, Sendable {
    case invalidConfiguration(String)
    case modelPathNotFound(path: String, expected: String)
    case invalidModelDirectory(path: String, reason: String)
    case unsupportedVoice(String, supported: [String])
    case unsupportedLanguage(String, supportedRequestLanguages: [String], checkpointLanguages: [String])
    case sampleRateMismatch(expected: Int, actual: Int)
    case modelLoadFailed(path: String, underlying: String)
    case emptyText(id: String)
    case generationFailed(id: String, underlying: String)
    case emptyAudio(id: String, stream: Bool)
    case invalidAudioShape(id: String, shape: [Int])
    case nonFiniteAudio(id: String)
    case missingComponent(String)

    public var errorDescription: String? { description }

    public var description: String {
        switch self {
        case .invalidConfiguration(let message):
            return "MLX backend configuration error: \(message)"
        case .modelPathNotFound(let path, let expected):
            return "MLX model path not found or not a loadable model directory: '\(path)'. \(expected)"
        case .invalidModelDirectory(let path, let reason):
            return "MLX model directory '\(path)' is invalid: \(reason)"
        case .unsupportedVoice(let voice, let supported):
            return "unsupported voice '\(voice)' for this checkpoint; supported voices: \(supported.joined(separator: ", ")). No fallback is performed."
        case .unsupportedLanguage(let language, let supportedRequestLanguages, let checkpointLanguages):
            return "unsupported request language '\(language)'; supported request languages: \(supportedRequestLanguages.joined(separator: ", ")); checkpoint languages: \(checkpointLanguages.joined(separator: ", ")). No fallback is performed."
        case .sampleRateMismatch(let expected, let actual):
            return "sample rate mismatch: checkpoint config says \(expected) Hz but loaded model reports \(actual) Hz"
        case .modelLoadFailed(let path, let underlying):
            return "failed to load MLX model from '\(path)': \(underlying)"
        case .emptyText(let id):
            return "request '\(id)' has empty text"
        case .generationFailed(let id, let underlying):
            return "MLX generation failed for '\(id)': \(underlying)"
        case .emptyAudio(let id, let stream):
            return "MLX \(stream ? "streaming " : "")generation for '\(id)' produced no audio samples"
        case .invalidAudioShape(let id, let shape):
            return "unexpected audio shape for '\(id)': \(shape); expected mono (1-D or [1, T])"
        case .nonFiniteAudio(let id):
            return "generated audio for '\(id)' contains non-finite samples"
        case .missingComponent(let message):
            return "MLX model is missing a required component: \(message)"
        }
    }
}

// MARK: - Generation settings (frozen, recorded in metadata)

struct MLXGenerationSettings: Sendable {
    let temperature: Float
    let topP: Float
    let topK: Int
    let repetitionPenalty: Float
    let minP: Float
    let maxTokens: Int

    func makeParameters(seed: UInt64) -> GenerateParameters {
        GenerateParameters(
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            topK: topK,
            minP: minP,
            repetitionPenalty: repetitionPenalty,
            seed: seed
        )
    }

    var summary: String {
        "temperature=\(fmtFloat(temperature)),top_p=\(fmtFloat(topP)),top_k=\(topK),repetition_penalty=\(fmtFloat(repetitionPenalty)),min_p=\(fmtFloat(minP)),max_tokens=\(maxTokens)"
    }
}

// MARK: - Checkpoint probe

/// Values read from the local checkpoint files, before/without relying on the runtime.
private struct CheckpointProbe {
    let configSHA256: String
    let generationConfigSHA256: String?
    let ttsModelType: String
    let ttsModelSize: String
    let quantizationDescription: String
    let quantizationBits: Int?
    let quantizationGroupSize: Int?
    let voiceMap: [String: Int]
    let languageMap: [String: Int]
    let configSampleRate: Int?
    let checkpointGenerationConfig: [String: String]
    let speechTokenizerConfigSHA256: String?
}

// MARK: - Backend

/// Native Swift/MLX speech backend for Qwen3-TTS CustomVoice.
///
/// Supports two engines selectable via `--backend-config engine=fast|upstream`:
/// - `fast` (default): `FastQwen3TTSEngine` (decoder-only speech tokenizer skipping the
///   225 MB encoder, native grouped Conv1d in NLC layout, bf16/fp16 decoder weights,
///   compiled 15-step CodePredictor + Gumbel-max Top-K frame graph, 1D RoPE table lookup,
///   per-(voice,language) prefix KV cache, `asyncEval` pipelining, `Memory.cacheLimit`).
/// - `upstream`: pinned `MLXAudioTTS.TTS.loadModel` path for A/B comparison.
///
/// Loading happens exclusively in `MLXBackendFactory.make`; `generate` performs no model
/// loading or warmup, so a cold process can be timed from launch to first sentence.
/// Requests are executed serially.
public final class MLXSpeechBackend: SpeechBackend, @unchecked Sendable {
    public let metadata: [String: String]

    private let fastEngine: FastQwen3TTSEngine?
    private let upstreamModel: (any SpeechGenerationModel)?
    private let sampleRate: Int
    private let voicePrompt: String
    private let speakerName: String
    private let instructionText: String?
    private let generation: MLXGenerationSettings
    private let streamingInterval: Double
    private let languageMap: [String: String]
    private let checkpointLanguages: [String]
    private let modelID: String

    /// Request `lang` -> upstream `language` string. This mirrors the Python prescreen's
    /// per-sentence rule for the frozen corpus: CJK/zh-CN sentences use Chinese, English
    /// sentences use English. Anything else is rejected (no silent auto fallback).
    static let requestLanguageMap: [String: String] = [
        "zh-CN": "Chinese",
        "en-US": "English",
    ]

    init(fastEngine: FastQwen3TTSEngine?,
         upstreamModel: (any SpeechGenerationModel)?,
         sampleRate: Int,
         voicePrompt: String,
         speakerName: String,
         instructionText: String?,
         generation: MLXGenerationSettings,
         streamingInterval: Double,
         checkpointLanguages: [String],
         modelID: String,
         metadata: [String: String]) {
        self.fastEngine = fastEngine
        self.upstreamModel = upstreamModel
        self.sampleRate = sampleRate
        self.voicePrompt = voicePrompt
        self.speakerName = speakerName
        self.instructionText = instructionText
        self.generation = generation
        self.streamingInterval = streamingInterval
        self.languageMap = Self.requestLanguageMap
        self.checkpointLanguages = checkpointLanguages
        self.modelID = modelID
        self.metadata = metadata
    }

    // MARK: SpeechBackend

    public func generate(_ request: Request,
                         emit: @escaping @Sendable ([Float], Int) -> Void) async throws {
        try await generate(request, speakerOverride: nil, instructionOverride: nil, emit: emit)
    }

    public func generate(_ request: Request,
                         speakerOverride: String?,
                         instructionOverride: String?,
                         emit: @escaping @Sendable ([Float], Int) -> Void) async throws {
        let start = DispatchTime.now().uptimeNanoseconds
        let language = try resolveLanguage(request.lang)
        guard !request.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw MLXBackendError.emptyText(id: request.id)
        }
        let effectiveSpeaker = nonEmpty(speakerOverride) ?? speakerName
        let effectiveInstruction = nonEmpty(instructionOverride) ?? instructionText
        let effectiveVoicePrompt: String
        if let effectiveInstruction {
            effectiveVoicePrompt = "\(effectiveSpeaker), \(effectiveInstruction)"
        } else {
            effectiveVoicePrompt = effectiveSpeaker
        }
        if let fastEngine {
            let result: (samples: Int, tokens: Int, firstChunkMs: Double?)
            do {
                result = try fastEngine.generate(
                    text: request.text,
                    speaker: effectiveSpeaker,
                    instruction: effectiveInstruction,
                    language: language,
                    temperature: generation.temperature,
                    topK: generation.topK,
                    repetitionPenalty: generation.repetitionPenalty,
                    maxTokens: generation.maxTokens,
                    seed: request.seed,
                    stream: request.stream,
                    streamingInterval: streamingInterval,
                    emit: emit
                )
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                throw MLXBackendError.generationFailed(id: request.id, underlying: describeError(error))
            }
            guard result.samples > 0 else {
                throw MLXBackendError.emptyAudio(id: request.id, stream: request.stream)
            }
            mlxLog("id=\(request.id) engine=fast stream=\(request.stream) lang=\(request.lang)->\(language) "
                + "seed=\(request.seed) voice=\(effectiveVoicePrompt) tokens=\(result.tokens) samples=\(result.samples) "
                + "sampleRate=\(sampleRate) first_chunk_ms=\(String(format: "%.1f", result.firstChunkMs ?? -1)) "
                + "duration_s=\(String(format: "%.3f", Double(result.samples) / Double(sampleRate))) "
                + "generate_ms=\(String(format: "%.1f", elapsedMs(since: start))) "
                + "mlx_active_mb=\(String(format: "%.1f", Double(Memory.activeMemory) / 1_000_000.0)) "
                + "mlx_peak_memory_mb=\(String(format: "%.1f", Double(Memory.peakMemory) / 1_000_000.0))")
            return
        }
        let parameters = generation.makeParameters(seed: request.seed)
        if request.stream {
            try await generateStreaming(request, language: language,
                                        parameters: parameters, voiceOverride: effectiveVoicePrompt,
                                        emit: emit, start: start)
        } else {
            try await generateWhole(request, language: language,
                                    parameters: parameters, voiceOverride: effectiveVoicePrompt,
                                    emit: emit, start: start)
        }
    }

    // MARK: Whole-sentence path (upstream)

    private func generateWhole(_ request: Request,
                               language: String,
                               parameters: GenerateParameters,
                               voiceOverride: String? = nil,
                               emit: @escaping @Sendable ([Float], Int) -> Void,
                               start: UInt64) async throws {
        guard let model = upstreamModel else {
            throw MLXBackendError.missingComponent("upstream model is not loaded")
        }
        let activeVoice = voiceOverride ?? voicePrompt
        // The pinned Qwen3TTS `sampleToken` ignores `GenerateParameters.seed` and draws
        // from MLX's implicit global PRNG; seed it immediately before each request.
        MLXRandom.seed(request.seed)
        let audio: MaterializedArray
        do {
            audio = try await model.generate(
                text: request.text,
                voice: activeVoice,
                refAudio: nil,
                refText: nil,
                language: language,
                generationParameters: parameters
            )
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXBackendError.generationFailed(id: request.id, underlying: describeError(error))
        }
        let samples = try extractMonoSamples(audio, id: request.id)
        guard !samples.isEmpty else {
            throw MLXBackendError.emptyAudio(id: request.id, stream: false)
        }
        emit(samples, sampleRate)
        mlxLog("id=\(request.id) engine=upstream stream=false lang=\(request.lang)->\(language) seed=\(request.seed) "
            + "voice=\(activeVoice) samples=\(samples.count) sampleRate=\(sampleRate) "
            + "duration_s=\(String(format: "%.3f", Double(samples.count) / Double(sampleRate))) "
            + "generate_ms=\(String(format: "%.1f", elapsedMs(since: start))) "
            + "mlx_peak_memory_mb=\(String(format: "%.1f", Double(Memory.peakMemory) / 1_000_000.0))")
    }

    // MARK: Native streaming path (upstream)

    private func generateStreaming(_ request: Request,
                                   language: String,
                                   parameters: GenerateParameters,
                                   voiceOverride: String? = nil,
                                   emit: @escaping @Sendable ([Float], Int) -> Void,
                                   start: UInt64) async throws {
        guard let model = upstreamModel else {
            throw MLXBackendError.missingComponent("upstream model is not loaded")
        }
        let activeVoice = voiceOverride ?? voicePrompt
        try Task.checkCancellation()
        // Seed before the stream's producer task starts consuming the global MLX PRNG.
        // The benchmark runs one request at a time, so no other sampler can interleave.
        MLXRandom.seed(request.seed)
        let stream = model.generateStream(
            text: request.text,
            voice: activeVoice,
            refAudio: nil,
            refText: nil,
            language: language,
            generationParameters: parameters,
            streamingInterval: streamingInterval
        )
        var tokenCount = 0
        var chunkCount = 0
        var sampleCount = 0
        var firstChunkMs: Double?
        var infoSummary = "n/a"
        do {
            for try await event in stream {
                try Task.checkCancellation()
                switch event {
                case .audio(let audio):
                    // Every `.audio` event is an incremental, already-materialized chunk
                    // (concatenate them to rebuild the waveform; do not sum cumulatively).
                    let samples = try extractMonoSamples(audio, id: request.id)
                    guard !samples.isEmpty else { continue }
                    emit(samples, sampleRate)
                    chunkCount += 1
                    sampleCount += samples.count
                    if firstChunkMs == nil {
                        firstChunkMs = elapsedMs(since: start)
                    }
                case .token:
                    tokenCount += 1
                case .info(let info):
                    infoSummary = "tokens=\(info.generationTokenCount) "
                        + "generate_s=\(String(format: "%.3f", info.generateTime)) "
                        + "tokens_per_s=\(String(format: "%.2f", info.tokensPerSecond)) "
                        + "peak_memory_gb=\(String(format: "%.3f", info.peakMemoryUsage))"
                case .progress:
                    break
                @unknown default:
                    break
                }
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXBackendError.generationFailed(id: request.id, underlying: describeError(error))
        }
        guard sampleCount > 0, chunkCount > 0 else {
            throw MLXBackendError.emptyAudio(id: request.id, stream: true)
        }
        mlxLog("id=\(request.id) stream=true lang=\(request.lang)->\(language) seed=\(request.seed) "
            + "voice=\(voicePrompt) chunks=\(chunkCount) tokens=\(tokenCount) samples=\(sampleCount) "
            + "sampleRate=\(sampleRate) first_chunk_ms=\(String(format: "%.1f", firstChunkMs ?? -1)) "
            + "duration_s=\(String(format: "%.3f", Double(sampleCount) / Double(sampleRate))) "
            + "generate_ms=\(String(format: "%.1f", elapsedMs(since: start))) info=[\(infoSummary)]")
    }

    // MARK: Helpers

    private func resolveLanguage(_ raw: String) throws -> String {
        let lang = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let mapped = languageMap[lang] else {
            throw MLXBackendError.unsupportedLanguage(
                raw,
                supportedRequestLanguages: languageMap.keys.sorted(),
                checkpointLanguages: checkpointLanguages)
        }
        guard checkpointLanguages.contains(mapped.lowercased()) else {
            throw MLXBackendError.unsupportedLanguage(
                raw,
                supportedRequestLanguages: languageMap.keys.sorted(),
                checkpointLanguages: checkpointLanguages)
        }
        return mapped
    }

    /// Natively decoded audio is mono float32 at `sampleRate`. Accept `[T]` or `[1, T]`;
    /// reject multi-channel / batched shapes instead of silently flattening them.
    private func extractMonoSamples(_ audio: MaterializedArray, id: String) throws -> [Float] {
        let shape = audio.shape
        guard !shape.isEmpty else {
            throw MLXBackendError.invalidAudioShape(id: id, shape: shape)
        }
        let leading = shape.dropLast().filter { $0 != 1 }
        guard leading.isEmpty else {
            throw MLXBackendError.invalidAudioShape(id: id, shape: shape)
        }
        let samples = audio.asArray(Float.self)
        guard samples.allSatisfy({ $0.isFinite }) else {
            throw MLXBackendError.nonFiniteAudio(id: id)
        }
        return samples
    }
}

// MARK: - Factory

public enum MLXBackendFactory {
    /// Load one model and return a ready backend. This function performs model loading
    /// only (no warmup generation); the CLI logs the elapsed load time to stderr for
    /// cold-start accounting. `generate` never loads weights.
    public static func make(_ config: [String: String]) async throws -> any SpeechBackend {
        let env = ProcessInfo.processInfo.environment
        let fm = FileManager.default

        // ---- Model identity / revision ------------------------------------------------
        let modelID = nonEmpty(config["model_id"]) ?? nonEmpty(env["MLX_TTS_MODEL_ID"])
            ?? MLXBackendInfo.defaultModelID
        let explicitRevision = nonEmpty(config["model_revision"])
        var revision = explicitRevision ?? MLXBackendInfo.defaultModelRevision

        // ---- Locate the pinned local snapshot (never download implicitly) ------------
        let hfCache = hfHubCacheDirectory()
        let defaultSnapshot = snapshotDirectory(modelID: modelID, revision: revision, hubCache: hfCache)
        let rawModelPath = nonEmpty(config["model_path"]) ?? nonEmpty(env["MLX_TTS_MODEL_PATH"])
        let sourceURL: URL
        if let rawModelPath {
            sourceURL = expandPath(rawModelPath)
        } else {
            sourceURL = defaultSnapshot
        }
        guard fm.fileExists(atPath: sourceURL.path),
              fm.fileExists(atPath: sourceURL.appendingPathComponent("config.json").path) else {
            throw MLXBackendError.modelPathNotFound(
                path: sourceURL.path,
                expected: "Pass --backend-config model_path=<local snapshot dir> or prepare the pinned snapshot at "
                    + "\(defaultSnapshot.path) (revision \(MLXBackendInfo.defaultModelRevision)). "
                    + "This backend does not download weights and does not fall back to another model.")
        }

        // Revision source: explicit config > 40-hex component after .../snapshots/ > pinned default.
        var revisionSource: String
        if let explicitRevision {
            revisionSource = "backend-config model_revision"
            _ = explicitRevision
        } else if let detected = detectSnapshotRevision(from: sourceURL.path) {
            revision = detected
            revisionSource = "detected from local snapshot path"
        } else {
            revisionSource = "pinned default constant"
        }

        // ---- Working directory --------------------------------------------------------
        // `Qwen3TTSModel.fromModelDirectory` generates tokenizer.json beside the weights.
        // Never write into the Hugging Face cache: use a symlink overlay under
        // `.local/mlxswift/models/<repo>` (or an explicit `working_dir`) instead.
        let defaultOverlay = expandPath(".local/mlxswift/models/" + modelID.replacingOccurrences(of: "/", with: "_"))
        let inHFCache = isInsideDirectory(sourceURL, hfCache)
        let explicitWorkingDir = nonEmpty(config["working_dir"]) ?? nonEmpty(env["MLX_TTS_WORKING_DIR"])
        var workingURL: URL
        if let explicitWorkingDir {
            workingURL = expandPath(explicitWorkingDir)
        } else if inHFCache {
            workingURL = defaultOverlay
        } else {
            workingURL = sourceURL
        }

        var createdOverlay = false
        if !fm.fileExists(atPath: workingURL.appendingPathComponent("config.json").path) {
            guard workingURL.standardizedFileURL.path != sourceURL.standardizedFileURL.path else {
                throw MLXBackendError.invalidModelDirectory(
                    path: workingURL.path, reason: "config.json is missing")
            }
            do {
                try prepareSymlinkOverlay(source: sourceURL, overlay: workingURL)
                createdOverlay = true
            } catch {
                throw MLXBackendError.invalidModelDirectory(
                    path: workingURL.path,
                    reason: "could not create model overlay from '\(sourceURL.path)': \(describeError(error))")
            }
        } else if workingURL.standardizedFileURL.path != sourceURL.standardizedFileURL.path,
                  workingURL.standardizedFileURL.path == defaultOverlay.standardizedFileURL.path {
            // A pre-existing default overlay may have been partially created; top it up.
            try ensureOverlayEntries(source: sourceURL, overlay: workingURL)
        }
        let isOverlay = workingURL.standardizedFileURL.path != sourceURL.standardizedFileURL.path

        // ---- Probe checkpoint files (for validation + metadata) -----------------------
        let probe = try probeCheckpoint(sourceURL)
        guard probe.ttsModelType == "custom_voice" else {
            throw MLXBackendError.invalidModelDirectory(
                path: sourceURL.path,
                reason: "checkpoint tts_model_type is '\(probe.ttsModelType)', expected 'custom_voice'")
        }
        guard probe.voiceMap.count > 0 else {
            throw MLXBackendError.invalidModelDirectory(
                path: sourceURL.path, reason: "checkpoint config has no talker_config.spk_id voices")
        }
        guard probe.languageMap.count > 0 else {
            throw MLXBackendError.invalidModelDirectory(
                path: sourceURL.path, reason: "checkpoint config has no talker_config.codec_language_id languages")
        }

        // ---- Voice: validate against checkpoint, never silently fall back ------------
        let rawVoice = nonEmpty(config["voice"]) ?? nonEmpty(env["MLX_TTS_VOICE"])
            ?? MLXBackendInfo.defaultVoice
        let parsedVoice = parseVoice(rawVoice)
        let voiceKey = parsedVoice.speaker.lowercased()
        let supportedVoices = probe.voiceMap.keys.sorted()
        guard let speakerID = probe.voiceMap[voiceKey] else {
            throw MLXBackendError.unsupportedVoice(parsedVoice.speaker, supported: supportedVoices)
        }
        let voicePrompt: String
        if let instruction = parsedVoice.instruction {
            voicePrompt = "\(parsedVoice.speaker), \(instruction)"
        } else {
            voicePrompt = parsedVoice.speaker
        }

        // ---- Generation parameters (defaults aligned with Python prescreen) ----------
        let generation = MLXGenerationSettings(
            temperature: try configFloat(config, "temperature", default: 0.9),
            topP: try configFloat(config, "top_p", default: 1.0),
            topK: try configInt(config, "top_k", default: 50),
            repetitionPenalty: try configFloat(config, "repetition_penalty", default: 1.05),
            minP: try configFloat(config, "min_p", default: 0.0),
            maxTokens: try configInt(config, "max_tokens", default: 8192)
        )
        if generation.maxTokens <= 0 { throw MLXBackendError.invalidConfiguration("max_tokens must be > 0") }
        if generation.topK < 0 { throw MLXBackendError.invalidConfiguration("top_k must be >= 0") }
        if generation.topP <= 0 || generation.topP > 1 {
            throw MLXBackendError.invalidConfiguration("top_p must be in (0, 1]")
        }
        if generation.temperature < 0 { throw MLXBackendError.invalidConfiguration("temperature must be >= 0") }
        let streamingInterval = try configDouble(config, "streaming_interval", default: MLXBackendInfo.defaultStreamingInterval)
        guard streamingInterval > 0 else {
            throw MLXBackendError.invalidConfiguration("streaming_interval must be > 0 seconds")
        }

        // ---- Engine & memory options --------------------------------------------------
        let engineName = (nonEmpty(config["engine"]) ?? "fast").lowercased()
        guard engineName == "fast" || engineName == "upstream" else {
            throw MLXBackendError.invalidConfiguration("engine='\(engineName)' must be 'fast' or 'upstream'")
        }
        let decoderDTypeRaw = (nonEmpty(config["decoder_dtype"]) ?? "bfloat16").lowercased()
        guard let decoderDType = FastDecoderDType(rawValue: decoderDTypeRaw) else {
            throw MLXBackendError.invalidConfiguration("decoder_dtype='\(decoderDTypeRaw)' must be bfloat16|float16|float32")
        }
        let enableCompile: Bool
        if let rawCompile = nonEmpty(config["compile"]) {
            switch rawCompile.lowercased() {
            case "true", "1": enableCompile = true
            case "false", "0": enableCompile = false
            default: throw MLXBackendError.invalidConfiguration("compile='\(rawCompile)' must be true|false")
            }
        } else {
            enableCompile = true
        }
        let compileTalker: Bool
        if let rawCT = nonEmpty(config["compile_talker"]) {
            switch rawCT.lowercased() {
            case "true", "1": compileTalker = true
            case "false", "0": compileTalker = false
            default: throw MLXBackendError.invalidConfiguration("compile_talker='\(rawCT)' must be true|false")
            }
        } else {
            compileTalker = enableCompile
        }
        let cacheLimitMB = try configInt(config, "cache_limit_mb", default: 256)
        if cacheLimitMB > 0 {
            Memory.cacheLimit = cacheLimitMB * 1024 * 1024
        }

        // ---- Load (factory only; no warmup generation) --------------------------------
        let loadStart = DispatchTime.now().uptimeNanoseconds
        mlxLog("loading model: engine=\(engineName) decoder_dtype=\(decoderDType.rawValue) compile=\(enableCompile) "
            + "cache_limit_mb=\(cacheLimitMB) id=\(modelID) revision=\(revision) source=\(sourceURL.path) "
            + "working_dir=\(workingURL.path) overlay=\(isOverlay) voice=\(voicePrompt) tokenizer_json_present="
            + "\(fm.fileExists(atPath: workingURL.appendingPathComponent("tokenizer.json").path))")

        var fastEngine: FastQwen3TTSEngine? = nil
        var upstreamModel: (any SpeechGenerationModel)? = nil
        let sampleRate: Int
        let defaultParamsSummary: String

        if engineName == "fast" {
            // Ensure tokenizer.json exists in overlay before FastQwen3TTSEngine loads AutoTokenizer.
            if !fm.fileExists(atPath: workingURL.appendingPathComponent("tokenizer.json").path) {
                // Delegate tokenizer.json generation once to upstream loader if absent.
                mlxLog("tokenizer.json absent in working_dir; generating via upstream loader once")
                _ = try await TTS.loadModel(modelRepo: workingURL.path)
            }
            let configData = try Data(contentsOf: workingURL.appendingPathComponent("config.json"))
            let fastConfig = try JSONDecoder().decode(FastQwen3ModelConfig.self, from: configData)
            let loadedFast: FastQwen3TTSEngine
            do {
                loadedFast = try await FastQwen3TTSEngine.load(
                    from: workingURL,
                    modelConfig: fastConfig,
                    decoderDType: decoderDType,
                    enableCompile: enableCompile,
                    compileTalker: compileTalker
                )
            } catch {
                throw MLXBackendError.modelLoadFailed(path: workingURL.path, underlying: describeError(error))
            }
            // Prebuild prefix KV caches for zh-CN and en-US for the selected voice.
            for (_, langName) in MLXSpeechBackend.requestLanguageMap {
                if probe.languageMap[langName.lowercased()] != nil {
                    _ = loadedFast.buildPrefixCache(
                        speaker: parsedVoice.speaker,
                        language: langName,
                        instruction: parsedVoice.instruction
                    )
                }
            }
            sampleRate = loadedFast.sampleRate
            fastEngine = loadedFast
            defaultParamsSummary = "engine=fast"
        } else {
            let model: any SpeechGenerationModel
            do {
                model = try await TTS.loadModel(modelRepo: workingURL.path)
            } catch {
                throw MLXBackendError.modelLoadFailed(path: workingURL.path, underlying: describeError(error))
            }
            sampleRate = model.sampleRate
            let defaultParams = model.defaultGenerationParameters
            defaultParamsSummary = "maxTokens=\(defaultParams.maxTokens.map(String.init) ?? "nil"),temperature=\(fmtFloat(defaultParams.temperature)),topP=\(fmtFloat(defaultParams.topP)),topK=\(defaultParams.topK),repetitionPenalty=\(fmtFloat(defaultParams.repetitionPenalty ?? 0)),minP=\(fmtFloat(defaultParams.minP))"
            upstreamModel = model
        }
        let loadSeconds = Double(DispatchTime.now().uptimeNanoseconds &- loadStart) / 1_000_000_000.0
        if sampleRate <= 0 {
            throw MLXBackendError.modelLoadFailed(path: workingURL.path,
                                                  underlying: "model reported invalid sampleRate \(sampleRate)")
        }
        if let configRate = probe.configSampleRate, configRate != sampleRate {
            throw MLXBackendError.sampleRateMismatch(expected: configRate, actual: sampleRate)
        }

        // ---- Metadata (frozen and written to config-*.json before the first request) ---
        var meta: [String: String] = [:]
        meta["backend"] = MLXBackendInfo.backendName
        meta["engine"] = engineName
        meta["decoder_dtype"] = engineName == "fast" ? decoderDType.rawValue : "float32"
        meta["compile_enabled"] = engineName == "fast" ? (enableCompile ? "true" : "false") : "swiGLU-only"
        meta["fast_talker_compiled"] = engineName == "fast" ? (compileTalker ? "true" : "false") : "false"
        meta["cache_limit_mb"] = String(cacheLimitMB)
        meta["prefix_cache_count"] = fastEngine.map { String($0.prefixCacheCount) } ?? "0"
        meta["runtime"] = "swift-mlx-native (no Python process, no external inference server)"
        let defaultDeviceType = Device.defaultDevice().deviceType.rawValue
        meta["mlx_default_device"] = defaultDeviceType
        meta["mlx_default_device_note"] = "Device.defaultDevice().deviceType observed in-process before generation; default GPU stream on macOS unless overridden"
        meta["implementation"] = engineName == "fast"
            ? "Backends/MLX/FastQwen3{Talker,SpeechDecoder,Config}.swift (decoder-only bf16 NLC native Conv1d + compiled 15-step CodePredictor + prefix KV cache + asyncEval)"
            : "Backends/MLX/BackendMLX.swift (MLXAudioTTS.TTS.loadModel + Qwen3TTS generate/generateStream)"
        meta["model_id"] = modelID
        meta["model_revision"] = revision
        meta["model_revision_source"] = revisionSource
        meta["model_path"] = workingURL.path
        meta["source_model_dir"] = sourceURL.path
        meta["model_overlay"] = isOverlay ? "true" : "false"
        meta["model_overlay_created_this_load"] = createdOverlay ? "true" : "false"
        meta["model_overlay_note"] = "symlink overlay; Qwen3TTS fromModelDirectory writes tokenizer.json beside the weights, so the HF cache snapshot is never mutated"
        meta["model_license"] = "upstream weights: apache-2.0 per snapshot model card; mlx-audio-swift: MIT"
        meta["quantization"] = probe.quantizationDescription
        meta["quantization_bits"] = probe.quantizationBits.map(String.init) ?? "unknown"
        meta["quantization_group_size"] = probe.quantizationGroupSize.map(String.init) ?? "unknown"
        meta["tts_model_type"] = probe.ttsModelType
        meta["tts_model_size"] = probe.ttsModelSize
        meta["voice"] = parsedVoice.speaker
        meta["voice_prompt"] = voicePrompt
        meta["voice_speaker_id"] = String(speakerID)
        meta["voice_instruction"] = parsedVoice.instruction ?? ""
        meta["voices_supported"] = supportedVoices.joined(separator: ",")
        meta["voice_validation"] = "validated against checkpoint talker_config.spk_id; unsupported voice throws at factory, no fallback"
        meta["sample_rate"] = String(sampleRate)
        meta["expected_sample_rate"] = String(MLXBackendInfo.expectedSampleRate)
        meta["sample_rate_verified"] = (sampleRate == MLXBackendInfo.expectedSampleRate) ? "true" : "false"
        meta["channels"] = "1"
        meta["audio_format"] = "float32 mono PCM via emit([Float], sampleRate); harness writes WAV"
        meta["streaming"] = "native-generateStream (Qwen3TTS generateStream -> AsyncThrowingStream<AudioGeneration>)"
        meta["streaming_interval_seconds"] = String(format: "%.3f", streamingInterval)
        meta["streaming_chunk_tokens"] = String(max(1, Int(streamingInterval * 12.5)))
        meta["streaming_chunk_note"] = "upstream Qwen3TTS computes streamingChunkSize = max(1, Int(streamingInterval * 12.5)) codec tokens; 12.5 tokens/s and 1920 samples/token at 24 kHz give ≈0.08 s per token before decode padding"
        meta["streaming_event_semantics"] = "case .audio(MaterializedArray) yields incremental, already-materialized mono chunks (concatenate, not cumulative); .token/.info are diagnostics and emit no audio"
        meta["streaming_policy"] = "Request.stream=false: one emit of the full generated waveform after completion. Request.stream=true: one emit per non-empty native .audio chunk as it arrives"
        meta["empty_chunk_policy"] = "empty chunks are dropped and not emitted"
        meta["language"] = "request.lang -> checkpoint language: zh-CN->Chinese, en-US->English (passed verbatim to TTS)"
        meta["language_source"] = "Request.lang from corpus; no auto detection, no fallback"
        meta["language_validation"] = "unmapped Request.lang or language absent from checkpoint codec_language_id throws at generate, no fallback"
        meta["languages_supported_by_checkpoint"] = probe.languageMap.keys.sorted().joined(separator: ",")
        meta["generation_parameters"] = generation.summary
        meta["generation_temperature"] = fmtFloat(generation.temperature)
        meta["generation_top_p"] = fmtFloat(generation.topP)
        meta["generation_top_k"] = String(generation.topK)
        meta["generation_repetition_penalty"] = fmtFloat(generation.repetitionPenalty)
        meta["generation_min_p"] = fmtFloat(generation.minP)
        meta["generation_max_tokens"] = String(generation.maxTokens)
        meta["generation_max_tokens_note"] = "requested maxTokens=\(generation.maxTokens); pinned Qwen3TTS Swift caps the effective loop at min(maxTokens, max(75, 6 * prompt_token_count)) internally"
        meta["model_default_generation_parameters"] = defaultParamsSummary
        meta["generation_parameters_explicit"] = "true (all sampling values are passed explicitly; model defaults are recorded for reference only)"
        meta["generation_config_from_checkpoint"] = probe.checkpointGenerationConfig.keys.sorted().map { "\($0)=\(probe.checkpointGenerationConfig[$0] ?? "")" }.joined(separator: ",")
        meta["seed_mechanism"] = "MLXRandom.seed(request.seed) called immediately before each request; GenerateParameters.seed is also set, but pinned Qwen3TTS sampleToken draws from the implicit global MLX PRNG and ignores that field"
        meta["seed_reset_per_request"] = "true (each Request.seed resets the global MLX PRNG; requests run serially)"
        meta["seed_note"] = "only one request runs at a time; do not run concurrent generate() calls against one backend instance"
        meta["seed_harness_note"] = "Request.seed comes from VoiceBench.StableSeed (fixed group -> SHA256 digest of 'corpus-v1|sampleID'); Python prescreen used 20261225+row instead. Seeds are harness-defined and are not expected to reproduce Python outputs."
        meta["instruct"] = parsedVoice.instruction == nil ? "none (CustomVoice voice prompt only)" : "passed as CustomVoice instruction"
        meta["warmup_in_backend"] = "none (factory only loads; warmup/formal phases are controlled by the caller)"
        meta["load_seconds"] = String(format: "%.3f", loadSeconds)
        meta["load_is_excluded_from_generate_timing"] = "true (Benchmark.execute starts per-sentence clock after factory returns)"
        meta["model_config_sha256"] = probe.configSHA256
        meta["model_generation_config_sha256"] = probe.generationConfigSHA256 ?? "absent"
        meta["model_speech_tokenizer_config_sha256"] = probe.speechTokenizerConfigSHA256 ?? "absent"
        meta["package"] = "mlx-audio-swift"
        meta["package_repository"] = MLXBackendInfo.mlxAudioSwiftRepository
        meta["package_revision"] = MLXBackendInfo.mlxAudioSwiftRevision
        meta["package_note"] = "pinned git revision from root Package.swift; no release tag is declared in the manifest"
        meta["mlx_swift_version"] = MLXBackendInfo.mlxSwiftVersion
        meta["mlx_swift_revision"] = MLXBackendInfo.mlxSwiftRevision
        meta["mlx_core_version"] = "MLX C++ 0.32.0 (MLX_VERSION build flag compiled by mlx-swift 0.33.1 Cmlx target)"
        meta["toolchain"] = MLXBackendInfo.toolchain
        meta["os"] = ProcessInfo.processInfo.operatingSystemVersionString
        meta["host_arch"] = "arm64 (native)"
        meta["not_verified"] = "ANE/Metal per-op attribution not traced; MLX default device observed above. MLX allocator peak is logged to stderr per request, not stored in RunRecord."
        meta["prescreen_parity"] = "Swift sampling/decoding implementation differs from Python mlx-audio 0.6.13; same checkpoint and parameter values but not expected to be bit-identical"

        mlxLog("loaded model in \(String(format: "%.3f", loadSeconds))s: backend=\(MLXBackendInfo.backendName) "
            + "model=\(modelID)@\(revision) source=\(sourceURL.path) sampleRate=\(sampleRate) "
            + "voice=\(parsedVoice.speaker)(spkId=\(speakerID)) languages=\(probe.languageMap.keys.sorted().joined(separator: ","))")
        mlxLog("generation parameters: \(generation.summary) streaming_interval=\(String(format: "%.3f", streamingInterval))s chunk_tokens=\(max(1, Int(streamingInterval * 12.5)))")

        return MLXSpeechBackend(
            fastEngine: fastEngine,
            upstreamModel: upstreamModel,
            sampleRate: sampleRate,
            voicePrompt: voicePrompt,
            speakerName: parsedVoice.speaker,
            instructionText: parsedVoice.instruction,
            generation: generation,
            streamingInterval: streamingInterval,
            checkpointLanguages: probe.languageMap.keys.sorted(),
            modelID: modelID,
            metadata: meta
        )
    }
}

// MARK: - Paths, overlay, probing, parsing helpers

private let mlxLogLock = NSLock()

private func mlxLog(_ message: String) {
    let line = "[mlx-swift] \(message)\n"
    guard let data = line.data(using: .utf8) else { return }
    mlxLogLock.lock()
    defer { mlxLogLock.unlock() }
    FileHandle.standardError.write(data)
}

private func elapsedMs(since start: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
}

private func fmtFloat(_ value: Float) -> String {
    // Avoid "1.0" becoming "1" or scientific notation drifting; stable short decimal form.
    if value == value.rounded() && abs(value) < 1e9 {
        return String(format: "%.1f", value)
    }
    return String(format: "%.4g", value)
}

private func nonEmpty(_ value: String?) -> String? {
    guard let value else { return nil }
    let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
    return trimmed.isEmpty ? nil : trimmed
}

private func describeError(_ error: Error) -> String {
    let debug = String(describing: error)
    let localized = error.localizedDescription
    return debug == localized ? debug : "\(debug) [\(localized)]"
}

private func expandPath(_ raw: String) -> URL {
    let expanded = (raw as NSString).expandingTildeInPath
    if expanded.hasPrefix("/") {
        return URL(fileURLWithPath: expanded, isDirectory: true).standardizedFileURL
    }
    return URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        .appendingPathComponent(expanded, isDirectory: true)
        .standardizedFileURL
}

private func hfHubCacheDirectory() -> URL {
    let env = ProcessInfo.processInfo.environment
    if let p = nonEmpty(env["HF_HUB_CACHE"]) { return expandPath(p) }
    if let p = nonEmpty(env["HUGGINGFACE_HUB_CACHE"]) { return expandPath(p) }
    if let home = nonEmpty(env["HF_HOME"]) { return expandPath(home).appendingPathComponent("hub", isDirectory: true) }
    return URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        .appendingPathComponent(".cache/huggingface/hub", isDirectory: true)
}

private func snapshotDirectory(modelID: String, revision: String, hubCache: URL) -> URL {
    let repoDir = "models--" + modelID.replacingOccurrences(of: "/", with: "--")
    return hubCache.appendingPathComponent(repoDir, isDirectory: true)
        .appendingPathComponent("snapshots", isDirectory: true)
        .appendingPathComponent(revision, isDirectory: true)
}

private func isInsideDirectory(_ url: URL, _ directory: URL) -> Bool {
    let path = url.standardizedFileURL.path
    let root = directory.standardizedFileURL.path
    return path == root || path.hasPrefix(root.hasSuffix("/") ? root : root + "/")
}

private func detectSnapshotRevision(from path: String) -> String? {
    let parts = path.split(separator: "/").map(String.init)
    guard let index = parts.lastIndex(of: "snapshots"), index + 1 < parts.count else { return nil }
    let candidate = parts[index + 1]
    let isHex = candidate.count == 40 && candidate.allSatisfy { $0.isHexDigit }
    return isHex ? candidate : nil
}

/// Create `overlay` (if needed) and symlink every entry of `source` into it.
/// `tokenizer.json` is intentionally absent for a fresh HF snapshot so the upstream
/// loader generates it inside the overlay, leaving the HF cache untouched.
private func prepareSymlinkOverlay(source: URL, overlay: URL) throws {
    let fm = FileManager.default
    try fm.createDirectory(at: overlay, withIntermediateDirectories: true)
    try ensureOverlayEntries(source: source, overlay: overlay)
}

private func ensureOverlayEntries(source: URL, overlay: URL) throws {
    let fm = FileManager.default
    try fm.createDirectory(at: overlay, withIntermediateDirectories: true)
    let entries: [URL]
    do {
        entries = try fm.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
    } catch {
        throw MLXBackendError.invalidModelDirectory(
            path: source.path, reason: "cannot list model directory: \(describeError(error))")
    }
    for entry in entries {
        let dest = overlay.appendingPathComponent(entry.lastPathComponent)
        if fm.fileExists(atPath: dest.path) { continue }
        // fileExists is false for a dangling symlink; clear it before recreating.
        if (try? fm.destinationOfSymbolicLink(atPath: dest.path)) != nil {
            try? fm.removeItem(at: dest)
        }
        var isDirectory: ObjCBool = false
        if fm.fileExists(atPath: entry.path, isDirectory: &isDirectory), isDirectory.boolValue {
            // Mirror directories as real directories with symlinked files. A symlink to
            // the whole `speech_tokenizer` directory makes Foundation's directory
            // enumeration fail with ENOTDIR in the upstream loader.
            try fm.createDirectory(at: dest, withIntermediateDirectories: true)
            for child in try fm.contentsOfDirectory(at: entry, includingPropertiesForKeys: nil) {
                let childDest = dest.appendingPathComponent(child.lastPathComponent)
                if fm.fileExists(atPath: childDest.path) { continue }
                if (try? fm.destinationOfSymbolicLink(atPath: childDest.path)) != nil {
                    try? fm.removeItem(at: childDest)
                }
                try fm.createSymbolicLink(at: childDest, withDestinationURL: child)
            }
        } else {
            try fm.createSymbolicLink(at: dest, withDestinationURL: entry)
        }
    }
}

private func configInt(_ config: [String: String], _ key: String, default defaultValue: Int) throws -> Int {
    guard let raw = nonEmpty(config[key]) else { return defaultValue }
    guard let value = Int(raw) else {
        throw MLXBackendError.invalidConfiguration("\(key)='\(raw)' is not an integer")
    }
    return value
}

private func configDouble(_ config: [String: String], _ key: String, default defaultValue: Double) throws -> Double {
    guard let raw = nonEmpty(config[key]) else { return defaultValue }
    guard let value = Double(raw), value.isFinite else {
        throw MLXBackendError.invalidConfiguration("\(key)='\(raw)' is not a finite number")
    }
    return value
}

private func configFloat(_ config: [String: String], _ key: String, default defaultValue: Float) throws -> Float {
    guard let raw = nonEmpty(config[key]) else { return defaultValue }
    guard let value = Float(raw), value.isFinite else {
        throw MLXBackendError.invalidConfiguration("\(key)='\(raw)' is not a finite number")
    }
    return value
}

private struct ParsedVoice {
    let speaker: String
    let instruction: String?
}

/// CustomVoice accepts `voice` as `"Speaker"` or `"Speaker, instruction"`; the speaker
/// part is validated against the checkpoint's `spk_id` table by the factory.
private func parseVoice(_ raw: String) -> ParsedVoice {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    if let comma = trimmed.firstIndex(of: ",") {
        let speaker = String(trimmed[..<comma]).trimmingCharacters(in: .whitespacesAndNewlines)
        let instruction = String(trimmed[trimmed.index(after: comma)...])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !speaker.isEmpty {
            return ParsedVoice(speaker: speaker, instruction: instruction.isEmpty ? nil : instruction)
        }
    }
    return ParsedVoice(speaker: trimmed, instruction: nil)
}

private func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func integerValue(_ any: Any?) -> Int? {
    if let number = any as? NSNumber { return number.intValue }
    if let dict = any as? [String: Any] {
        for key in ["intValue", "int_value", "value", "id"] {
            if let number = dict[key] as? NSNumber { return number.intValue }
        }
    }
    return nil
}

private func probeCheckpoint(_ directory: URL) throws -> CheckpointProbe {
    let configURL = directory.appendingPathComponent("config.json")
    guard let configData = try? Data(contentsOf: configURL) else {
        throw MLXBackendError.invalidModelDirectory(path: directory.path, reason: "cannot read config.json")
    }
    guard let root = try? JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
        throw MLXBackendError.invalidModelDirectory(path: directory.path, reason: "config.json is not a JSON object")
    }
    let talker = (root["talker_config"] as? [String: Any])
        ?? (root["talkerConfig"] as? [String: Any]) ?? [:]

    var voiceMap: [String: Int] = [:]
    if let rawVoices = talker["spk_id"] as? [String: Any] {
        for (key, value) in rawVoices {
            if let id = integerValue(value) { voiceMap[key.lowercased()] = id }
        }
    }
    var languageMap: [String: Int] = [:]
    if let rawLanguages = talker["codec_language_id"] as? [String: Any] {
        for (key, value) in rawLanguages {
            if let id = integerValue(value) { languageMap[key.lowercased()] = id }
        }
    }

    let quantAny = (root["quantization_config"] as? [String: Any])
        ?? (root["quantization"] as? [String: Any])
    var quantBits: Int?
    var quantGroup: Int?
    var quantMode: String?
    if let quant = quantAny {
        quantBits = integerValue(quant["bits"])
        quantGroup = integerValue(quant["group_size"])
        quantMode = quant["mode"] as? String
    }
    let quantization: String
    if let bits = quantBits {
        let mode = quantMode ?? "affine"
        let group = quantGroup.map { ", group_size=\($0)" } ?? ""
        quantization = "\(bits)bit \(mode) (bits=\(bits)\(group), mode=\(mode))"
    } else {
        quantization = "none/unquantized in config.json (unknown)"
    }

    var generationConfig: [String: String] = [:]
    let generationURL = directory.appendingPathComponent("generation_config.json")
    var generationSHA: String?
    if let data = try? Data(contentsOf: generationURL) {
        generationSHA = sha256Hex(data)
        if let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            for (key, value) in object {
                if let number = value as? NSNumber { generationConfig[key] = number.stringValue }
                else if let string = value as? String { generationConfig[key] = string }
            }
        }
    }

    let tokenizerConfigURL = directory.appendingPathComponent("speech_tokenizer/config.json")
    let speechTokenizerSHA = (try? Data(contentsOf: tokenizerConfigURL)).map { sha256Hex($0) }

    return CheckpointProbe(
        configSHA256: sha256Hex(configData),
        generationConfigSHA256: generationSHA,
        ttsModelType: (root["tts_model_type"] as? String) ?? "unknown",
        ttsModelSize: (root["tts_model_size"] as? String) ?? "unknown",
        quantizationDescription: quantization,
        quantizationBits: quantBits,
        quantizationGroupSize: quantGroup,
        voiceMap: voiceMap,
        languageMap: languageMap,
        configSampleRate: integerValue(root["sample_rate"]),
        checkpointGenerationConfig: generationConfig,
        speechTokenizerConfigSHA256: speechTokenizerSHA
    )
}
