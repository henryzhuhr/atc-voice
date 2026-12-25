import CoreML
import CryptoKit
import Darwin
import Foundation
import TTSKit
import VoiceBench

// MARK: - Public factory

/// Entry point used by `voice-bench-coreml` and by `Benchmark.execute(CoreMLBackendFactory.make, config:)`.
public enum CoreMLBackendFactory {
    public static let backendName = CoreMLBackendConstants.backendName

    /// Loads the local TTSKit weights (validated against the download markers / revision) and
    /// returns a ready `SpeechBackend`. Never downloads: model preparation is a separate step
    /// (`--download-only`) so transfer time cannot leak into benchmark timings.
    public static func make(_ rawConfig: [String: String]) async throws -> any SpeechBackend {
        let initStartUptime = DispatchTime.now().uptimeNanoseconds
        let initStartedAt = Date()
        let config = try CoreMLBackendConfiguration(rawConfig)
        try CoreMLRequestValidation.validateVoice(config.voice)

        logToStderr("[coreml] config: model=\(config.modelKey) voice=\(config.voice) compute=\(config.compute.rawValue) " +
                    "embedder=\(config.embedderCompute.rawValue) code_decoder=\(config.codeDecoderCompute.rawValue) " +
                    "multi_code_decoder=\(config.multiCodeDecoderCompute.rawValue) speech_decoder=\(config.speechDecoderCompute.rawValue) " +
                    "speech_decoder_mode=\(config.speechDecoderMode.rawValue) multi_code_decoder_mode=\(config.multiCodeDecoderMode.rawValue) " +
                    "prompt_cache=\(config.promptCachePolicy.rawValue) prewarm=\(config.prewarm)")

        // 1. Resolve and verify the local cache. No network here.
        let cacheStart = DispatchTime.now().uptimeNanoseconds
        let (modelFolder, tokenizerFolder) = try CoreMLModelStore.resolveLocalCache(for: config)
        let cacheResolveSeconds = elapsedSeconds(since: cacheStart)
        logToStderr("[coreml] local cache verified in \(formatSeconds(cacheResolveSeconds))s: model=\(modelFolder.path) tokenizer=\(tokenizerFolder.path)")

        // 2. Build TTSKit with explicit local folders and compute settings.
        let ttsConfig = TTSKitConfig(
            model: config.model,
            modelFolder: modelFolder,
            downloadBase: config.downloadBaseURL,
            modelRepo: CoreMLBackendConstants.modelRepo,
            tokenizerFolder: tokenizerFolder,
            modelEndpoint: "https://huggingface.co",
            speechDecoderMode: config.speechDecoderMode.ttsKitMode,
            multiCodeDecoderMode: config.multiCodeDecoderMode.ttsKitMode,
            computeOptions: config.computeOptions,
            verbose: config.verbose,
            logLevel: .debug,
            downloadRevision: config.downloadRevision,
            download: false,
            prewarm: nil,
            load: false,
            seed: nil
        )
        let tts: RequestSeededTTSKit
        do {
            tts = try await RequestSeededTTSKit(ttsConfig)
        } catch {
            throw CoreMLBackendError.generationFailed("TTSKit init failed: \(error)")
        }
        if config.verbose {
            tts.loggingCallback { message in logToStderr("[ttskit] \(message)") }
        }

        // 3. Optional prewarm (compile sequentially then discard weights), then load.
        var prewarmSeconds: Double?
        if config.prewarm {
            logToStderr("[coreml] prewarming 6 CoreML models sequentially ...")
            let start = DispatchTime.now().uptimeNanoseconds
            do {
                try await tts.prewarmModels()
            } catch {
                throw CoreMLBackendError.generationFailed("TTSKit prewarmModels failed: \(error)")
            }
            prewarmSeconds = elapsedSeconds(since: start)
            logToStderr("[coreml] prewarm finished in \(formatSeconds(prewarmSeconds!))s")
        }
        logToStderr("[coreml] loading 6 CoreML models + tokenizer ...")
        let loadStart = DispatchTime.now().uptimeNanoseconds
        do {
            try await tts.loadModels()
        } catch {
            throw CoreMLBackendError.generationFailed("TTSKit loadModels failed: \(error)")
        }
        let loadSeconds = elapsedSeconds(since: loadStart)
        let modelLoadSeconds = tts.modelLoadTime
        let tokenizerLoadSeconds = tts.tokenizerLoadTime
        let sampleRate = tts.sampleRate
        logToStderr("[coreml] loaded in \(formatSeconds(loadSeconds))s (TTSKit modelLoad=\(formatSeconds(modelLoadSeconds))s tokenizer=\(formatSeconds(tokenizerLoadSeconds))s) sample_rate=\(sampleRate)")

        // 4. Optional prebuilt prompt caches (one per language) for deterministic warm timings.
        var promptCaches: [String: TTSPromptCache] = [:]
        var promptCacheBuildSeconds: Double?
        if config.promptCachePolicy == .multi {
            let start = DispatchTime.now().uptimeNanoseconds
            for (requestLang, ttsLang) in CoreMLBackendConfiguration.languageMap {
                do {
                    let cache = try await tts.buildPromptCache(voice: config.voice, language: ttsLang)
                    promptCaches[requestLang] = cache
                } catch {
                    throw CoreMLBackendError.generationFailed(
                        "TTSKit buildPromptCache(voice=\(config.voice), language=\(ttsLang)) failed: \(error)")
                }
            }
            promptCacheBuildSeconds = elapsedSeconds(since: start)
            logToStderr("[coreml] prompt caches built in \(formatSeconds(promptCacheBuildSeconds!))s for \(promptCaches.keys.sorted().joined(separator: ","))")
        }

        let readyUptime = DispatchTime.now().uptimeNanoseconds
        let readyAt = Date()
        let metadata = buildMetadata(
            config: config,
            tts: tts,
            modelFolder: modelFolder,
            tokenizerFolder: tokenizerFolder,
            sampleRate: sampleRate,
            initStartUptime: initStartUptime,
            initStartedAt: initStartedAt,
            readyUptime: readyUptime,
            readyAt: readyAt,
            cacheResolveSeconds: cacheResolveSeconds,
            prewarmSeconds: prewarmSeconds,
            loadSeconds: loadSeconds,
            promptCacheBuildSeconds: promptCacheBuildSeconds,
            promptCacheBuiltLanguages: promptCaches.keys.sorted()
        )
        logToStderr(String(format: "[coreml] backend ready in %.3fs (process age %.3fs)",
                           elapsedSeconds(since: initStartUptime), processAgeSeconds() ?? -1))

        return CoreMLSpeechBackend(config: config, tts: tts, metadata: metadata, promptCaches: promptCaches)
    }

    /// Explicit, un-timed model preparation used by `--download-only`.
    @discardableResult
    public static func download(
        _ rawConfig: [String: String],
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> CoreMLDownloadReport {
        let config = try CoreMLBackendConfiguration(rawConfig)
        return try await CoreMLModelStore.install(config, progress: progress)
    }
}

// MARK: - Backend

/// `SpeechBackend` backed by TTSKit (Core ML, Qwen3-TTS custom voice).
///
/// `generate` emits contiguous mono Float32 PCM at TTSKit's native sample rate (24000 Hz):
/// - `Request.stream == false`: waits for the complete generation and emits `SpeechResult.audio` once.
/// - `Request.stream == true`: forwards each `SpeechProgress.audio` delta as soon as TTSKit's
///   `SpeechStreamWriter` flushes it. `SpeechProgress.audio` is the newly decoded buffer only
///   (it is appended to `collectedAudio` internally), so emitting it directly is incremental,
///   not cumulative. Sample count and a SHA-256 over the float bit patterns are compared with
///   the returned `SpeechResult` to prove no duplication/omission.
public final class CoreMLSpeechBackend: SpeechBackend, @unchecked Sendable {
    public let metadata: [String: String]
    private let config: CoreMLBackendConfiguration
    private let tts: RequestSeededTTSKit
    private var promptCaches: [String: TTSPromptCache]
    private let mutex = AsyncMutex()

    init(config: CoreMLBackendConfiguration, tts: RequestSeededTTSKit, metadata: [String: String],
         promptCaches: [String: TTSPromptCache]) {
        self.config = config
        self.tts = tts
        self.metadata = metadata
        self.promptCaches = promptCaches
    }

    public func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void) async throws {
        try CoreMLRequestValidation.validate(request, voice: config.voice)
        let ttsLanguage = try CoreMLRequestValidation.ttsKitLanguage(for: request.lang)
        let voice = config.voice
        let options = config.generationOptions
        let effectiveSeed = config.effectiveSeed(for: request)
        let sampleRate = tts.sampleRate
        let policy = config.promptCachePolicy

        try await mutex.withLock {
            tts.setRequestSeed(effectiveSeed)
            defer { tts.setRequestSeed(nil) }

            // Select the TTSKit prompt cache for this request.
            switch policy {
            case .multi:
                if let cached = promptCaches[request.lang],
                   cached.matches(voice: voice, language: ttsLanguage, instruction: nil) {
                    tts.promptCache = cached
                } else {
                    tts.promptCache = nil
                }
            case .single:
                break // upstream TTSKit single-slot behaviour
            case .off:
                tts.promptCache = nil // force full prefill for this request
            }

            if request.stream {
                let verifyDigest = config.verifyStreamDigest
                let digest: StreamedSampleDigest? = verifyDigest ? StreamedSampleDigest() : nil
                let counter = SampleCounter()
                let result: SpeechResult
                do {
                    result = try await tts.generate(
                        text: request.text,
                        voice: voice,
                        language: ttsLanguage,
                        options: options,
                        callback: { progress in
                            let chunk = progress.audio
                            guard !chunk.isEmpty else { return nil }
                            counter.add(chunk.count)
                            digest?.append(chunk)
                            emit(chunk, sampleRate)
                            return nil
                        }
                    )
                } catch {
                    throw CoreMLBackendError.generationFailed(
                        "TTSKit.generate(stream=true) failed for \(request.id): \(error)")
                }
                try validateResult(result, request: request, expectedSampleRate: sampleRate)
                let emittedCount = counter.count
                if let digest {
                    let streamed = digest.snapshot()
                    guard streamed.count == result.audio.count, streamed.sha256 == sampleDigest(result.audio) else {
                        throw CoreMLBackendError.protocolViolation(
                            "streamed audio does not match SpeechResult.audio for \(request.id): emitted \(streamed.count) samples (\(streamed.sha256.prefix(12))…) vs result \(result.audio.count) samples (\(sampleDigest(result.audio).prefix(12))…)")
                    }
                } else if emittedCount != result.audio.count {
                    throw CoreMLBackendError.protocolViolation(
                        "streamed sample count mismatch for \(request.id): emitted \(emittedCount) samples vs result \(result.audio.count) samples")
                }
                storePromptCacheIfNeeded(requestLanguage: request.lang, ttsLanguage: ttsLanguage, voice: voice, policy: policy)
            } else {
                let result: SpeechResult
                do {
                    result = try await tts.generate(
                        text: request.text,
                        voice: voice,
                        language: ttsLanguage,
                        options: options,
                        callback: nil
                    )
                } catch {
                    throw CoreMLBackendError.generationFailed(
                        "TTSKit.generate(stream=false) failed for \(request.id): \(error)")
                }
                try validateResult(result, request: request, expectedSampleRate: sampleRate)
                storePromptCacheIfNeeded(requestLanguage: request.lang, ttsLanguage: ttsLanguage, voice: voice, policy: policy)
                if !result.audio.isEmpty {
                    emit(result.audio, result.sampleRate)
                }
                // An empty result is not emitted as a fake success: Benchmark marks it `empty`.
            }
        }
    }

    private func storePromptCacheIfNeeded(requestLanguage: String, ttsLanguage: String, voice: String,
                                          policy: CoreMLPromptCachePolicy) {
        guard policy == .multi,
              let cache = tts.promptCache,
              cache.matches(voice: voice, language: ttsLanguage, instruction: nil) else { return }
        promptCaches[requestLanguage] = cache
    }

    private func validateResult(_ result: SpeechResult, request: Request, expectedSampleRate: Int) throws {
        let expected = "\(expectedSampleRate)"
        guard result.sampleRate == expectedSampleRate else {
            throw CoreMLBackendError.protocolViolation(
                "TTSKit returned sampleRate=\(result.sampleRate) for \(request.id), expected \(expected) (native Qwen3-TTS rate)")
        }
        if result.audio.isEmpty {
            logToStderr("[coreml] WARNING: TTSKit returned empty audio for \(request.id); harness will record status=empty")
        }
    }
}

// MARK: - Sample counter & digest

/// Lightweight O(1) sample counter used on the streaming path by default so hot-path
/// benchmarking does not pay double SHA-256 hashing over all Float samples.
private final class SampleCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var total = 0

    func add(_ n: Int) {
        lock.lock()
        total += n
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return total
    }
}

/// SHA-256 over Float32 little-endian bit patterns + sample count. Used to prove that the
/// streaming callback chunks are exactly the concatenation of `SpeechResult.audio` when
/// `verify_stream_digest=true`.
private final class StreamedSampleDigest: @unchecked Sendable {
    private let lock = NSLock()
    private var hasher = SHA256()
    private var sampleCount = 0

    func append(_ samples: [Float]) {
        lock.lock()
        defer { lock.unlock() }
        sampleCount += samples.count
        for sample in samples {
            var bits = sample.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { hasher.update(bufferPointer: $0) }
        }
    }

    func snapshot() -> (count: Int, sha256: String) {
        lock.lock()
        defer { lock.unlock() }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return (sampleCount, digest)
    }
}

private func sampleDigest(_ samples: [Float]) -> String {
    var hasher = SHA256()
    for sample in samples {
        var bits = sample.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { hasher.update(bufferPointer: $0) }
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

// MARK: - Metadata

private func buildMetadata(
    config: CoreMLBackendConfiguration,
    tts: RequestSeededTTSKit,
    modelFolder: URL,
    tokenizerFolder: URL,
    sampleRate: Int,
    initStartUptime: UInt64,
    initStartedAt: Date,
    readyUptime: UInt64,
    readyAt: Date,
    cacheResolveSeconds: Double,
    prewarmSeconds: Double?,
    loadSeconds: Double,
    promptCacheBuildSeconds: Double?,
    promptCacheBuiltLanguages: [String]
) -> [String: String] {
    let iso = ISO8601DateFormatter()
    var meta: [String: String] = [:]
    meta["backend"] = CoreMLBackendConstants.backendIdentifier
    meta["backend_adapter"] = "BackendCoreML"
    meta["adapter_version"] = CoreMLBackendConstants.adapterVersion
    meta["backend_name"] = CoreMLBackendConstants.backendName

    // Model provenance.
    meta["model_id"] = config.modelID
    meta["model_repo"] = CoreMLBackendConstants.modelRepo
    meta["model_revision"] = config.downloadRevision
    meta["model_variant"] = config.modelKey
    meta["model_family"] = "qwen3-tts"
    meta["model_version_dir"] = config.modelVersionDir
    meta["model_folder"] = modelFolder.path
    meta["download_base"] = config.downloadBase
    meta["download_revision"] = config.downloadRevision
    meta["download_marker"] = CoreMLModelStore.markerURL(for: config).path
    meta["component_variants"] = config.componentVariants.map { "\($0.component)=\($0.variant)" }.joined(separator: ",")
    meta["tokenizer_repo"] = CoreMLBackendConstants.tokenizerRepo
    meta["tokenizer_revision"] = config.tokenizerRevision
    meta["tokenizer_folder"] = tokenizerFolder.path
    meta["tokenizer_load"] = "local tokenizerFolder (no network)"

    // Voice & audio format.
    meta["voice"] = config.voice
    meta["voice_native_language"] = Qwen3Speaker(rawValue: config.voice)?.nativeLanguage ?? "unknown"
    meta["language_map"] = "zh-CN->chinese,en-US->english"
    meta["sample_rate"] = String(sampleRate)
    meta["sample_rate_expected"] = String(CoreMLBackendConstants.expectedSampleRate)
    meta["channels"] = "1"
    meta["sample_format"] = "Float32 mono linear PCM at native sample rate"
    meta["streaming"] = "true"
    meta["streaming_semantics"] = "TTSKit SpeechProgress.audio is an incremental per-flush delta; stream=false emits SpeechResult.audio once"
    meta["streaming_chunk_note"] = "latency mode flushes 1 RVQ frame (1920 samples) per callback; throughput mode 4 frames"

    // Compute units (all six CoreML components).
    let effective = "embedder=\(config.embedderCompute.rawValue),code_decoder=\(config.codeDecoderCompute.rawValue),multi_code_decoder=\(config.multiCodeDecoderCompute.rawValue),speech_decoder=\(config.speechDecoderCompute.rawValue)"
    meta["compute_units"] = config.compute.rawValue
    meta["compute_units_effective"] = effective
    meta["compute.embedder"] = config.embedderCompute.rawValue
    meta["compute.code_decoder"] = config.codeDecoderCompute.rawValue
    meta["compute.multi_code_decoder"] = config.multiCodeDecoderCompute.rawValue
    meta["compute.speech_decoder"] = config.speechDecoderCompute.rawValue
    meta["compute_note"] = "defaults: decoders=cpuAndNeuralEngine, embedders=cpuOnly (text_projector+code_embedder+multi_code_embedder), multi_code_decoder_mode=stepped (avoids ~500ms fused ANE streaming stalls), speech_decoder_mode=latency; explicit compute=... without embedder_compute=... overrides all six components uniformly"
    meta["verify_stream_digest"] = config.verifyStreamDigest ? "true" : "false"
    meta["speech_decoder_mode"] = config.speechDecoderMode.rawValue
    meta["multi_code_decoder_mode"] = config.multiCodeDecoderMode.rawValue
    meta["ttskit_function_names"] = "speech_decoder=\(config.speechDecoderMode.ttsKitMode.functionName),multi_code_decoder=\(config.multiCodeDecoderMode.ttsKitMode.functionName)"

    // Generation parameters (read from TTSKit defaults at runtime).
    let g = config.generationOptions
    meta["generation.temperature"] = String(g.temperature)
    meta["generation.top_k"] = String(g.topK)
    meta["generation.repetition_penalty"] = String(g.repetitionPenalty)
    meta["generation.max_new_tokens"] = String(g.maxNewTokens)
    meta["generation.chunking_strategy"] = "none"
    meta["generation.concurrent_worker_count"] = String(g.concurrentWorkerCount)
    meta["generation.instruction"] = "none"
    meta["generation.force_legacy_embed_path"] = String(g.forceLegacyEmbedPath)
    meta["generation.source"] = "TTSKit GenerationOptions defaults (temperature/topK/repetitionPenalty/maxNewTokens); only chunkingStrategy overridden to .none so one sentence = one generation request"

    // Seed.
    meta["seed_policy"] = "Request.seed passed verbatim to GreedyTokenSampler(seed:) for every TTSKit task created during that request via overridden TTSKit.createTask; no taskCounter XOR"
    meta["seed_read_site"] = "TTSKit.createTask -> GreedyTokenSampler(seed:) -> sampleCodec0/sampleMultiHead/gumbelNoise"
    if let fallback = config.seedDefault {
        meta["seed_default_override"] = String(fallback)
    }
    meta["seed_default_override_semantics"] = config.seedDefault == nil
        ? "none configured; Request.seed always used verbatim"
        : "used only when Request.seed == 0; Request.seed otherwise wins"

    // Prompt cache.
    meta["prompt_cache_policy"] = config.promptCachePolicy.rawValue
    meta["prompt_cache_prebuilt"] = config.promptCachePolicy == .multi ? "true" : "false"
    let promptCacheKeyText = promptCacheBuiltLanguages.compactMap { requestLang -> String? in
        guard let mapped = CoreMLBackendConfiguration.languageMap.first(where: { $0.request == requestLang }) else { return nil }
        return "\(requestLang)->\(mapped.ttsKit)"
    }.joined(separator: ",")
    meta["prompt_cache_keys"] = promptCacheKeyText
    meta["prompt_cache_note"] = config.promptCachePolicy == .multi
        ? "TTSKit prefix cache is kept per (voice,language) and prebuilt during load for zh-CN/en-US; upstream TTSKit keeps only the most recent slot and would rebuild on language switches"
        : (config.promptCachePolicy == .single ? "upstream TTSKit single-slot prompt cache (rebuilt when voice/language changes)" : "prompt cache cleared before every request (full prefill each time)")

    // Runtime.
    meta["runtime"] = "TTSKit / Core ML"
    meta["ttskit_package"] = CoreMLBackendConstants.ttskitPackage
    meta["ttskit_revision"] = CoreMLBackendConstants.ttskitRevision
    meta["ttskit_revision_short"] = CoreMLBackendConstants.ttskitRevisionShort
    meta["ttskit_checkout"] = ".local/coreml/argmax-oss-swift"
    meta["ttskit_sampler"] = "GreedyTokenSampler (xoshiro256 seeded RNG)"

    // Host / build.
    let host = CoreMLModelStore.hostSummary()
    meta["os_version"] = host["os_version"] ?? "unknown"
    meta["machine"] = host["machine"] ?? "unknown"
    meta["memory_bytes"] = host["memory_bytes"] ?? "unknown"
    meta["processor_count"] = host["processor_count"] ?? "unknown"
    meta["swift_build"] = host["swift_runtime"] ?? "unknown"

    // Timing (kept separate from per-sentence measurements).
    meta["load_steps"] = "TTSKit.init(load:false) -> [prewarmModels] -> loadModels -> [buildPromptCache x2]"
    meta["prewarm"] = config.prewarm ? "true" : "false"
    meta["cache_resolve_seconds"] = String(format: "%.3f", cacheResolveSeconds)
    if let prewarmSeconds { meta["prewarm_seconds"] = String(format: "%.3f", prewarmSeconds) }
    meta["load_seconds"] = String(format: "%.3f", loadSeconds)
    meta["model_load_seconds_ttskit"] = String(format: "%.3f", tts.modelLoadTime)
    meta["tokenizer_load_seconds_ttskit"] = String(format: "%.3f", tts.tokenizerLoadTime)
    if let promptCacheBuildSeconds { meta["prompt_cache_build_seconds"] = String(format: "%.3f", promptCacheBuildSeconds) }
    meta["backend_init_seconds"] = String(format: "%.3f", elapsedSeconds(since: initStartUptime))
    meta["backend_init_started_at"] = iso.string(from: initStartedAt)
    meta["backend_ready_at"] = iso.string(from: readyAt)
    meta["backend_ready_uptime_ns"] = String(readyUptime)
    if let age = processAgeSeconds() { meta["process_age_at_backend_ready_seconds"] = String(format: "%.3f", age) }
    return meta
}

// MARK: - Small utilities

func elapsedSeconds(since startUptime: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - startUptime) / 1_000_000_000.0
}

func formatSeconds(_ value: Double) -> String {
    String(format: "%.3f", value)
}

/// Writes one line to stderr. stdout is reserved for machine-readable JSON.
func logToStderr(_ message: String) {
    if let data = (message + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

/// Age of this process in seconds (from `kinfo_proc.p_starttime`), for cold-start bookkeeping.
func processAgeSeconds() -> Double? {
    var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
    var info = kinfo_proc()
    var size = MemoryLayout<kinfo_proc>.stride
    guard sysctl(&mib, u_int(mib.count), &info, &size, nil, 0) == 0 else { return nil }
    let start = info.kp_proc.p_starttime
    let startEpoch = Double(start.tv_sec) + Double(start.tv_usec) / 1_000_000.0
    guard startEpoch > 0 else { return nil }
    return Date().timeIntervalSince1970 - startEpoch
}
