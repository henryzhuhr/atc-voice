import CryptoKit
import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS
import VoiceBench

// MARK: - Factory

public enum MLXBackendFactory {
  /// Load one model and return a ready backend. This function performs model loading
  /// only (no warmup generation); the CLI logs the elapsed load time to stderr for
  /// cold-start accounting. `generate` never loads weights.
  public static func make(_ config: [String: String]) async throws -> any SpeechBackend {
    let env = ProcessInfo.processInfo.environment
    let fm = FileManager.default

    // ---- Model identity / revision ------------------------------------------------
    let modelID =
      nonEmpty(config["model_id"]) ?? nonEmpty(env["MLX_TTS_MODEL_ID"])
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
      fm.fileExists(atPath: sourceURL.appendingPathComponent("config.json").path)
    else {
      throw MLXBackendError.modelPathNotFound(
        path: sourceURL.path,
        expected:
          "Pass --backend-config model_path=<local snapshot dir> or prepare the pinned snapshot at "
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
    let defaultOverlay = expandPath(
      ".local/mlxswift/models/" + modelID.replacingOccurrences(of: "/", with: "_"))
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
          reason: "could not create model overlay from '\(sourceURL.path)': \(describeError(error))"
        )
      }
    } else if workingURL.standardizedFileURL.path != sourceURL.standardizedFileURL.path,
      workingURL.standardizedFileURL.path == defaultOverlay.standardizedFileURL.path
    {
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
        path: sourceURL.path,
        reason: "checkpoint config has no talker_config.codec_language_id languages")
    }

    // ---- Voice: validate against checkpoint, never silently fall back ------------
    let rawVoice =
      nonEmpty(config["voice"]) ?? nonEmpty(env["MLX_TTS_VOICE"])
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
    if generation.maxTokens <= 0 {
      throw MLXBackendError.invalidConfiguration("max_tokens must be > 0")
    }
    if generation.topK < 0 { throw MLXBackendError.invalidConfiguration("top_k must be >= 0") }
    if generation.topP <= 0 || generation.topP > 1 {
      throw MLXBackendError.invalidConfiguration("top_p must be in (0, 1]")
    }
    if generation.temperature < 0 {
      throw MLXBackendError.invalidConfiguration("temperature must be >= 0")
    }
    let streamingInterval = try configDouble(
      config, "streaming_interval", default: MLXBackendInfo.defaultStreamingInterval)
    guard streamingInterval > 0 else {
      throw MLXBackendError.invalidConfiguration("streaming_interval must be > 0 seconds")
    }

    // ---- Engine & memory options --------------------------------------------------
    let engineName = (nonEmpty(config["engine"]) ?? "fast").lowercased()
    guard engineName == "fast" || engineName == "upstream" else {
      throw MLXBackendError.invalidConfiguration(
        "engine='\(engineName)' must be 'fast' or 'upstream'")
    }
    let decoderDTypeRaw = (nonEmpty(config["decoder_dtype"]) ?? "bfloat16").lowercased()
    guard let decoderDType = FastDecoderDType(rawValue: decoderDTypeRaw) else {
      throw MLXBackendError.invalidConfiguration(
        "decoder_dtype='\(decoderDTypeRaw)' must be bfloat16|float16|float32")
    }
    let enableCompile: Bool
    if let rawCompile = nonEmpty(config["compile"]) {
      switch rawCompile.lowercased() {
      case "true", "1": enableCompile = true
      case "false", "0": enableCompile = false
      default:
        throw MLXBackendError.invalidConfiguration("compile='\(rawCompile)' must be true|false")
      }
    } else {
      enableCompile = true
    }
    let compileTalker: Bool
    if let rawCT = nonEmpty(config["compile_talker"]) {
      switch rawCT.lowercased() {
      case "true", "1": compileTalker = true
      case "false", "0": compileTalker = false
      default:
        throw MLXBackendError.invalidConfiguration("compile_talker='\(rawCT)' must be true|false")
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
    mlxLog(
      "loading model: engine=\(engineName) decoder_dtype=\(decoderDType.rawValue) compile=\(enableCompile) "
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
        throw MLXBackendError.modelLoadFailed(
          path: workingURL.path, underlying: describeError(error))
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
        throw MLXBackendError.modelLoadFailed(
          path: workingURL.path, underlying: describeError(error))
      }
      sampleRate = model.sampleRate
      let defaultParams = model.defaultGenerationParameters
      defaultParamsSummary =
        "maxTokens=\(defaultParams.maxTokens.map(String.init) ?? "nil"),temperature=\(fmtFloat(defaultParams.temperature)),topP=\(fmtFloat(defaultParams.topP)),topK=\(defaultParams.topK),repetitionPenalty=\(fmtFloat(defaultParams.repetitionPenalty ?? 0)),minP=\(fmtFloat(defaultParams.minP))"
      upstreamModel = model
    }
    let loadSeconds = Double(DispatchTime.now().uptimeNanoseconds &- loadStart) / 1_000_000_000.0
    if sampleRate <= 0 {
      throw MLXBackendError.modelLoadFailed(
        path: workingURL.path,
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
    meta["compile_enabled"] =
      engineName == "fast" ? (enableCompile ? "true" : "false") : "swiGLU-only"
    meta["fast_talker_compiled"] =
      engineName == "fast" ? (compileTalker ? "true" : "false") : "false"
    meta["cache_limit_mb"] = String(cacheLimitMB)
    meta["prefix_cache_count"] = fastEngine.map { String($0.prefixCacheCount) } ?? "0"
    meta["runtime"] = "swift-mlx-native (no Python process, no external inference server)"
    let defaultDeviceType = Device.defaultDevice().deviceType.rawValue
    meta["mlx_default_device"] = defaultDeviceType
    meta["mlx_default_device_note"] =
      "Device.defaultDevice().deviceType observed in-process before generation; default GPU stream on macOS unless overridden"
    meta["implementation"] =
      engineName == "fast"
      ? "Backends/MLX/FastQwen3{Talker,SpeechDecoder,Config}.swift (decoder-only bf16 NLC native Conv1d + compiled 15-step CodePredictor + prefix KV cache + asyncEval)"
      : "Backends/MLX/BackendMLX.swift (MLXAudioTTS.TTS.loadModel + Qwen3TTS generate/generateStream)"
    meta["model_id"] = modelID
    meta["model_revision"] = revision
    meta["model_revision_source"] = revisionSource
    meta["model_path"] = workingURL.path
    meta["source_model_dir"] = sourceURL.path
    meta["model_overlay"] = isOverlay ? "true" : "false"
    meta["model_overlay_created_this_load"] = createdOverlay ? "true" : "false"
    meta["model_overlay_note"] =
      "symlink overlay; Qwen3TTS fromModelDirectory writes tokenizer.json beside the weights, so the HF cache snapshot is never mutated"
    meta["model_license"] =
      "upstream weights: apache-2.0 per snapshot model card; mlx-audio-swift: MIT"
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
    meta["voice_validation"] =
      "validated against checkpoint talker_config.spk_id; unsupported voice throws at factory, no fallback"
    meta["sample_rate"] = String(sampleRate)
    meta["expected_sample_rate"] = String(MLXBackendInfo.expectedSampleRate)
    meta["sample_rate_verified"] =
      (sampleRate == MLXBackendInfo.expectedSampleRate) ? "true" : "false"
    meta["channels"] = "1"
    meta["audio_format"] = "float32 mono PCM via emit([Float], sampleRate); harness writes WAV"
    meta["streaming"] =
      "native-generateStream (Qwen3TTS generateStream -> AsyncThrowingStream<AudioGeneration>)"
    meta["streaming_interval_seconds"] = String(format: "%.3f", streamingInterval)
    meta["streaming_chunk_tokens"] = String(max(1, Int(streamingInterval * 12.5)))
    meta["streaming_chunk_note"] =
      "upstream Qwen3TTS computes streamingChunkSize = max(1, Int(streamingInterval * 12.5)) codec tokens; 12.5 tokens/s and 1920 samples/token at 24 kHz give ≈0.08 s per token before decode padding"
    meta["streaming_event_semantics"] =
      "case .audio(MaterializedArray) yields incremental, already-materialized mono chunks (concatenate, not cumulative); .token/.info are diagnostics and emit no audio"
    meta["streaming_policy"] =
      "Request.stream=false: one emit of the full generated waveform after completion. Request.stream=true: one emit per non-empty native .audio chunk as it arrives"
    meta["empty_chunk_policy"] = "empty chunks are dropped and not emitted"
    meta["language"] =
      "request.lang -> checkpoint language: zh-CN->Chinese, en-US->English (passed verbatim to TTS)"
    meta["language_source"] = "Request.lang from corpus; no auto detection, no fallback"
    meta["language_validation"] =
      "unmapped Request.lang or language absent from checkpoint codec_language_id throws at generate, no fallback"
    meta["languages_supported_by_checkpoint"] = probe.languageMap.keys.sorted().joined(
      separator: ",")
    meta["generation_parameters"] = generation.summary
    meta["generation_temperature"] = fmtFloat(generation.temperature)
    meta["generation_top_p"] = fmtFloat(generation.topP)
    meta["generation_top_k"] = String(generation.topK)
    meta["generation_repetition_penalty"] = fmtFloat(generation.repetitionPenalty)
    meta["generation_min_p"] = fmtFloat(generation.minP)
    meta["generation_max_tokens"] = String(generation.maxTokens)
    meta["generation_max_tokens_note"] =
      "requested maxTokens=\(generation.maxTokens); pinned Qwen3TTS Swift caps the effective loop at min(maxTokens, max(75, 6 * prompt_token_count)) internally"
    meta["model_default_generation_parameters"] = defaultParamsSummary
    meta["generation_parameters_explicit"] =
      "true (all sampling values are passed explicitly; model defaults are recorded for reference only)"
    meta["generation_config_from_checkpoint"] = probe.checkpointGenerationConfig.keys.sorted().map {
      "\($0)=\(probe.checkpointGenerationConfig[$0] ?? "")"
    }.joined(separator: ",")
    meta["seed_mechanism"] =
      "MLXRandom.seed(request.seed) called immediately before each request; GenerateParameters.seed is also set, but pinned Qwen3TTS sampleToken draws from the implicit global MLX PRNG and ignores that field"
    meta["seed_reset_per_request"] =
      "true (each Request.seed resets the global MLX PRNG; requests run serially)"
    meta["seed_note"] =
      "only one request runs at a time; do not run concurrent generate() calls against one backend instance"
    meta["seed_harness_note"] =
      "Request.seed comes from VoiceBench.StableSeed (fixed group -> SHA256 digest of 'corpus-v1|sampleID'); Python prescreen used 20261225+row instead. Seeds are harness-defined and are not expected to reproduce Python outputs."
    meta["instruct"] =
      parsedVoice.instruction == nil
      ? "none (CustomVoice voice prompt only)" : "passed as CustomVoice instruction"
    meta["warmup_in_backend"] =
      "none (factory only loads; warmup/formal phases are controlled by the caller)"
    meta["load_seconds"] = String(format: "%.3f", loadSeconds)
    meta["load_is_excluded_from_generate_timing"] =
      "true (Benchmark.execute starts per-sentence clock after factory returns)"
    meta["model_config_sha256"] = probe.configSHA256
    meta["model_generation_config_sha256"] = probe.generationConfigSHA256 ?? "absent"
    meta["model_speech_tokenizer_config_sha256"] = probe.speechTokenizerConfigSHA256 ?? "absent"
    meta["package"] = "mlx-audio-swift"
    meta["package_repository"] = MLXBackendInfo.mlxAudioSwiftRepository
    meta["package_revision"] = MLXBackendInfo.mlxAudioSwiftRevision
    meta["package_note"] =
      "pinned git revision from root Package.swift; no release tag is declared in the manifest"
    meta["mlx_swift_version"] = MLXBackendInfo.mlxSwiftVersion
    meta["mlx_swift_revision"] = MLXBackendInfo.mlxSwiftRevision
    meta["mlx_core_version"] =
      "MLX C++ 0.32.0 (MLX_VERSION build flag compiled by mlx-swift 0.33.1 Cmlx target)"
    meta["toolchain"] = MLXBackendInfo.toolchain
    meta["os"] = ProcessInfo.processInfo.operatingSystemVersionString
    meta["host_arch"] = "arm64 (native)"
    meta["not_verified"] =
      "ANE/Metal per-op attribution not traced; MLX default device observed above. MLX allocator peak is logged to stderr per request, not stored in RunRecord."
    meta["prescreen_parity"] =
      "Swift sampling/decoding implementation differs from Python mlx-audio 0.6.13; same checkpoint and parameter values but not expected to be bit-identical"

    mlxLog(
      "loaded model in \(String(format: "%.3f", loadSeconds))s: backend=\(MLXBackendInfo.backendName) "
        + "model=\(modelID)@\(revision) source=\(sourceURL.path) sampleRate=\(sampleRate) "
        + "voice=\(parsedVoice.speaker)(spkId=\(speakerID)) languages=\(probe.languageMap.keys.sorted().joined(separator: ","))"
    )
    mlxLog(
      "generation parameters: \(generation.summary) streaming_interval=\(String(format: "%.3f", streamingInterval))s chunk_tokens=\(max(1, Int(streamingInterval * 12.5)))"
    )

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
