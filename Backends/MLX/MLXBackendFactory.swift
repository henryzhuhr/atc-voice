import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS
import Tokenizers
import VoiceBench

// MARK: - Factory

public enum MLXBackendFactory {
  /// Check the existing local snapshot without loading its tensors or creating an overlay.
  package static func localQwenDirectory() -> String? {
    let env = ProcessInfo.processInfo.environment
    let overlay = ".local/mlxswift/models/" + MLXBackendInfo.defaultModelID.replacingOccurrences(
      of: "/", with: "_")
    if nonEmpty(env["MLX_TTS_MODEL_PATH"]) == nil, nonEmpty(env["MLX_TTS_MODEL_ID"]) == nil,
      FileManager.default.fileExists(atPath: overlay + "/tokenizer.json")
    {
      return overlay
    }
    return try? MLXModelSource(config: [:], env: env).directory.path
  }

  /// Load one model and return a ready backend. This function performs model loading
  /// only (no warmup generation); the CLI logs the elapsed load time to stderr for
  /// cold-start accounting. `generate` never loads weights.
  public static func make(_ config: [String: String]) async throws -> any SpeechBackend {
    if config["model"] == "kokoro" {
      return try await MLXKokoroBackend(config: config)
    }
    let env = ProcessInfo.processInfo.environment
    let fm = FileManager.default

    let supported: Set<String> = [
      "model_id", "model_revision", "model_path", "working_dir", "voice", "engine",
      "temperature", "top_k", "top_p", "min_p", "repetition_penalty", "max_tokens",
      "streaming_interval", "decoder_dtype", "compile", "compile_talker", "cache_limit_mb",
      "ref_audio", "ref_text", "trace_codes", "fast_frame_multiplier", "fast_compact_prefix",
      "fast_capture_weights", "fast_fuse_projections", "fast_rope_view", "fast_steady_frames",
      "fast_initial_frames",
    ]
    for (key, value) in config {
      guard supported.contains(key), nonEmpty(value) != nil else {
        throw MLXBackendError.invalidConfiguration("unknown or empty option '\(key)'")
      }
    }
    let source = try MLXModelSource(config: config, env: env)
    let sourceURL = source.directory
    let modelID = source.id
    let revision = source.revision
    let revisionSource = source.revisionSource
    let probe = try probeCheckpoint(sourceURL)
    try source.validate(probe)
    let isBase = probe.ttsModelType == "base"
    let requestedVoice = nonEmpty(config["voice"]) ?? nonEmpty(env["MLX_TTS_VOICE"])
    let refPath = nonEmpty(config["ref_audio"])
    let refText = nonEmpty(config["ref_text"])
    let parsedVoice: ParsedVoice
    if isBase {
      guard requestedVoice == nil, refPath != nil, refText != nil else {
        throw MLXBackendError.invalidConfiguration(
          "Base requires ref_audio and ref_text with no preset --voice")
      }
      parsedVoice = ParsedVoice(speaker: "reference", instruction: nil)
    } else {
      guard refPath == nil, refText == nil else {
        throw MLXBackendError.invalidConfiguration(
          "CustomVoice does not accept reference audio/text")
      }
      parsedVoice = parseVoice(requestedVoice ?? MLXBackendInfo.defaultVoice)
    }
    let voiceKey = parsedVoice.speaker.lowercased()
    let supportedVoices = probe.voiceMap.keys.sorted()
    let speakerID = isBase ? "n/a" : (probe.voiceMap[voiceKey].map(String.init) ?? "n/a")
    guard isBase || probe.voiceMap[voiceKey] != nil else {
      throw MLXBackendError.unsupportedVoice(parsedVoice.speaker, supported: supportedVoices)
    }
    let voicePrompt = parsedVoice.speaker + (parsedVoice.instruction.map { ", " + $0 } ?? "")
    let dialect = isBase ? nil : probe.dialectMap[voiceKey]
    if let dialect {
      mlxLog(
        "voice=\(parsedVoice.speaker) forces codec language \(dialect) for both zh-CN and en-US")
    }

    // ---- Generation parameters (defaults aligned with Python prescreen) ----------
    let generation = MLXGenerationSettings(
      temperature: try configFloat(config, "temperature", default: 0.9),
      topP: try configFloat(config, "top_p", default: 1.0),
      topK: try configInt(config, "top_k", default: 50),
      repetitionPenalty: try configFloat(config, "repetition_penalty", default: 1.05),
      minP: try configFloat(config, "min_p", default: 0.0),
      maxTokens: try configInt(config, "max_tokens", default: 8192),
      fastFrameMultiplier: try configInt(
        config, "fast_frame_multiplier", default: FastFrameBudget.defaultMultiplier)
    )
    if generation.maxTokens <= 0 {
      throw MLXBackendError.invalidConfiguration("max_tokens must be > 0")
    }
    guard (0...2048).contains(generation.topK), generation.repetitionPenalty > 0,
      (0...1).contains(generation.minP)
    else {
      throw MLXBackendError.invalidConfiguration(
        "expected 0 <= top_k <= 2048, repetition_penalty > 0 and 0 <= min_p <= 1")
    }
    if generation.topP <= 0 || generation.topP > 1 {
      throw MLXBackendError.invalidConfiguration("top_p must be in (0, 1]")
    }
    if generation.temperature < 0 {
      throw MLXBackendError.invalidConfiguration("temperature must be >= 0")
    }

    // ---- Engine & memory options --------------------------------------------------
    let engineName = (nonEmpty(config["engine"]) ?? (isBase ? "upstream" : "fast")).lowercased()
    if engineName == "fast" {
      guard generation.fastFrameMultiplier > 0 else {
        throw MLXBackendError.invalidConfiguration("fast_frame_multiplier must be > 0")
      }
      guard generation.topP == 1, generation.minP == 0 else {
        throw MLXBackendError.invalidConfiguration(
          "Fast supports top_p=1 and min_p=0 only. Use engine=upstream for these filters.")
      }
    } else if let option = [
      "decoder_dtype", "compile", "compile_talker", "fast_frame_multiplier", "fast_compact_prefix",
      "fast_capture_weights", "fast_fuse_projections", "fast_rope_view", "fast_steady_frames",
      "fast_initial_frames",
    ]
    .first(where: { config[$0] != nil }) {
      throw MLXBackendError.invalidConfiguration(
        "\(option) requires engine=fast")
    }
    guard engineName == "fast" || engineName == "upstream" else {
      throw MLXBackendError.invalidConfiguration(
        "engine='\(engineName)' must be 'fast' or 'upstream'")
    }
    let streaming = try MLXStreamingSettings(config)
    let decoderDTypeRaw = (nonEmpty(config["decoder_dtype"]) ?? "bfloat16").lowercased()
    guard let decoderDType = FastDecoderDType(rawValue: decoderDTypeRaw) else {
      throw MLXBackendError.invalidConfiguration(
        "decoder_dtype='\(decoderDTypeRaw)' must be bfloat16|float16|float32")
    }
    let compactPrefix: Bool
    switch nonEmpty(config["fast_compact_prefix"])?.lowercased() {
    case "true", "1": compactPrefix = true
    case "false", "0", nil: compactPrefix = false
    default: throw MLXBackendError.invalidConfiguration("fast_compact_prefix must be true|false")
    }
    let ropeView: Bool
    switch nonEmpty(config["fast_rope_view"])?.lowercased() {
    case "true": ropeView = true
    case "false", nil: ropeView = false
    default: throw MLXBackendError.invalidConfiguration("fast_rope_view must be true|false")
    }
    let traceCodes: Bool
    switch nonEmpty(config["trace_codes"])?.lowercased() {
    case "true", "1": traceCodes = true
    case "false", "0", nil: traceCodes = false
    default: throw MLXBackendError.invalidConfiguration("trace_codes must be true|false")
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
    guard !compileTalker || enableCompile else {
      throw MLXBackendError.invalidConfiguration("compile_talker=true requires compile=true")
    }
    let captureWeights = try FastQwen3Target(config, key: "fast_capture_weights")
    let fuseProjections = try FastQwen3Target(config, key: "fast_fuse_projections")
    guard captureWeights == .none || enableCompile else {
      throw MLXBackendError.invalidConfiguration("fast_capture_weights requires compile=true")
    }
    guard !captureWeights.includesTalker || compileTalker else {
      throw MLXBackendError.invalidConfiguration(
        "fast_capture_weights=\(captureWeights.rawValue) requires compile_talker=true")
    }
    // probeCheckpoint already checks the mode and bit width of quantized models.
    guard fuseProjections == .none || probe.quantizationGroupSize == 64 else {
      throw MLXBackendError.invalidConfiguration(
        "fast_fuse_projections requires 4-bit or 8-bit affine weights with group_size=64")
    }
    guard (0...(Int.max / 1_048_576)).contains(cacheLimitMB) else {
      throw MLXBackendError.invalidConfiguration("invalid cache_limit_mb")
    }
    let weightMetadata = try probe.verifyWeights(at: sourceURL)
    let explicitWorkingDir = nonEmpty(config["working_dir"]) ?? nonEmpty(env["MLX_TTS_WORKING_DIR"])
    let (workingURL, createdOverlay) = try source.workingDirectory(explicitWorkingDir)
    let isOverlay = workingURL != sourceURL
    if cacheLimitMB > 0 {
      Memory.cacheLimit = cacheLimitMB * 1024 * 1024
    }

    // ---- Load (factory only; no warmup generation) --------------------------------
    let loadStart = DispatchTime.now().uptimeNanoseconds
    let tokenizerURL = workingURL.appendingPathComponent("tokenizer.json")
    let tokenizerPresent = fm.fileExists(atPath: tokenizerURL.path)
    let decoderType =
      engineName == "fast"
      ? decoderDType.rawValue
      : weightMetadata["speech_decoder_checkpoint_dtype"] ?? "checkpoint"
    mlxLog(
      "loading model: engine=\(engineName) decoder_dtype=\(decoderType) compile=\(engineName == "fast" && enableCompile) "
        + "cache_limit_mb=\(cacheLimitMB) id=\(modelID) revision=\(revision) source=\(sourceURL.path) "
        + "working_dir=\(workingURL.path) overlay=\(isOverlay) voice=\(voicePrompt) tokenizer_json_present="
        + "\(tokenizerPresent)")

    var fastEngine: FastQwen3TTSEngine? = nil
    var upstreamModel: Qwen3TTSModel?
    var reference: MLXReference?
    let textTokenizer: Tokenizers.Tokenizer
    let sampleRate: Int
    let defaultParamsSummary: String

    if engineName == "fast" {
      if let refPath, let refText {
        reference = try await MLXReference.prepareForFast(
          directory: workingURL, path: refPath, text: refText, probe: probe)
        Memory.clearCache()
      } else if !tokenizerPresent {
        // Delegate tokenizer.json generation once to upstream loader if absent.
        mlxLog("tokenizer.json absent in working_dir; generating via upstream loader once")
        _ = try await Qwen3TTSModel.fromModelDirectory(workingURL)
      }
      let configData = try Data(contentsOf: workingURL.appendingPathComponent("config.json"))
      let fastConfig = try JSONDecoder().decode(FastQwen3ModelConfig.self, from: configData)
      let loadedFast: FastQwen3TTSEngine
      do {
        loadedFast = try await FastQwen3TTSEngine.load(
          from: workingURL,
          modelConfig: fastConfig,
          reference: reference,
          decoderDType: decoderDType,
          enableCompile: enableCompile,
          compileTalker: compileTalker,
          captureWeights: captureWeights,
          fuseProjections: fuseProjections,
          compactPrefix: compactPrefix,
          ropeView: ropeView
        )
      } catch {
        throw MLXBackendError.modelLoadFailed(
          path: workingURL.path, underlying: describeError(error))
      }
      // Prebuild prefix KV caches for zh-CN and en-US for the selected voice.
      for (_, langName) in MLXSpeechBackend.requestLanguageMap {
        if probe.languageMap[langName.lowercased()] != nil {
          _ = try loadedFast.buildPrefixCache(
            speaker: parsedVoice.speaker,
            language: dialect ?? langName,
            instruction: parsedVoice.instruction
          )
        }
      }
      sampleRate = loadedFast.sampleRate
      textTokenizer = loadedFast.tokenizer
      fastEngine = loadedFast
      defaultParamsSummary = "engine=fast"
    } else {
      let model: Qwen3TTSModel
      do {
        model = try await Qwen3TTSModel.fromModelDirectory(workingURL)
      } catch {
        throw MLXBackendError.modelLoadFailed(
          path: workingURL.path, underlying: describeError(error))
      }
      sampleRate = model.sampleRate
      let defaultParams = model.defaultGenerationParameters
      defaultParamsSummary =
        "maxTokens=\(defaultParams.maxTokens.map(String.init) ?? "nil"),temperature=\(fmtFloat(defaultParams.temperature)),topP=\(fmtFloat(defaultParams.topP)),topK=\(defaultParams.topK),repetitionPenalty=\(fmtFloat(defaultParams.repetitionPenalty ?? 0)),minP=\(fmtFloat(defaultParams.minP))"
      // Upstream only exposes audio for whole requests. Use the exact same tokenizer
      // to recover its frame limit and reject capped output.
      textTokenizer = try await AutoTokenizer.from(modelFolder: workingURL)
      if let refPath, let refText {
        reference = try MLXReference(path: refPath, text: refText, model: model, probe: probe)
      }
      upstreamModel = model
    }
    guard textTokenizer.encode(text: "<|im_start|>assistant\n") == [151644, 77091, 198],
      textTokenizer.encode(text: "<|im_end|>\n") == [151645, 198]
    else {
      throw MLXBackendError.invalidModelDirectory(
        path: workingURL.path,
        reason: "Qwen3 chat role or end token IDs do not match the prompt layout")
    }
    let loadSeconds = Double(DispatchTime.now().uptimeNanoseconds &- loadStart) / 1_000_000_000.0
    if sampleRate != MLXBackendInfo.expectedSampleRate {
      throw MLXBackendError.modelLoadFailed(
        path: workingURL.path,
        underlying: "model reported invalid sampleRate \(sampleRate)")
    }
    if let configRate = probe.configSampleRate, configRate != sampleRate {
      throw MLXBackendError.sampleRateMismatch(expected: configRate, actual: sampleRate)
    }

    // ---- Metadata (frozen and written to config-*.json before the first request) ---
    var meta = weightMetadata
    if let reference { meta.merge(reference.metadata) { _, new in new } }
    if isBase && engineName == "fast" {
      meta["reference_preparation"] =
        "upstream encoders during load; release full model before loading Fast"
      meta["reference_decode"] =
        "stream: prime last 25 frames at most; whole: contiguous 300-frame steps, trim exact reference samples"
    }
    meta["model_tokenizer_sha256"] = sha256Hex(try Data(contentsOf: tokenizerURL))
    meta["tokenizer_present_before_load"] = String(tokenizerPresent)
    meta["tokenizer_role_ids"] = "151644,77091,198"
    meta["tokenizer_end_ids"] = "151645,198"
    meta["codec_eos_token_id"] = String(probe.eosTokenID)
    meta["eos_verification"] =
      engineName == "fast"
      ? "observed in generation loop"
      : "stream: observed final token; whole: inferred from frame count below upstream limit"
    meta["backend"] = MLXBackendInfo.backendName
    meta["delivery_mode"] = "native"
    meta["engine"] = engineName
    meta["trace_codes"] = String(traceCodes)
    meta["decoder_dtype"] = decoderType
    meta["compile_enabled"] =
      engineName == "fast" ? (enableCompile ? "true" : "false") : "swiGLU-only"
    meta["fast_talker_compiled"] =
      engineName == "fast" ? (compileTalker ? "true" : "false") : "false"
    meta["cache_limit_mb"] = String(cacheLimitMB)
    meta["cache_limit_bytes_effective"] = String(Memory.cacheLimit)
    meta["prefix_cache_count"] = fastEngine.map { String($0.prefixCacheCount) } ?? "0"
    meta["runtime"] = "swift-mlx-native (no Python process, no external inference server)"
    let defaultDeviceType = Device.defaultDevice().deviceType.rawValue
    meta["mlx_default_device"] = defaultDeviceType
    meta["mlx_default_device_note"] =
      "Device.defaultDevice().deviceType observed in-process before generation; default GPU stream on macOS unless overridden"
    meta["implementation"] =
      engineName == "fast"
      ? "FastQwen3TTSEngine + decoder-only speech tokenizer, prefix KV cache and asyncEval"
      : "Qwen3TTSModel.fromModelDirectory + generate/generateStream"
    meta["model_id"] = modelID
    meta["model_revision"] = revision
    meta["model_revision_source"] = revisionSource
    meta["model_path"] = workingURL.path
    meta["source_model_dir"] = sourceURL.path
    meta["model_overlay"] = isOverlay ? "true" : "false"
    meta["model_overlay_created_this_load"] = createdOverlay ? "true" : "false"
    meta["model_overlay_note"] =
      "symlink overlay; Qwen3TTS fromModelDirectory writes tokenizer.json beside the weights, so the HF cache snapshot is never mutated"
    let card = try? String(
      contentsOf: sourceURL.appendingPathComponent("README.md"), encoding: .utf8)
    meta["model_license"] =
      card?.split(separator: "\n")
      .first(where: { $0.hasPrefix("license: ") }).map { String($0.dropFirst(9)) }
      ?? "unknown (no license in local model card)"
    meta["quantization"] = probe.quantizationDescription
    meta["quantization_bits"] = probe.quantizationBits.map(String.init) ?? "unknown"
    meta["quantization_group_size"] = probe.quantizationGroupSize.map(String.init) ?? "unknown"
    meta["tts_model_type"] = probe.ttsModelType
    meta["tts_model_size"] = probe.ttsModelSize
    meta["voice"] = parsedVoice.speaker
    meta["voice_prompt"] = voicePrompt
    meta["voice_speaker_id"] = speakerID
    meta["voice_instruction"] = parsedVoice.instruction ?? ""
    meta["voices_supported"] = supportedVoices.joined(separator: ",")
    meta["voice_validation"] =
      isBase
      ? "Base reference: speech codes, transcript and speaker embedding validated"
      : "CustomVoice: factory and request overrides validated against checkpoint spk_id"
    meta["sample_rate"] = String(sampleRate)
    meta["expected_sample_rate"] = String(MLXBackendInfo.expectedSampleRate)
    meta["sample_rate_verified"] =
      (sampleRate == MLXBackendInfo.expectedSampleRate) ? "true" : "false"
    meta["channels"] = "1"
    meta["audio_format"] = "float32 mono PCM via emit([Float], sampleRate); harness writes WAV"
    meta["streaming"] =
      engineName == "fast"
      ? "native FastQwen3SpeechDecoder.streamingStep during generation"
      : "native Qwen3TTSModel.generateStream"
    meta["streaming_interval_seconds"] = String(streaming.interval)
    meta["streaming_chunk_tokens"] = String(streaming.chunkFrames)
    meta["streaming_effective_interval_seconds"] = String(Double(streaming.chunkFrames) / 12.5)
    if let frames = streaming.fastSteadyFrames {
      meta["fast_steady_frames"] = String(frames)
      meta["fast_initial_frames"] = String(streaming.fastInitialFrames)
      meta["streaming_chunk_note"] =
        "Use \(streaming.chunkFrames) frames per chunk until at least "
        + "\(streaming.fastInitialFrames) generated frames, then \(frames). "
        + "The final chunk may be shorter."
      meta["streaming_policy"] =
        "Fast streaming only. Reference frames do not count toward the switch."
    } else {
      meta["streaming_chunk_note"] =
        "max(1, floor(interval * 12.5)) frames per full chunk, final chunk may be shorter"
      meta["streaming_policy"] =
        "Whole emits once after generation. Streaming emits incremental native PCM during decoding."
    }
    meta["empty_chunk_policy"] = "empty chunks never count as audio"
    meta["language"] = MLXSpeechBackend.requestLanguageMap.sorted(by: { $0.key < $1.key })
      .map { code, name in
        let resolved = dialect ?? name
        let token = probe.languageMap[resolved.lowercased()].map(String.init) ?? "unsupported"
        return "\(code)->\(resolved)(\(token))"
      }.joined(separator: ",")
    meta["language_source"] = dialect == nil ? "Request.lang" : "checkpoint spk_is_dialect override"
    meta["voice_dialect_override"] = dialect ?? "none"
    meta["language_validation"] =
      "unmapped Request.lang or language absent from checkpoint codec_language_id throws at generate, no fallback"
    meta["languages_supported_by_checkpoint"] = probe.languageMap.keys.sorted().joined(
      separator: ",")
    let generationSummary =
      generation.summary
      + (engineName == "fast" ? ",fast_frame_multiplier=\(generation.fastFrameMultiplier)" : "")
      + (streaming.fastSteadyFrames.map { ",fast_steady_frames=\($0),fast_initial_frames=\(streaming.fastInitialFrames)" } ?? "")
    meta["generation_parameters"] = generationSummary
    meta["generation_temperature"] = fmtFloat(generation.temperature)
    meta["generation_top_p"] = fmtFloat(generation.topP)
    meta["generation_top_k"] = String(generation.topK)
    meta["generation_repetition_penalty"] = fmtFloat(generation.repetitionPenalty)
    meta["generation_min_p"] = fmtFloat(generation.minP)
    meta["generation_max_tokens"] = String(generation.maxTokens)
    if let fastEngine {
      meta["fast_capture_weights"] = captureWeights.rawValue
      meta["fast_fuse_projections"] = fuseProjections.rawValue
      meta["fast_compact_prefix"] = String(fastEngine.compactPrefix)
      meta["fast_rope_view"] = String(fastEngine.ropeView)
      let prefixes = fastEngine.prefixCache.values
      meta["prefix_cache_buffer_bytes"] = String(prefixes.reduce(0) { $0 + $1.bufferBytes })
      meta["prefix_cache_payload_bytes"] = String(prefixes.reduce(0) { $0 + $1.payloadBytes })
      meta["fast_frame_multiplier"] = String(generation.fastFrameMultiplier)
      meta["fast_talker_context"] = String(
        fastEngine.modelConfig.talkerConfig.maxPositionEmbeddings)
      meta["fast_decoder_context"] = String(
        fastEngine.tokenizerConfig.decoderConfig.maxPositionEmbeddings)
      meta["generation_max_tokens_note"] =
        "min(max_tokens, max(75, fast_frame_multiplier * targetTokenCount), fast_talker_context - prefillTokens, fast_decoder_context - decoderReferenceFrames). See frameLimit in each request's metrics."
    } else {
      meta["generation_max_tokens_note"] =
        "requested maxTokens=\(generation.maxTokens); pinned Qwen3TTS Swift caps the effective loop at min(maxTokens, max(75, 6 * prompt_token_count)) internally"
    }
    meta["model_default_generation_parameters"] = defaultParamsSummary
    meta["generation_parameters_explicit"] = "true"
    meta["sampler"] =
      generation.temperature == 0
      ? "greedy; top-k, top-p, min-p and seed have no effect"
      : engineName == "fast"
        ? "Gumbel-max, top-k threshold with ties; "
          + (isBase ? "first-codebook EOS logit restored after filtering" : "no EOS restoration")
        : "categorical, top-k/top-p/min-p with EOS restored after filtering"
    meta["generation_config_from_checkpoint"] = probe.checkpointGenerationConfig.keys.sorted().map {
      "\($0)=\(probe.checkpointGenerationConfig[$0] ?? "")"
    }.joined(separator: ",")
    meta["seed_mechanism"] = "MLXRandom.seed(request.seed) for serial requests"
    meta["seed_reset_per_request"] = "true"
    meta["instruct"] =
      parsedVoice.instruction == nil
      ? "none"
      : "CustomVoice user prompt embedded; audible effect requires listening"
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
    meta["mlx_load_peak_bytes"] = String(Memory.peakMemory)
    meta["mlx_allocator"] =
      "Request-level peak reset without clearing caches. See chunks/*.metrics.json."
    meta["not_verified"] = "Per-op ANE/Metal attribution requires an execution trace."
    meta["prescreen_parity"] = "No byte-level parity assumed across different engines"

    mlxLog(
      "loaded model in \(String(format: "%.3f", loadSeconds))s: backend=\(MLXBackendInfo.backendName) "
        + "model=\(modelID)@\(revision) source=\(sourceURL.path) sampleRate=\(sampleRate) "
        + "voice=\(parsedVoice.speaker)(spkId=\(speakerID)) languages=\(probe.languageMap.keys.sorted().joined(separator: ","))"
    )
    mlxLog(
      "generation parameters: \(generationSummary) streaming_interval=\(String(format: "%.3f", streaming.interval))s chunk_tokens=\(streaming.chunkFrames)"
    )

    return MLXSpeechBackend(
      fastEngine: fastEngine,
      upstreamModel: upstreamModel,
      sampleRate: sampleRate,
      reference: reference,
      textTokenizer: textTokenizer,
      checkpoint: probe,
      speakerName: parsedVoice.speaker,
      instructionText: parsedVoice.instruction,
      generation: generation,
      streaming: streaming,
      traceCodes: traceCodes,
      metadata: meta
    )
  }
}
