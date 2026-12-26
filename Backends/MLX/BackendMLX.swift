import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS
import Tokenizers
import VoiceBench

private struct MLXRequestDiagnostics: Encodable {
  let sampleID: String
  var codecLanguage: String?
  var codecLanguageID: Int?
  var speakerID: Int?
  var textTokenIDs: [Int]?
  var chatTextTokenIDs: [Int]?
  var firstCodebookIDs: [Int]?
  var codecCodes: [[Int32]]?
  var codecFrames: Int?
  var targetTokenCount: Int?
  var prefillTokens: Int?
  var decoderReferenceFrames: Int?
  var frameLimit: Int?
  var eosTokenID: Int?
  var eos = "unconfirmed"
  var mlxActiveBytes: Int?
  var mlxCacheBytes: Int?
  var mlxPeakBytes: Int?
}

// MARK: - Backend

/// Native Swift/MLX speech backend for Qwen3-TTS CustomVoice and Base.
///
/// Supports two engines selectable via `--backend-config engine=fast|upstream`:
/// - `fast` (CustomVoice default): `FastQwen3TTSEngine` (decoder-only at generation
///   time, native grouped Conv1d in NLC layout, bf16/fp16 decoder weights,
///   compiled 15-step CodePredictor + Gumbel-max Top-K frame graph, 1D RoPE table lookup,
///   per-(voice,language) prefix KV cache, `asyncEval` pipelining, `Memory.cacheLimit`).
/// - `upstream` (Base default): pinned `Qwen3TTSModel.fromModelDirectory` path.
///
/// Loading happens exclusively in `MLXBackendFactory.make`; `generate` performs no model
/// loading or warmup, so a cold process can be timed from launch to first sentence.
/// Requests are executed serially.
public final class MLXSpeechBackend: SpeechBackend, BenchmarkDiagnostics, @unchecked Sendable {
  public let metadata: [String: String]

  private var lastMeasurement: MLXRequestDiagnostics?
  private var lastText = ""
  private let traceCodes: Bool
  private var fastCodes: [MaterializedArray]?

  public func encodeLastMeasurement() throws -> Data? {
    guard var measurement = lastMeasurement else { return nil }
    measurement.textTokenIDs = textTokenizer.encode(text: lastText)
    if traceCodes {
      measurement.chatTextTokenIDs = textTokenizer.encode(
        text: "<|im_start|>assistant\n\(lastText)<|im_end|>\n<|im_start|>assistant\n")
      if let fastCodes {
        let codes = fastCodes.map { $0.asArray(Int32.self) }
        measurement.codecCodes = codes
        measurement.firstCodebookIDs = codes.map { Int($0[0]) }
        measurement.codecFrames = codes.count
      }
    }
    return try JSONEncoder().encode(measurement)
  }

  private let fastEngine: FastQwen3TTSEngine?
  private let upstreamModel: Qwen3TTSModel?
  private let sampleRate: Int
  private let reference: MLXReference?
  private let textTokenizer: Tokenizers.Tokenizer
  private let checkpoint: CheckpointProbe
  private let speakerName: String
  private let instructionText: String?
  private let generation: MLXGenerationSettings
  private let streaming: MLXStreamingSettings
  private let languageMap: [String: String]
  private var checkpointLanguages: [String] { checkpoint.languageMap.keys.sorted() }

  /// Request `lang` -> upstream `language` string. This mirrors the Python prescreen's
  /// per-sentence rule for the frozen corpus: CJK/zh-CN sentences use Chinese, English
  /// sentences use English. Anything else is rejected (no silent auto fallback).
  static let requestLanguageMap: [String: String] = [
    "zh-CN": "Chinese",
    "en-US": "English",
  ]

  init(
    fastEngine: FastQwen3TTSEngine?,
    upstreamModel: Qwen3TTSModel?,
    sampleRate: Int,
    reference: MLXReference?,
    textTokenizer: Tokenizers.Tokenizer,
    checkpoint: CheckpointProbe,
    speakerName: String,
    instructionText: String?,
    generation: MLXGenerationSettings,
    streaming: MLXStreamingSettings,
    traceCodes: Bool,
    metadata: [String: String]
  ) {
    self.fastEngine = fastEngine
    self.upstreamModel = upstreamModel
    self.sampleRate = sampleRate
    self.reference = reference
    self.textTokenizer = textTokenizer
    self.checkpoint = checkpoint
    self.speakerName = speakerName
    self.instructionText = instructionText
    self.generation = generation
    self.streaming = streaming
    self.traceCodes = traceCodes
    self.languageMap = Self.requestLanguageMap
    self.metadata = metadata
  }

  // MARK: SpeechBackend

  public func generate(
    _ request: Request,
    emit: @escaping @Sendable ([Float], Int) -> Void
  ) async throws {
    try await generate(request, speakerOverride: nil, instructionOverride: nil, emit: emit)
  }

  public func generate(
    _ request: Request,
    speakerOverride: String?,
    instructionOverride: String?,
    emit: @escaping @Sendable ([Float], Int) -> Void
  ) async throws {
    let start = DispatchTime.now().uptimeNanoseconds
    lastMeasurement = MLXRequestDiagnostics(sampleID: request.id)
    lastText = request.text
    fastCodes = nil
    try streaming.validate(stream: request.stream)
    guard !traceCodes || fastEngine != nil || request.stream else {
      throw MLXBackendError.invalidConfiguration("upstream exposes codec IDs only with --stream")
    }
    // Requests are serial. Reset only the counter, keeping all model and allocator caches.
    Memory.peakMemory = 0
    defer {
      let memory = Memory.snapshot()
      lastMeasurement?.mlxActiveBytes = memory.activeMemory
      lastMeasurement?.mlxCacheBytes = memory.cacheMemory
      lastMeasurement?.mlxPeakBytes = memory.peakMemory
    }
    let requestedLanguage = try resolveLanguage(request.lang)
    guard !request.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw MLXBackendError.emptyText(id: request.id)
    }
    let effectiveSpeaker = nonEmpty(speakerOverride) ?? speakerName
    let effectiveInstruction = nonEmpty(instructionOverride) ?? instructionText
    let speakerKey = effectiveSpeaker.lowercased()
    let effectiveVoicePrompt: String
    let language: String
    if let reference {
      guard speakerOverride == nil, instructionOverride == nil else {
        throw MLXBackendError.invalidConfiguration("Base cannot use a speaker or style override")
      }
      guard MLXReference.normalized(request.text) != MLXReference.normalized(reference.text) else {
        throw MLXBackendError.invalidConfiguration("reference transcript matches the target text")
      }
      guard reference.byLanguage[requestedLanguage] != nil else {
        throw MLXBackendError.missingComponent("missing Base conditioning for \(requestedLanguage)")
      }
      language = requestedLanguage
      effectiveVoicePrompt = "reference"
    } else {
      guard checkpoint.voiceMap[speakerKey] != nil else {
        throw MLXBackendError.unsupportedVoice(
          effectiveSpeaker, supported: checkpoint.voiceMap.keys.sorted())
      }
      // Both implementations force the dialect for Eric and Dylan, including English prompts.
      language = checkpoint.dialectMap[speakerKey] ?? requestedLanguage
      if let effectiveInstruction {
        effectiveVoicePrompt = "\(effectiveSpeaker), \(effectiveInstruction)"
      } else {
        effectiveVoicePrompt = effectiveSpeaker
      }
    }
    lastMeasurement?.codecLanguage = language
    lastMeasurement?.codecLanguageID = checkpoint.languageMap[language.lowercased()]
    lastMeasurement?.speakerID = reference == nil ? checkpoint.voiceMap[speakerKey] : nil
    if let fastEngine {
      let result: (samples: Int, tokens: Int, firstChunkMs: Double?, eosTokenID: Int)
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
          frameMultiplier: generation.fastFrameMultiplier,
          reportBudget: { budget in
            self.lastMeasurement?.targetTokenCount = budget.targetTokenCount
            self.lastMeasurement?.prefillTokens = budget.prefillTokens
            self.lastMeasurement?.decoderReferenceFrames = budget.decoderReferenceFrames
            self.lastMeasurement?.frameLimit = budget.frameLimit
          },
          seed: request.seed,
          stream: request.stream,
          streaming: streaming,
          trace: traceCodes ? { self.fastCodes = materialize($0) } : nil,
          emit: emit
        )
      } catch is CancellationError {
        throw CancellationError()
      } catch {
        if case MLXBackendError.truncated(let limit) = error {
          lastMeasurement?.codecFrames = limit
          lastMeasurement?.eos = "missing"
        }
        throw MLXBackendError.generationFailed(id: request.id, underlying: describeError(error))
      }
      lastMeasurement?.codecFrames = result.tokens
      lastMeasurement?.eosTokenID = result.eosTokenID
      lastMeasurement?.eos = "observed"
      guard result.samples > 0 else {
        throw MLXBackendError.emptyAudio(id: request.id, stream: request.stream)
      }
      mlxLog(
        "id=\(request.id) engine=fast stream=\(request.stream) lang=\(request.lang)->\(language) "
          + "seed=\(request.seed) voice=\(effectiveVoicePrompt) tokens=\(result.tokens) eos=observed samples=\(result.samples) "
          + "sampleRate=\(sampleRate) first_chunk_ms=\(String(format: "%.1f", result.firstChunkMs ?? -1)) "
          + "duration_s=\(String(format: "%.3f", Double(result.samples) / Double(sampleRate))) "
          + "generate_ms=\(String(format: "%.1f", elapsedMs(since: start))) "
          + "mlx_active_mb=\(String(format: "%.1f", Double(Memory.activeMemory) / 1_000_000.0)) "
          + "mlx_peak_memory_mb=\(String(format: "%.1f", Double(Memory.peakMemory) / 1_000_000.0))")
      return
    }
    let parameters = generation.makeParameters(seed: request.seed)
    if request.stream {
      try await generateStreaming(
        request, language: language,
        parameters: parameters, voiceOverride: effectiveVoicePrompt,
        emit: emit, start: start)
    } else {
      try await generateWhole(
        request, language: language,
        parameters: parameters, voiceOverride: effectiveVoicePrompt,
        emit: emit, start: start)
    }
  }

  // MARK: Whole-sentence path (upstream)

  private func generateWhole(
    _ request: Request,
    language: String,
    parameters: GenerateParameters,
    voiceOverride: String? = nil,
    emit: @escaping @Sendable ([Float], Int) -> Void,
    start: UInt64
  ) async throws {
    guard let model = upstreamModel else {
      throw MLXBackendError.missingComponent("upstream model is not loaded")
    }
    let activeVoice = voiceOverride ?? speakerName
    // The pinned Qwen3TTS `sampleToken` ignores `GenerateParameters.seed` and draws
    // from MLX's implicit global PRNG; seed it immediately before each request.
    MLXRandom.seed(request.seed)
    let audio: MaterializedArray
    do {
      if let conditioning = reference?.byLanguage[language] {
        audio = try await model.generate(
          text: request.text, conditioning: conditioning, generationParameters: parameters)
      } else {
        audio = try await model.generate(
          text: request.text, voice: activeVoice, refAudio: nil, refText: nil,
          language: language, generationParameters: parameters)
      }
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw MLXBackendError.generationFailed(id: request.id, underlying: describeError(error))
    }
    let samples = try extractMonoSamples(audio, id: request.id)
    guard !samples.isEmpty else {
      throw MLXBackendError.emptyAudio(id: request.id, stream: false)
    }
    // The upstream whole API does not expose EOS. decodeChunk emits 1920 samples/frame.
    // The proportional reference cut can round down by one sample.
    let frameSize = MLXBackendInfo.samplesPerFrame
    let frames = samples.count / frameSize
    let expected = frames * frameSize
    guard frames > 0,
      samples.count == expected || (reference != nil && samples.count == expected + 1)
    else { throw MLXBackendError.invalidSampleCount(expected: expected, actual: samples.count) }
    let limit = min(
      generation.maxTokens, max(75, textTokenizer.encode(text: request.text).count * 6))
    lastMeasurement?.codecFrames = frames
    guard frames < limit else { throw MLXBackendError.truncated(limit: limit) }
    lastMeasurement?.eos = "inferred"
    emit(samples, sampleRate)
    mlxLog(
      "id=\(request.id) engine=upstream stream=false lang=\(request.lang)->\(language) seed=\(request.seed) "
        + "voice=\(activeVoice) frames=\(frames) frame_limit=\(limit) eos=inferred samples=\(samples.count) sampleRate=\(sampleRate) "
        + "duration_s=\(String(format: "%.3f", Double(samples.count) / Double(sampleRate))) "
        + "generate_ms=\(String(format: "%.1f", elapsedMs(since: start))) "
        + "mlx_peak_memory_mb=\(String(format: "%.1f", Double(Memory.peakMemory) / 1_000_000.0))")
  }

  // MARK: Native streaming path (upstream)

  private func generateStreaming(
    _ request: Request,
    language: String,
    parameters: GenerateParameters,
    voiceOverride: String? = nil,
    emit: @escaping @Sendable ([Float], Int) -> Void,
    start: UInt64
  ) async throws {
    guard let model = upstreamModel else {
      throw MLXBackendError.missingComponent("upstream model is not loaded")
    }
    let activeVoice = voiceOverride ?? speakerName
    try Task.checkCancellation()
    // Seed before the stream's producer task starts consuming the global MLX PRNG.
    // The benchmark runs one request at a time, so no other sampler can interleave.
    MLXRandom.seed(request.seed)
    let stream: AsyncThrowingStream<AudioGeneration, Error>
    if let conditioning = reference?.byLanguage[language] {
      stream = model.generateStream(
        text: request.text, conditioning: conditioning, generationParameters: parameters,
        streamingInterval: streaming.interval)
    } else {
      stream = model.generateStream(
        text: request.text, voice: activeVoice, refAudio: nil, refText: nil, language: language,
        generationParameters: parameters, streamingInterval: streaming.interval)
    }
    var tokenCount = 0
    var tracedIDs: [Int]? = traceCodes ? [] : nil
    defer { lastMeasurement?.firstCodebookIDs = tracedIDs }
    var lastToken: Int?
    var reportedFrames: Int?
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
        case .token(let id):
          if id != checkpoint.eosTokenID { tracedIDs?.append(id) }
          lastToken = id
          tokenCount += 1
        case .info(let info):
          reportedFrames = info.generationTokenCount
          infoSummary =
            "tokens=\(info.generationTokenCount) "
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
    try Task.checkCancellation()
    lastMeasurement?.codecFrames = reportedFrames
    guard lastToken == checkpoint.eosTokenID else {
      lastMeasurement?.eos = "missing"
      throw MLXBackendError.truncated(limit: tokenCount)
    }
    lastMeasurement?.eosTokenID = lastToken
    lastMeasurement?.eos = "observed"
    guard sampleCount > 0, chunkCount > 0 else {
      throw MLXBackendError.emptyAudio(id: request.id, stream: true)
    }
    let frames = tokenCount - 1
    let expected = frames * MLXBackendInfo.samplesPerFrame
    guard reportedFrames == frames, sampleCount == expected else {
      throw MLXBackendError.invalidSampleCount(expected: expected, actual: sampleCount)
    }
    mlxLog(
      "id=\(request.id) engine=upstream stream=true lang=\(request.lang)->\(language) seed=\(request.seed) "
        + "voice=\(activeVoice) chunks=\(chunkCount) tokens=\(frames) eos=observed samples=\(sampleCount) "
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
