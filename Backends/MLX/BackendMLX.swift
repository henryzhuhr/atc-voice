import CryptoKit
import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS
import VoiceBench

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

  init(
    fastEngine: FastQwen3TTSEngine?,
    upstreamModel: (any SpeechGenerationModel)?,
    sampleRate: Int,
    voicePrompt: String,
    speakerName: String,
    instructionText: String?,
    generation: MLXGenerationSettings,
    streamingInterval: Double,
    checkpointLanguages: [String],
    modelID: String,
    metadata: [String: String]
  ) {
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
      mlxLog(
        "id=\(request.id) engine=fast stream=\(request.stream) lang=\(request.lang)->\(language) "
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
    mlxLog(
      "id=\(request.id) engine=upstream stream=false lang=\(request.lang)->\(language) seed=\(request.seed) "
        + "voice=\(activeVoice) samples=\(samples.count) sampleRate=\(sampleRate) "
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
    guard sampleCount > 0, chunkCount > 0 else {
      throw MLXBackendError.emptyAudio(id: request.id, stream: true)
    }
    mlxLog(
      "id=\(request.id) stream=true lang=\(request.lang)->\(language) seed=\(request.seed) "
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
