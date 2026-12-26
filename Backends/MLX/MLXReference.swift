import AVFoundation
import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS

/// Explicit conditioning prevents falling through to unconditioned speech if the encoder is missing.
struct MLXReference {
  typealias Conditioning = Qwen3TTSModel.Qwen3TTSReferenceConditioning
  let text: String
  let byLanguage: [String: Conditioning]
  // Only the codec language ID changes between requests.
  let speechCodes: MaterializedArray
  let textTokenIDs: MaterializedArray
  let metadata: [String: String]

  static func normalized(_ text: String) -> String {
    text.lowercased().unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }
      .map(String.init).joined()
  }

  /// The upstream model owns both encoders. Only materialized conditioning escapes
  /// this scope, so the full model is released before loading the Fast weights.
  static func prepareForFast(
    directory: URL, path: String, text: String, probe: CheckpointProbe
  ) async throws -> Self {
    let model = try await Qwen3TTSModel.fromModelDirectory(directory)
    return try Self(path: path, text: text, model: model, probe: probe)
  }

  init(path: String, text: String, model: Qwen3TTSModel, probe: CheckpointProbe) throws {
    let start = DispatchTime.now().uptimeNanoseconds
    let before = Memory.activeMemory
    let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath).standardizedFileURL
    let source = try AVAudioFile(forReading: url)
    guard source.processingFormat.channelCount == 1,
      source.processingFormat.sampleRate == Double(model.sampleRate),
      source.length >= MLXBackendInfo.samplesPerFrame, source.length <= UInt32.max,
      !Self.normalized(text).isEmpty
    else {
      throw MLXBackendError.invalidConfiguration(
        "Base requires mono \(model.sampleRate) Hz audio of at least one codec frame and a transcript"
      )
    }
    let (_, audio) = try loadAudioArray(from: url)
    let samples = audio.asArray(Float.self)
    guard samples.count == source.length, samples.allSatisfy({ $0.isFinite }),
      samples.contains(where: { abs($0) > 0.001 })
    else {
      throw MLXBackendError.invalidConfiguration("incomplete, silent or non-finite ref_audio")
    }

    var conditions: [String: Conditioning] = [:]
    for language in MLXSpeechBackend.requestLanguageMap.values.sorted() {
      let result = try model.prepareReferenceConditioning(
        refAudio: audio, refText: text, language: language)
      guard let languageID = probe.languageMap[language.lowercased()],
        result.codecLanguageID == languageID, let speaker = result.speakerEmbedding,
        speaker.size == probe.hiddenSize, speaker.asArray(Float.self).allSatisfy({ $0.isFinite }),
        result.referenceSpeechCodes.shape.prefix(2).elementsEqual([1, 16]),
        result.referenceSpeechCodes.ndim == 3, result.referenceSpeechCodes.dim(2) > 0,
        result.referenceTextTokenIDs.ndim == 2, result.referenceTextTokenIDs.dim(0) == 1,
        result.referenceTextTokenIDs.size > 0
      else {
        throw MLXBackendError.missingComponent(
          "invalid Base conditioning for \(language): expected a speaker embedding, 16 codebooks, transcript and language ID"
        )
      }
      conditions[language] = result
    }
    guard let first = conditions.values.first else {
      throw MLXBackendError.missingComponent("empty Base conditioning")
    }
    let codes = first.referenceSpeechCodes.asArray(Int32.self)
    guard codes.allSatisfy({ (0..<2048).contains($0) }) else {
      throw MLXBackendError.missingComponent("out-of-range Base reference speech codes")
    }
    self.byLanguage = conditions
    self.speechCodes = first.referenceSpeechCodes
    self.textTokenIDs = first.referenceTextTokenIDs
    self.text = text
    self.metadata = [
      "reference_audio_path": url.path,
      "reference_audio_sha256": sha256Hex(try Data(contentsOf: url)),
      "reference_text_sha256": sha256Hex(Data(text.utf8)),
      "reference_audio_samples": String(samples.count),
      "reference_text_tokens": String(first.referenceTextTokenIDs.size),
      "reference_speech_codes_shape": String(describing: first.referenceSpeechCodes.shape),
      "reference_speech_codes_sha256": codes.withUnsafeBytes { sha256Hex(Data($0)) },
      "reference_embedding_size": String(probe.hiddenSize),
      "reference_preparation_ms": String(format: "%.3f", elapsedMs(since: start)),
      "reference_mlx_active_bytes_delta": String(Memory.activeMemory - before),
      "reference_preparation": "during load, one audio context reused for Chinese and English",
    ]
  }
}
