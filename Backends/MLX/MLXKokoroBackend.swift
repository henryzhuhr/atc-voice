import Foundation
import KokoroText
import MLX
import MLXAudioCore
import MLXAudioTTS
import VoiceBench

/// The pinned model accepts precomputed IPA and materializes a single waveform.
/// Its generateStream wrapper waits for the same waveform before yielding.
package final class MLXKokoroBackend: SpeechBackend, BenchmarkDiagnostics {
  private struct Metrics: Encodable {
    let sampleID: String
    let voice: String
    var phonetics: KokoroPhonetics?
    var tokenCount: Int?
    var styleRow: Int?
    var styleSHA256: String?
    var tokenIDs: [Int32]?
    var tokenDurations: [Int32]?
    var frameCount: Int?
    var sampleCount: Int?
    var g2pMs: Double?
    var generateMs: Double?
    var pcmMs: Double?
    var mlxActiveBytes: Int?
    var mlxCacheBytes: Int?
    var mlxPeakBytes: Int?
  }

  private let model: KokoroModel
  private let phonemizer: KokoroPhonemizer
  private let voice: String
  private let voicesDir: URL
  private let voices: [String]
  private let preset: MaterializedArray
  private let styleRow: KokoroStyleRow
  private var lastMeasurement: Metrics?
  package let metadata: [String: String]

  private static func loadVoice(
    _ voice: String, in directory: URL, choices: [String], row: KokoroStyleRow
  ) throws -> (preset: MaterializedArray, digest: String, dtype: String) {
    guard choices.contains(voice) else {
      throw MLXBackendError.unsupportedVoice(voice, supported: choices)
    }
    let data = try Data(contentsOf: directory.appendingPathComponent("\(voice).safetensors"))
    guard let table = try MLX.loadArrays(data: data)["voice"],
      table.shape == [510, 1, 256] || table.shape == [510, 256],
      table.asArray(Float.self).allSatisfy(\.isFinite)
    else {
      throw MLXBackendError.invalidModelDirectory(
        path: directory.path, reason: "invalid Kokoro voice table for \(voice)")
    }
    let values = table.asType(.float32).reshaped([510, 256])
    // Pinned MLX indexes refAudio by token count. A prepended row gives
    // indices 1...510 access to upstream rows 0...509, including the last.
    let aligned = row == .official ? concatenated([values[0..<1], values], axis: 0) : values
    return (aligned.materialized(), sha256Hex(data), String(describing: table.dtype))
  }

  init(config: [String: String], lexicons: KokoroPhonemizer.Lexicons = .benchmark) async throws {
    let start = DispatchTime.now().uptimeNanoseconds
    let supported: Set<String> = [
      "model", "model_path", "voice", "pronunciation", "cache_limit_mb", "speed", "style_row",
      "voices_dir",
    ]
    for (key, value) in config where !supported.contains(key) || nonEmpty(value) == nil {
      throw MLXBackendError.invalidConfiguration("unknown or empty Kokoro option '\(key)'")
    }
    guard let pronunciation = KokoroPronunciation(rawValue: config["pronunciation"] ?? "atc")
    else {
      throw MLXBackendError.invalidConfiguration("Kokoro pronunciation must be original|atc|sandhi")
    }
    let cacheLimitMB = try configInt(config, "cache_limit_mb", default: 256)
    guard (0...(Int.max / 1_048_576)).contains(cacheLimitMB) else {
      throw MLXBackendError.invalidConfiguration("invalid cache_limit_mb")
    }
    let speed = try configFloat(config, "speed", default: 1)
    guard speed.isFinite, speed > 0 else {
      throw MLXBackendError.invalidConfiguration("invalid Kokoro speed")
    }
    let path = config["model_path"] ?? ".local/demo-models/kokoro-82m-bf16"
    let source = try MLXModelSource(config: ["model_path": path], env: [:])
    let directory = source.directory
    let voicesDir = nonEmpty(config["voices_dir"]).map(expandPath)
      ?? directory.appendingPathComponent("voices")
    let voices = try FileManager.default.contentsOfDirectory(atPath: voicesDir.path)
      .filter { $0.hasSuffix(".safetensors") }
      .map { String($0.dropLast(".safetensors".count)) }.sorted()
    let voice = config["voice"] ?? "zm_yunxi"
    self.voicesDir = voicesDir
    self.voices = voices

    let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    guard let root = try JSONSerialization.jsonObject(with: configData) as? [String: Any],
      (root["model_type"] as? String ?? "kokoro") == "kokoro",
      root["n_token"] as? Int == 178, root["hidden_dim"] as? Int == 512,
      root["style_dim"] as? Int == 128,
      let vocab = root["vocab"] as? [String: Int], !vocab.isEmpty,
      vocab.values.allSatisfy({ (1..<178).contains($0) }),
      let decoder = root["istftnet"] as? [String: Any],
      decoder["upsample_rates"] as? [Int] == [10, 6],
      decoder["gen_istft_hop_size"] as? Int == 5,
      root["quantization"] == nil, root["quantization_config"] == nil
    else {
      throw MLXBackendError.invalidModelDirectory(
        path: directory.path, reason: "expected an unquantized Kokoro 82M v1 config")
    }
    // This local checkpoint is named bf16 but stores F32 tensors. Report the file headers.
    let weights = try weightHeaders(in: directory)
    let dtypes = Set(weights.values.map(\.dtype))
    guard weights.count == 548, dtypes.isSubset(of: ["F32", "F16", "BF16"]),
      weights["text_encoder.embedding.weight"]?.shape == [178, 512],
      weights["bert_encoder.weight"]?.shape == [512, 768],
      weights["predictor.duration_proj.linear_layer.weight"]?.shape == [50, 512],
      weights["decoder.generator.conv_post.weight_v"]?.shape == [22, 128, 7]
    else {
      throw MLXBackendError.invalidModelDirectory(
        path: directory.path, reason: "incomplete or incompatible Kokoro 82M v1 weights")
    }
    self.voice = voice
    guard let row = KokoroStyleRow(rawValue: config["style_row"] ?? "legacy") else {
      throw MLXBackendError.invalidConfiguration("Kokoro style_row must be legacy|official")
    }
    self.styleRow = row
    let selected = try Self.loadVoice(voice, in: voicesDir, choices: voices, row: row)
    self.preset = selected.preset
    let bundled = vocab["ㄅ"] != nil || FileManager.default.fileExists(
      atPath: directory.appendingPathComponent("lexicon-zh.txt").path)
    self.phonemizer = try KokoroPhonemizer(
      vocab: vocab.mapValues { Int32($0) }, lexicons: bundled ? .local(directory) : lexicons,
      pronunciation: pronunciation)
    if cacheLimitMB > 0 { Memory.cacheLimit = cacheLimitMB * 1_048_576 }
    let model = try await KokoroModel.fromModelDirectory(directory, textProcessor: nil)
    model.speed = speed
    guard model.sampleRate == MLXBackendInfo.expectedSampleRate else {
      throw MLXBackendError.sampleRateMismatch(
        expected: MLXBackendInfo.expectedSampleRate, actual: model.sampleRate)
    }
    self.model = model
    self.metadata = [
      "backend": MLXBackendInfo.backendName,
      "runtime": "swift-mlx-native",
      "engine": "KokoroModel.generateWithDurations",
      "tts_model_type": "kokoro",
      "tts_model_size": "82M",
      "model_id": source.id,
      "model_revision": source.revision,
      "model_revision_source": source.revisionSource,
      "model_path": directory.path,
      "model_config_sha256": sha256Hex(configData),
      "checkpoint_dtype": dtypes.sorted().joined(separator: ","),
      "checkpoint_tensor_count": String(weights.count),
      "quantization": "unquantized",
      "voice": voice,
      "voices_dir": voicesDir.path,
      "voice_sha256": selected.digest,
      "style_row": row.rawValue,
      "voice_dtype": selected.dtype,
      "voices_supported": voices.joined(separator: ","),
      "pronunciation": pronunciation.rawValue,
      "language": "zh-CN,en-US",
      "segmentation": "whole",
      "trim_silence": "false",
      "native_streaming": "false",
      "delivery_mode": "whole",
      "sample_rate": String(model.sampleRate),
      "channels": "1",
      "speed": String(model.speed),
      "seed_mechanism": "MLXRandom.seed(request.seed) before Kokoro vocoder noise generation",
      "seed_reset_per_request": "true",
      "toolchain": MLXBackendInfo.toolchain,
      "package_revision": MLXBackendInfo.mlxAudioSwiftRevision,
      "mlx_swift_revision": MLXBackendInfo.mlxSwiftRevision,
      "mlx_default_device": Device.defaultDevice().deviceType.rawValue,
      "cache_limit_bytes_effective": String(Memory.cacheLimit),
      "cache_limit_mb": String(cacheLimitMB),
      "mlx_load_peak_bytes": String(Memory.peakMemory),
      "load_seconds": String(elapsedMs(since: start) / 1000),
    ]
  }

  package func encodeLastMeasurement() throws -> Data? {
    guard let lastMeasurement else { return nil }
    return try JSONEncoder().encode(lastMeasurement)
  }

  package func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void) async throws {
    try await generate(request, voice: self.voice, emit: emit)
  }

  package func generate(
    _ request: Request, voice: String, emit: @escaping @Sendable ([Float], Int) -> Void
  ) async throws {
    lastMeasurement = Metrics(sampleID: request.id, voice: voice)
    guard !request.stream else {
      throw MLXBackendError.invalidConfiguration("MLX Kokoro supports whole sentences only")
    }
    let languages = ["zh-CN", "en-US"]
    guard languages.contains(request.lang) else {
      throw MLXBackendError.unsupportedLanguage(
        request.lang, supportedRequestLanguages: languages, checkpointLanguages: languages)
    }
    Memory.peakMemory = 0
    defer {
      let snapshot = Memory.snapshot()
      lastMeasurement?.mlxActiveBytes = snapshot.activeMemory
      lastMeasurement?.mlxCacheBytes = snapshot.cacheMemory
      lastMeasurement?.mlxPeakBytes = snapshot.peakMemory
    }
    let start = DispatchTime.now().uptimeNanoseconds
    let report = phonemizer.analyze(request.text, language: request.lang)
    lastMeasurement?.phonetics = report
    let tokens = try phonemizer.validatedTokens(report) {
      MLXBackendError.generationFailed(id: request.id, underlying: $0)
    }
    lastMeasurement?.tokenCount = tokens.count
    lastMeasurement?.g2pMs = elapsedMs(since: start)
    let preset = voice == self.voice
      ? self.preset
      : try Self.loadVoice(voice, in: voicesDir, choices: voices, row: styleRow).preset
    // The upstream loader clamps missing rows to the last style. Match Core AI's strict lookup.
    guard let row = styleRow.index(for: tokens.count), tokens.count < preset.shape[0] else {
      throw MLXBackendError.generationFailed(
        id: request.id, underlying: "missing Kokoro style row \(tokens.count) for \(voice)")
    }
    lastMeasurement?.styleRow = row
    lastMeasurement?.tokenIDs = tokens
    lastMeasurement?.styleSHA256 = preset[tokens.count].asArray(Float.self).withUnsafeBytes {
      sha256Hex(Data($0))
    }
    let inferStart = DispatchTime.now().uptimeNanoseconds
    MLXRandom.seed(request.seed)
    let result = try await model.generateWithDurations(
      text: report.phonemes, voice: voice, refAudio: preset, refText: nil,
      language: request.lang, generationParameters: model.defaultGenerationParameters)
    lastMeasurement?.generateMs = elapsedMs(since: inferStart)
    try Task.checkCancellation()
    let pcmStart = DispatchTime.now().uptimeNanoseconds
    let durations = result.durations.asArray(Int32.self)
    lastMeasurement?.tokenDurations = durations
    guard result.phonemes == report.phonemes, durations.count == tokens.count + 2,
      durations.allSatisfy({ $0 > 0 })
    else {
      throw MLXBackendError.generationFailed(
        id: request.id, underlying: "Kokoro phoneme or duration mismatch")
    }
    let frames = durations.reduce(0) { $0 + Int($1) }
    let samples = result.audio.asArray(Float.self)
    lastMeasurement?.frameCount = frames
    lastMeasurement?.sampleCount = samples.count
    lastMeasurement?.pcmMs = elapsedMs(since: pcmStart)
    // Predictor doubles the frame count, followed by 10x and 6x upsampling and iSTFT hop 5.
    let expected = frames * 600
    guard samples.count == expected else {
      throw MLXBackendError.invalidSampleCount(expected: expected, actual: samples.count)
    }
    guard samples.allSatisfy(\.isFinite) else {
      throw MLXBackendError.nonFiniteAudio(id: request.id)
    }
    emit(samples, model.sampleRate)
  }
}
