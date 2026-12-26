import CryptoKit
import Foundation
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
  static let samplesPerFrame = 1920
}

// MARK: - Errors

public enum MLXBackendError: Error, LocalizedError, CustomStringConvertible, Sendable {
  case invalidConfiguration(String)
  case modelPathNotFound(path: String, expected: String)
  case invalidModelDirectory(path: String, reason: String)
  case unsupportedVoice(String, supported: [String])
  case unsupportedLanguage(
    String, supportedRequestLanguages: [String], checkpointLanguages: [String])
  case sampleRateMismatch(expected: Int, actual: Int)
  case modelLoadFailed(path: String, underlying: String)
  case emptyText(id: String)
  case generationFailed(id: String, underlying: String)
  case emptyAudio(id: String, stream: Bool)
  case invalidAudioShape(id: String, shape: [Int])
  case nonFiniteAudio(id: String)
  case truncated(limit: Int)
  case invalidSampleCount(expected: Int, actual: Int)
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
      return
        "unsupported voice '\(voice)' for this checkpoint; supported voices: \(supported.joined(separator: ", ")). No fallback is performed."
    case .unsupportedLanguage(let language, let supportedRequestLanguages, let checkpointLanguages):
      return
        "unsupported request language '\(language)'; supported request languages: \(supportedRequestLanguages.joined(separator: ", ")); checkpoint languages: \(checkpointLanguages.joined(separator: ", ")). No fallback is performed."
    case .sampleRateMismatch(let expected, let actual):
      return
        "sample rate mismatch: checkpoint config says \(expected) Hz but loaded model reports \(actual) Hz"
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
    case .truncated(let limit):
      return "truncated generation: reached \(limit) codec frames without EOS"
    case .invalidSampleCount(let expected, let actual):
      return "codec frame count mismatch: expected \(expected) PCM samples, received \(actual)"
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
  let fastFrameMultiplier: Int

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

struct MLXStreamingSettings: Sendable {
  let fastInitialFrames: Int
  let interval: Double
  let chunkFrames: Int
  let fastSteadyFrames: Int?

  init(_ config: [String: String]) throws {
    interval = try configDouble(
      config, "streaming_interval", default: MLXBackendInfo.defaultStreamingInterval)
    guard interval > 0, interval * 12.5 < Double(Int.max) else {
      throw MLXBackendError.invalidConfiguration("streaming_interval must be > 0 seconds")
    }
    chunkFrames = max(1, Int(interval * 12.5))
    if let raw = config["fast_steady_frames"] {
      guard let frames = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
        (1...32).contains(frames)
      else {
        throw MLXBackendError.invalidConfiguration("fast_steady_frames must be an integer in 1...32")
      }
      fastSteadyFrames = frames
    } else {
      fastSteadyFrames = nil
    }
    if let value = config["fast_initial_frames"] {
      guard fastSteadyFrames != nil else {
        throw MLXBackendError.invalidConfiguration("fast_initial_frames requires fast_steady_frames")
      }
      guard let count = Int(value.trimmingCharacters(in: .whitespacesAndNewlines)),
        (1...64).contains(count)
      else {
        throw MLXBackendError.invalidConfiguration("fast_initial_frames must be an integer in 1...64")
      }
      fastInitialFrames = count
    } else {
      fastInitialFrames = 8
    }
  }

  func validate(stream: Bool) throws {
    guard stream || fastSteadyFrames == nil else {
      throw MLXBackendError.invalidConfiguration("fast_steady_frames requires --stream")
    }
  }

  /// Counts exclude decoder reference priming. Switch only after a complete
  /// initial chunk so a chunk crossing the threshold is never split.
  func nextFastChunk(decoded: Int, generated: Int, final: Bool = false) -> Range<Int>? {
    let target = decoded < fastInitialFrames ? chunkFrames : (fastSteadyFrames ?? chunkFrames)
    guard generated > decoded, final || generated - decoded >= target else { return nil }
    return decoded..<generated
  }
}

// MARK: - Checkpoint probe

/// Values read from the local checkpoint files, before/without relying on the runtime.
struct CheckpointProbe {
  let configSHA256: String
  let generationConfigSHA256: String?
  let ttsModelType: String
  let ttsModelSize: String
  let quantizationDescription: String
  let quantizationBits: Int?
  let quantizationGroupSize: Int?
  let voiceMap: [String: Int]
  let languageMap: [String: Int]
  let dialectMap: [String: String]
  let eosTokenID: Int
  let hiddenSize: Int
  let configSampleRate: Int?
  let checkpointGenerationConfig: [String: String]
  let speechTokenizerConfigSHA256: String?
}

struct ParsedVoice {
  let speaker: String
  let instruction: String?
}

/// CustomVoice accepts `voice` as `"Speaker"` or `"Speaker, instruction"`; the speaker
/// part is validated against the checkpoint's `spk_id` table by the factory.
func parseVoice(_ raw: String) -> ParsedVoice {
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

func sha256Hex(_ data: Data) -> String {
  SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func integerValue(_ any: Any?) -> Int? {
  if let number = any as? NSNumber { return number.intValue }
  if let array = any as? [Int] { return array.first }
  if let dict = any as? [String: Any] {
    for key in ["intValue", "int_value", "value", "id"] {
      if let number = dict[key] as? NSNumber { return number.intValue }
    }
  }
  return nil
}

func probeCheckpoint(_ directory: URL) throws -> CheckpointProbe {
  let configURL = directory.appendingPathComponent("config.json")
  guard let configData = try? Data(contentsOf: configURL) else {
    throw MLXBackendError.invalidModelDirectory(
      path: directory.path, reason: "cannot read config.json")
  }
  guard let root = try? JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
    throw MLXBackendError.invalidModelDirectory(
      path: directory.path, reason: "config.json is not a JSON object")
  }
  guard root["model_type"] as? String == "qwen3_tts",
    root["tokenizer_type"] as? String == "qwen3_tts_tokenizer_12hz",
    let talker = root["talker_config"] as? [String: Any],
    let hiddenSize = talker["hidden_size"] as? Int,
    let eosTokenID = talker["codec_eos_token_id"] as? Int,
    let vocab = talker["vocab_size"] as? Int, vocab == 3072,
    (2048..<vocab).contains(eosTokenID),
    talker["num_code_groups"] as? Int == 16
  else {
    throw MLXBackendError.invalidModelDirectory(
      path: directory.path, reason: "expected a Qwen3-TTS 12 Hz checkpoint with 16 code groups")
  }

  var voiceMap: [String: Int] = [:]
  if let rawVoices = talker["spk_id"] as? [String: Any] {
    for (key, value) in rawVoices {
      if let id = integerValue(value), (0..<vocab).contains(id) { voiceMap[key] = id }
    }
  }
  var languageMap: [String: Int] = [:]
  if let rawLanguages = talker["codec_language_id"] as? [String: Any] {
    for (key, value) in rawLanguages {
      if let id = integerValue(value), (0..<vocab).contains(id) { languageMap[key] = id }
    }
  }
  let dialectMap = (talker["spk_is_dialect"] as? [String: Any] ?? [:])
    .compactMapValues { $0 as? String }
  guard dialectMap.values.allSatisfy({ languageMap[$0] != nil }) else {
    throw MLXBackendError.invalidModelDirectory(
      path: directory.path, reason: "spk_is_dialect points to an unknown codec_language_id")
  }

  let quantAny =
    root["quantization"] as? [String: Any]
    ?? root["quantization_config"] as? [String: Any]
  var quantBits: Int?
  var quantGroup: Int?
  var quantMode: String?
  if let quant = quantAny {
    quantBits = integerValue(quant["bits"])
    quantGroup = integerValue(quant["group_size"])
    quantMode = quant["mode"] as? String
    guard let bits = quantBits, [4, 8].contains(bits),
      let groupSize = quantGroup, [32, 64, 128].contains(groupSize),
      quantMode ?? "affine" == "affine"
    else {
      throw MLXBackendError.invalidModelDirectory(
        path: directory.path, reason: "expected 4-bit or 8-bit affine quantization")
    }
    if let other = root["quantization_config"] as? [String: Any],
      integerValue(other["bits"]) != bits || integerValue(other["group_size"]) != groupSize
        || (other["mode"] as? String ?? "affine") != "affine"
    {
      throw MLXBackendError.invalidModelDirectory(
        path: directory.path, reason: "quantization and quantization_config disagree")
    }
  }
  let quantization: String
  if let bits = quantBits {
    let mode = quantMode ?? "affine"
    let group = quantGroup.map { ", group_size=\($0)" } ?? ""
    quantization = "\(bits)bit \(mode) (bits=\(bits)\(group), mode=\(mode))"
  } else {
    quantization = "unquantized"
  }

  var generationConfig: [String: String] = [:]
  let generationURL = directory.appendingPathComponent("generation_config.json")
  var generationSHA: String?
  if let data = try? Data(contentsOf: generationURL) {
    generationSHA = sha256Hex(data)
    if let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
      for (key, value) in object {
        if let number = value as? NSNumber {
          generationConfig[key] = number.stringValue
        } else if let string = value as? String {
          generationConfig[key] = string
        }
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
    dialectMap: dialectMap,
    eosTokenID: eosTokenID,
    hiddenSize: hiddenSize,
    configSampleRate: integerValue(root["sample_rate"]),
    checkpointGenerationConfig: generationConfig,
    speechTokenizerConfigSHA256: speechTokenizerSHA
  )
}
