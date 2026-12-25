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
  let talker =
    (root["talker_config"] as? [String: Any])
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

  let quantAny =
    (root["quantization_config"] as? [String: Any])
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
    configSampleRate: integerValue(root["sample_rate"]),
    checkpointGenerationConfig: generationConfig,
    speechTokenizerConfigSHA256: speechTokenizerSHA
  )
}
