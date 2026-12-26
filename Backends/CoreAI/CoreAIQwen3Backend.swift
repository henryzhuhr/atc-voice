import CoreAI
import Foundation
import VoiceBench

// MARK: - Config & Metrics

struct CoreAIQwen3Config: Decodable {
  struct Dialect: Decodable {
    let name: String?

    init(from decoder: Decoder) throws {
      let value = try decoder.singleValueContainer()
      if (try? value.decode(Bool.self)) == false {
        name = nil
      } else {
        name = try value.decode(String.self)
      }
    }
  }

  let exportVersion: Int?
  // Early v3 bundles predate the mixed-precision option and are all FP32 predictors.
  let predictorPrecision: String?
  let predictorFused: Bool?
  let decoderBuckets: [Int]?
  let spkIsDialect: [String: Dialect]
  let imStartTokenId: Int32
  let imEndTokenId: Int32
  let ttsBosTokenId: Int32
  let ttsEosTokenId: Int32
  let ttsPadTokenId: Int32
  let codecBosId: Int32
  let codecEosTokenId: Int32
  let codecPadId: Int32
  let codecThinkId: Int32
  let codecNothinkId: Int32
  let codecThinkBosId: Int32
  let codecThinkEosId: Int32
  let vocabSize: Int
  let cpVocabSize: Int
  let spkId: [String: Int32]
  let codecLanguageId: [String: Int32]

  enum CodingKeys: String, CodingKey {
    case exportVersion = "export_version"
    case predictorPrecision = "predictor_precision"
    case predictorFused = "predictor_fused"
    case decoderBuckets = "decoder_buckets"
    case spkIsDialect = "spk_is_dialect"
    case imStartTokenId = "im_start_token_id"
    case imEndTokenId = "im_end_token_id"
    case ttsBosTokenId = "tts_bos_token_id"
    case ttsEosTokenId = "tts_eos_token_id"
    case ttsPadTokenId = "tts_pad_token_id"
    case codecBosId = "codec_bos_id"
    case codecEosTokenId = "codec_eos_token_id"
    case codecPadId = "codec_pad_id"
    case codecThinkId = "codec_think_id"
    case codecNothinkId = "codec_nothink_id"
    case codecThinkBosId = "codec_think_bos_id"
    case codecThinkEosId = "codec_think_eos_id"
    case vocabSize = "vocab_size"
    case cpVocabSize = "cp_vocab_size"
    case spkId = "spk_id"
    case codecLanguageId = "codec_language_id"
  }

  func validate() throws {
    guard exportVersion == 3 else {
      throw CoreAIBackendError.invalidOutput(
        "Qwen3 requires strict attention weights and protected predictor residuals. Rebuild the legacy bundle with "
          + ".local/coreai/.venv/bin/python tools/coreai/export_qwen3.py --attention-only "
          + "--out-dir .local/coreai/qwen3-v3-mixed")
    }
    guard ["fp32", "mixed"].contains(predictorPrecision ?? "fp32"),
      vocabSize == 3072, cpVocabSize == 2048,
      (cpVocabSize..<vocabSize).contains(Int(codecEosTokenId)),
      [ttsPadTokenId, ttsBosTokenId, ttsEosTokenId].allSatisfy({ (0..<151936).contains($0) })
    else {
      throw CoreAIBackendError.invalidOutput("Incompatible Qwen3 0.6B configuration")
    }
  }

  func speakerID(_ speaker: String) throws -> Int32 {
    guard let id = spkId[speaker.lowercased()] else {
      throw CoreAIBackendError.invalidOutput(
        "Unknown Qwen3 speaker '\(speaker)'. Available: \(spkId.keys.sorted().joined(separator: ", "))"
      )
    }
    return id
  }

  func languageID(_ language: String, speaker: String) throws -> Int32? {
    let key: String
    switch language.lowercased() {
    case "zh", "zh-cn": key = "chinese"
    case "en", "en-us": key = "english"
    default: key = language.lowercased()
    }
    guard key == "auto" || codecLanguageId[key] != nil else {
      throw CoreAIBackendError.invalidOutput("Unknown Qwen3 language '\(language)'")
    }
    // The local MLX CustomVoice implementation uses a preset's dialect for both languages.
    if let dialect = spkIsDialect[speaker.lowercased()]?.name {
      guard let id = codecLanguageId[dialect] else {
        throw CoreAIBackendError.invalidOutput("Unknown Qwen3 dialect '\(dialect)'")
      }
      return id
    }
    return codecLanguageId[key]
  }

  /// Each step adds the indicated text and codec embeddings. The ChatML role has text only.
  func prompt(
    role: [Int32], text: [Int32], speakerID: Int32, languageID: Int32?
  ) throws -> [(text: Int32, codec: Int32?)] {
    guard role == [imStartTokenId, 77091, 198], !text.isEmpty, !text.contains(imEndTokenId),
      !text.contains(imStartTokenId)
    else {
      throw CoreAIBackendError.invalidOutput("Invalid Qwen3 ChatML role or text tokens")
    }
    var pairs: [(text: Int32, codec: Int32?)] = role.map { ($0, nil) }
    let prefix =
      languageID.map { [codecThinkId, codecThinkBosId, $0, codecThinkEosId] }
      ?? [codecNothinkId, codecThinkBosId, codecThinkEosId]
    pairs += (prefix + [speakerID]).map { (ttsPadTokenId, $0) }
    pairs.append((ttsBosTokenId, codecPadId))
    pairs += (text + [ttsEosTokenId]).map { ($0, codecPadId) }
    pairs.append((ttsPadTokenId, codecBosId))
    return pairs
  }
}

public struct CoreAIQwen3Metrics: Codable, Sendable {
  public let computePreference: String
  public let talkerPreference: String
  public let predictorPreference: String
  public let decoderPreference: String
  public let speaker: String
  public let speakerID: Int32
  public let codecLanguageID: Int32?
  public let textTokenIDs: [Int32]?
  public let chatTextTokenIDs: [Int32]?
  public let firstCodebookIDs: [Int32]?
  public let codecCodes: [[Int32]]?
  public let textTokens: Int
  public let promptTokens: Int
  public let frameLimit: Int
  public let firstFrame: [Int32]
  public let lastPrimaryCode: Int32
  public let eosReached: Bool
  public let decoderBucket: Int
  public let talkerDecodeMs: Double
  public let predictorMs: Double
  public let deviceArchitecture: String
  public let specializeTalkerMs: Double
  public let specializeCPMs: Double
  public let specializeDecMs: Double
  public let prefillMs: Double
  public let arMs: Double
  public let arFrames: Int
  public let msPerFrame: Double
  public let speechDecMs: Double
  public let totalMs: Double
  public let audioSec: Double
  public let rtf: Double
  public let peakAbs: Float
  public let allFinite: Bool
}

// MARK: - Seeded SplitMix64 and inverse-CDF Gumbel sampling

struct Qwen3SeededRNG {
  private var state: UInt64
  init(seed: UInt64) { self.state = seed }
  mutating func nextU64() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
  mutating func nextUniform() -> Float {
    let u = Double(nextU64() >> 11) / Double(1 << 53)
    return Float(max(1e-7, min(1.0 - 1e-7, u)))
  }
  mutating func nextGumbel() -> Float {
    let u = nextUniform()
    return -log(-log(u))
  }
}

struct Qwen3Decoding {
  static let standardBuckets = [32, 64, 128]
  static let longBuckets = standardBuckets + [192]
  let decoderBuckets: [Int]
  let temperature: Float
  let topK: Int
  let repetitionPenalty: Float
  let maxTokens: Int

  init(
    temperature: Float, topK: Int, repetitionPenalty: Float, maxTokens: Int,
    decoderBuckets: [Int] = Qwen3Decoding.standardBuckets
  ) throws {
    guard decoderBuckets == Self.standardBuckets || decoderBuckets == Self.longBuckets,
      let maximum = decoderBuckets.last
    else {
      throw CoreAIBackendError.invalidOutput("Unsupported Qwen3 decoder buckets \(decoderBuckets)")
    }
    guard (1...maximum).contains(maxTokens) else {
      let hint = maximum == 128 ? " Rebuild the speech decoder with --decoder-only for 192." : ""
      throw CoreAIBackendError.invalidOutput(
        "Qwen3 max_tokens=\(maxTokens) outside this decoder's range 1...\(maximum).\(hint)")
    }
    guard temperature.isFinite, temperature >= 0, (0...2049).contains(topK),
      repetitionPenalty.isFinite, repetitionPenalty > 0
    else {
      throw CoreAIBackendError.invalidOutput(
        "Qwen3 requires finite temperature >= 0, topK 0...2049 and repetitionPenalty > 0"
      )
    }
    self.decoderBuckets = decoderBuckets
    self.temperature = temperature
    self.topK = topK
    self.repetitionPenalty = repetitionPenalty
    self.maxTokens = maxTokens
  }

  func frameLimit(promptCount: Int, capacity: Int) throws -> Int {
    guard promptCount > 0, promptCount < capacity else {
      throw CoreAIBackendError.invalidOutput(
        "Invalid Qwen3 prompt or no remaining KV capacity: \(promptCount)/\(capacity)")
    }
    // The logits after the last legal KV write can still signal EOS.
    return min(maxTokens, capacity - promptCount)
  }

  func sample(
    logits: [Float], codecCount: Int, eos: Int32, seen: Set<Int>, rng: inout Qwen3SeededRNG
  ) throws -> Int32 {
    // Only speech codes and EOS are valid. Keep EOS eligible even outside top-k, as in MLX.
    var scores = Array(logits.prefix(codecCount))
    scores.append(logits[Int(eos)])
    if repetitionPenalty != 1 {
      for token in seen {
        let score = scores[token]
        scores[token] = score < 0 ? score * repetitionPenalty : score / repetitionPenalty
      }
    }
    guard scores.allSatisfy(\.isFinite) else {
      throw CoreAIBackendError.invalidOutput("Non-finite Qwen3 logits")
    }
    var best = 0
    if temperature == 0 {
      for i in scores.indices where scores[i] > scores[best] {
        best = i
      }
    } else {
      var indices = Array(scores.indices)
      if topK > 0 && topK < scores.count {
        indices.sort { scores[$0] > scores[$1] }
        indices.removeSubrange(topK...)
        if !indices.contains(codecCount) { indices.append(codecCount) }
      }
      var maximum = -Float.infinity
      for i in indices {
        let score = scores[i] + temperature * rng.nextGumbel()
        guard score.isFinite else {
          throw CoreAIBackendError.invalidOutput("Non-finite Qwen3 sampling score")
        }
        if score > maximum {
          best = i
          maximum = score
        }
      }
    }
    return best == codecCount ? eos : Int32(best)
  }

  func shouldStop(
    next: Int32, eos: Int32, frames: [[Int32]], promptCount: Int, capacity: Int
  ) throws -> Bool {
    if next == eos { return true }
    let position = promptCount + frames.count
    guard frames.count < maxTokens, position < capacity else {
      let limit = position >= capacity ? "KV capacity" : "frame limit"
      throw CoreAIBackendError.invalidOutput(
        "Qwen3 truncated without EOS at \(limit): frames=\(frames.count), prompt=\(promptCount), "
          + "first=\(frames.first ?? []), next=\(next)")
    }
    return false
  }

  static func validateResidual(_ codes: [Int32], primary: Int32, frame: Int, vocab: Int) throws {
    // With overflowed FP16 logits the observed auto result was fifteen -1s.
    // CPU returned fifteen zeros, which would otherwise pass a range check.
    guard codes.count == 15, codes.contains(where: { $0 != 0 }),
      codes.allSatisfy({ (0..<vocab).contains(Int($0)) })
    else {
      throw CoreAIBackendError.invalidOutput(
        "Invalid Qwen3 residual codes at frame \(frame), code0=\(primary), residual=\(codes)")
    }
  }

  func decoderInput(_ frames: [[Int32]]) throws -> (codes: [Int32], bucket: Int) {
    guard !frames.isEmpty, frames.allSatisfy({ $0.count == 16 }),
      frames.count <= maxTokens, let bucket = decoderBuckets.first(where: { $0 >= frames.count })
    else {
      throw CoreAIBackendError.invalidOutput(
        "Invalid Qwen3 decoder input: \(frames.count) frames, expected 1...\(maxTokens) x 16 codes")
    }
    var codes = [Int32](repeating: 0, count: 16 * bucket)
    for (t, frame) in frames.enumerated() {
      for q in frame.indices { codes[q * bucket + t] = frame[q] }
    }
    return (codes, bucket)
  }
}

// MARK: - Native Core AI Qwen3-TTS 0.6B Backend

public final class CoreAIQwen3Backend: SpeechBackend, @unchecked Sendable {
  public let metadata: [String: String]
  public let sampleRate = 24000
  public let preference: CoreAIComputePreference
  public let specializeTalkerMs: Double
  public let specializeCPMs: Double
  public let specializeDecMs: Double

  private let speaker: String
  private let decoding: Qwen3Decoding
  private let traceCodes: Bool
  private let talkerPreference: CoreAIComputePreference
  private let predictorPreference: CoreAIComputePreference
  private let decoderPreference: CoreAIComputePreference
  private let config: CoreAIQwen3Config
  private let tokenizer: CoreAIQwen3Tokenizer
  private let talkerModel: CoreAIFunctions
  private let cpModel: CoreAIFunctions
  private let decModel: CoreAIFunctions
  private let textProjData: Data
  private let codecEmbeds: [Float]
  private let kName: String
  private let vName: String
  private let hiddenDim = 1024
  private let maxSeqLen = 256
  private let samplesPerFrame = 1920
  private let metricsLock = NSLock()
  private var completedMetrics: CoreAIQwen3Metrics?

  /// Cleared on every request so a failed utterance cannot inherit the previous timings.
  public var lastMetrics: CoreAIQwen3Metrics? {
    metricsLock.withLock { completedMetrics }
  }

  public init(
    baseDir: String = ".local/coreai/qwen3-v3-mixed",
    preference: CoreAIComputePreference = .auto,
    speaker: String = "Vivian",
    temperature: Float = 0,
    topK: Int = 50,
    repetitionPenalty: Float = 1.05,
    maxTokens: Int = 128,
    talkerPreference: CoreAIComputePreference? = nil,
    predictorPreference: CoreAIComputePreference? = nil,
    decoderPreference: CoreAIComputePreference? = nil,
    traceCodes: Bool = false
  ) async throws {
    self.preference = preference
    self.talkerPreference = talkerPreference ?? preference
    self.predictorPreference = predictorPreference ?? preference
    self.decoderPreference = decoderPreference ?? preference
    self.speaker = speaker
    self.traceCodes = traceCodes
    let cfgData = try Data(contentsOf: URL(fileURLWithPath: "\(baseDir)/qwen3_config.json"))
    self.config = try JSONDecoder().decode(CoreAIQwen3Config.self, from: cfgData)
    try config.validate()
    self.decoding = try Qwen3Decoding(
      temperature: temperature, topK: topK, repetitionPenalty: repetitionPenalty,
      maxTokens: maxTokens, decoderBuckets: config.decoderBuckets ?? Qwen3Decoding.standardBuckets)
    let speakerID = try config.speakerID(speaker)
    self.tokenizer = try CoreAIQwen3Tokenizer(
      tokenizerDir: "\(baseDir)/qwen3_tokenizer", includeEndOfPrompt: false)

    self.textProjData = try Data(
      contentsOf: URL(fileURLWithPath: "\(baseDir)/qwen3_text_proj.fp16.bin"),
      options: .mappedIfSafe)
    let codecData = try Data(
      contentsOf: URL(fileURLWithPath: "\(baseDir)/qwen3_codec_embed.fp32.bin"))
    guard textProjData.count == 151936 * hiddenDim * MemoryLayout<Float16>.stride,
      codecData.count == config.vocabSize * hiddenDim * MemoryLayout<Float>.stride
    else {
      throw CoreAIBackendError.invalidOutput("Qwen3 embedding table size mismatch")
    }
    self.codecEmbeds = codecData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

    let talker = try await CoreAIModelSession.load(
      at: URL(fileURLWithPath: "\(baseDir)/qwen3_talker.aimodel"), preference: self.talkerPreference
    )
    self.talkerModel = CoreAIFunctions(talker.model)
    self.specializeTalkerMs = talker.specializeMs
    let names = talker.model.functionDescriptor(for: "decode_step")?.stateNames ?? []
    guard names.count == 2, let k = names.first(where: { $0.hasSuffix("k_cache") }),
      let v = names.first(where: { $0.hasSuffix("v_cache") })
    else {
      throw CoreAIBackendError.invalidOutput("Unexpected Qwen3 decode_step KV states: \(names)")
    }
    self.kName = k
    self.vName = v
    let predictor = try await CoreAIModelSession.load(
      at: URL(fileURLWithPath: "\(baseDir)/qwen3_code_predictor.aimodel"),
      preference: self.predictorPreference)
    self.cpModel = CoreAIFunctions(predictor.model)
    self.specializeCPMs = predictor.specializeMs
    let decoder = try await CoreAIModelSession.load(
      at: URL(fileURLWithPath: "\(baseDir)/qwen3_speech_decoder.aimodel"),
      preference: self.decoderPreference)
    self.decModel = CoreAIFunctions(decoder.model)
    self.specializeDecMs = decoder.specializeMs
    for bucket in decoding.decoderBuckets {
      let name = "dec_\(bucket)"
      guard decoder.model.functionNames.contains(name) else {
        throw CoreAIBackendError.functionNotFound(name, available: decoder.model.functionNames)
      }
    }

    let hw = CoreAIHardware.probe()
    self.metadata = [
      "backend": "apple-coreai-qwen3",
      "model": "Qwen3-TTS-12Hz-0.6B-CustomVoice",
      "model_dir": baseDir,
      "export_version": "3",
      "function_cache": "per-model",
      "precision": "MLX affine 8-bit to Core AI INT8 block-64 AR, FP16 KV, FP32 speech decoder",
      "predictor_precision": config.predictorPrecision ?? "fp32",
      "predictor_fused": String(config.predictorFused ?? false),
      "decoder_buckets": decoding.decoderBuckets.map { String($0) }.joined(separator: ","),
      "trace_codes": String(traceCodes),
      "runtime": hw.runtime,
      "device_architecture": hw.deviceArchitecture,
      "compute_preference": preference.rawValue,
      "talker_preference": self.talkerPreference.rawValue,
      "predictor_preference": self.predictorPreference.rawValue,
      "decoder_preference": self.decoderPreference.rawValue,
      "speaker": speaker,
      "speaker_id": String(speakerID),
      "speaker_dialect": config.spkIsDialect[speaker.lowercased()]?.name ?? "none",
      "decoding": temperature == 0 ? "greedy" : "top-k primary, full-vocabulary residual Gumbel",
      "temperature": String(temperature),
      "top_k": String(topK),
      "repetition_penalty": String(repetitionPenalty),
      "max_tokens": String(maxTokens),
      "sample_rate": String(sampleRate),
      "streaming": "false",
    ]
  }

  private func textProjEmbed(_ id: Int32) throws -> [Float] {
    guard (0..<151936).contains(id) else {
      throw CoreAIBackendError.invalidOutput("Invalid Qwen3 text token \(id)")
    }
    let offset = Int(id) * hiddenDim
    return textProjData.withUnsafeBytes { raw in
      raw.bindMemory(to: Float16.self)[offset..<(offset + hiddenDim)].map(Float.init)
    }
  }

  private func codecEmbed(_ id: Int32) throws -> [Float] {
    guard (0..<config.vocabSize).contains(Int(id)) else {
      throw CoreAIBackendError.invalidOutput("Invalid Qwen3 codec token \(id)")
    }
    let offset = Int(id) * hiddenDim
    return Array(codecEmbeds[offset..<(offset + hiddenDim)])
  }

  private func addVec(_ a: [Float], _ b: [Float]) -> [Float] {
    var result = a
    for i in result.indices { result[i] += b[i] }
    return result
  }

  // All exported outputs are a single vector with optional leading size-1 dimensions.
  private func vector<T: BitwiseCopyable>(
    _ nd: NDArray?, _ name: String, type: NDArray.ScalarType, count: Int, as: T.Type
  ) throws -> [T] {
    guard let nd, nd.scalarType == type, nd.shape.last == count,
      nd.shape.dropLast().allSatisfy({ $0 == 1 }), nd.interleaveLayout == nil
    else {
      throw CoreAIBackendError.invalidOutput(
        "Missing or malformed Qwen3 \(name), expected \(count) \(type)")
    }
    return nd.view(as: T.self).withUnsafePointer { ptr, _, strides in
      let stride = strides[strides.count - 1]
      if stride == 1 { return Array(UnsafeBufferPointer(start: ptr, count: count)) }
      return (0..<count).map { ptr[$0 * stride] }
    }
  }

  private func floats(_ nd: NDArray?, _ name: String, count: Int) throws -> [Float] {
    let values = try vector(nd, name, type: .float32, count: count, as: Float.self)
    guard values.allSatisfy(\.isFinite) else {
      throw CoreAIBackendError.invalidOutput("Non-finite Qwen3 \(name)")
    }
    return values
  }

  public func synthesize(
    text: String,
    speaker: String? = nil,
    language: String = "zh-CN",
    temperature: Float? = nil,
    topK: Int? = nil,
    repetitionPenalty: Float? = nil,
    maxTokens: Int? = nil,
    seed: UInt64 = 42
  ) async throws -> (samples: [Float], metrics: CoreAIQwen3Metrics) {
    func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
    func ms(_ start: UInt64, _ end: UInt64) -> Double { Double(end &- start) / 1_000_000 }
    let tStart = now()
    metricsLock.withLock { completedMetrics = nil }
    let sampling = try Qwen3Decoding(
      temperature: temperature ?? decoding.temperature, topK: topK ?? decoding.topK,
      repetitionPenalty: repetitionPenalty ?? decoding.repetitionPenalty,
      maxTokens: maxTokens ?? decoding.maxTokens, decoderBuckets: decoding.decoderBuckets)
    let speaker = speaker ?? self.speaker
    let speakerID = try config.speakerID(speaker)
    let languageID = try config.languageID(language, speaker: speaker)
    guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw CoreAIBackendError.invalidOutput("Empty Qwen3 input")
    }
    let textIDs = tokenizer.encode(text)
    let roleIDs = tokenizer.encode("<|im_start|>assistant\n")
    let prompt = try config.prompt(
      role: roleIDs, text: textIDs, speakerID: speakerID,
      languageID: languageID)
    let frameLimit = try sampling.frameLimit(promptCount: prompt.count, capacity: maxSeqLen)
    let talkerFn = try talkerModel.load("decode_step")
    let cpFn = try cpModel.load("predict")

    // State belongs to a single utterance. The full-width attention matmul reads even
    // masked positions, so zero them explicitly before the first step.
    func emptyCache() -> NDArray {
      let shape = [28, 8, maxSeqLen, 128]
      var array = NDArray(shape: shape, scalarType: .float16)
      array.mutableView(as: Float16.self).withUnsafeMutablePointer { ptr, _, _ in
        ptr.initialize(repeating: 0, count: shape.reduce(1, *))
      }
      return array
    }
    var kState = emptyCache()
    var vState = emptyCache()
    var mask = [Float](repeating: -1e4, count: maxSeqLen)
    var pos = 0
    var logits: [Float] = []
    var hidden: [Float] = []

    func step(_ input: [Float]) async throws {
      try Task.checkCancellation()
      guard pos < maxSeqLen, input.allSatisfy(\.isFinite) else {
        throw CoreAIBackendError.invalidOutput("Invalid Qwen3 talker input at position \(pos)")
      }
      mask[pos] = 0
      var states = InferenceFunction.MutableViews()
      states.insert(&kState, for: kName)
      states.insert(&vState, for: vName)
      var output = try await talkerFn.run(
        inputs: [
          "x": NDArray(scalars: input, shape: [1, 1, hiddenDim]),
          "pos": NDArray(scalars: [Int32(pos)], shape: [1]),
          "attn_mask": NDArray(scalars: mask, shape: [1, 1, 1, maxSeqLen]),
        ], states: states)
      logits = try floats(output.remove("logits")?.ndArray, "logits", count: config.vocabSize)
      hidden = try floats(output.remove("hidden")?.ndArray, "hidden", count: hiddenDim)
      pos += 1
    }

    for pair in prompt {
      var embedding = try textProjEmbed(pair.text)
      if let codec = pair.codec { embedding = try addVec(embedding, codecEmbed(codec)) }
      try await step(embedding)
    }
    let tPrefill = now()

    let ttsPad = try textProjEmbed(config.ttsPadTokenId)
    var rng = Qwen3SeededRNG(seed: seed)
    var seen = Set<Int>()
    var frames: [[Int32]] = []
    frames.reserveCapacity(frameLimit)
    var predictorMs = 0.0
    var talkerDecodeMs = 0.0
    var gumbel = [Float](repeating: 0, count: 15 * config.cpVocabSize)
    // The step following the last permitted frame already returned the next logits.
    // Inspect those for EOS before declaring truncation, without decoding an extra frame.
    while true {
      let code0 = try sampling.sample(
        logits: logits, codecCount: config.cpVocabSize, eos: config.codecEosTokenId,
        seen: seen, rng: &rng)
      if try sampling.shouldStop(
        next: code0, eos: config.codecEosTokenId, frames: frames, promptCount: prompt.count,
        capacity: maxSeqLen)
      {
        break
      }
      seen.insert(Int(code0))
      let primary = try codecEmbed(code0)
      if sampling.temperature > 0 {
        for i in gumbel.indices { gumbel[i] = rng.nextGumbel() * sampling.temperature }
      }
      let tCP = now()
      var output = try await cpFn.run(inputs: [
        "code_hidden": NDArray(scalars: hidden, shape: [1, 1, hiddenDim]),
        "code0_embed": NDArray(scalars: primary, shape: [1, 1, hiddenDim]),
        "gumbel": NDArray(scalars: gumbel, shape: [15, config.cpVocabSize]),
      ])
      let residual = try vector(
        output.remove("residual_codes")?.ndArray, "residual_codes", type: .int32,
        count: 15, as: Int32.self)
      try Qwen3Decoding.validateResidual(
        residual, primary: code0, frame: frames.count, vocab: config.cpVocabSize)
      let sum = try floats(
        output.remove("residual_embed_sum")?.ndArray, "residual_embed_sum", count: hiddenDim)
      predictorMs += ms(tCP, now())
      frames.append([code0] + residual)
      let tTalker = now()
      try await step(addVec(addVec(ttsPad, primary), sum))
      talkerDecodeMs += ms(tTalker, now())
    }
    let tAR = now()
    let (codes, bucket) = try sampling.decoderInput(frames)
    try Task.checkCancellation()
    let decFn = try decModel.load("dec_\(bucket)")
    var audio = try await decFn.run(inputs: [
      "codes": NDArray(scalars: codes, shape: [1, 16, bucket])
    ])
    let pcm = try floats(audio.remove("audio")?.ndArray, "audio", count: bucket * samplesPerFrame)
    let samples = Array(pcm.prefix(frames.count * samplesPerFrame))
    let peak = samples.reduce(Float.zero) { max($0, abs($1)) }
    guard peak > 0 else {
      throw CoreAIBackendError.invalidOutput("Silent Qwen3 output")
    }
    let tDec = now()
    let arMs = ms(tPrefill, tAR)
    let totalMs = ms(tStart, tDec)
    let audioSec = Double(samples.count) / Double(sampleRate)
    let metrics = CoreAIQwen3Metrics(
      computePreference: preference.rawValue,
      talkerPreference: talkerPreference.rawValue,
      predictorPreference: predictorPreference.rawValue,
      decoderPreference: decoderPreference.rawValue,
      speaker: speaker,
      speakerID: speakerID,
      codecLanguageID: languageID,
      textTokenIDs: traceCodes ? textIDs : nil,
      chatTextTokenIDs: traceCodes
        ? roleIDs + textIDs + [config.imEndTokenId, 198] + roleIDs : nil,
      firstCodebookIDs: traceCodes ? frames.map { $0[0] } : nil,
      codecCodes: traceCodes ? frames : nil,
      textTokens: textIDs.count,
      promptTokens: prompt.count,
      frameLimit: frameLimit,
      firstFrame: frames[0],
      lastPrimaryCode: frames[frames.count - 1][0],
      eosReached: true,
      decoderBucket: bucket,
      talkerDecodeMs: talkerDecodeMs,
      predictorMs: predictorMs,
      deviceArchitecture: AIModel.deviceArchitectureName,
      specializeTalkerMs: specializeTalkerMs,
      specializeCPMs: specializeCPMs,
      specializeDecMs: specializeDecMs,
      prefillMs: ms(tStart, tPrefill),
      arMs: arMs,
      arFrames: frames.count,
      msPerFrame: arMs / Double(frames.count),
      speechDecMs: ms(tAR, tDec),
      totalMs: totalMs,
      audioSec: audioSec,
      rtf: totalMs / 1000 / audioSec,
      peakAbs: peak,
      allFinite: true
    )
    metricsLock.withLock { completedMetrics = metrics }
    return (samples, metrics)
  }

  public func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void)
    async throws
  {
    guard !request.stream else {
      metricsLock.withLock { completedMetrics = nil }
      throw CoreAIBackendError.unimplementedTTS("Qwen3 Core AI supports whole utterances only")
    }
    let result = try await synthesize(
      text: request.text, language: request.lang, seed: request.seed)
    emit(result.samples, sampleRate)
  }
}
