import CoreAI
import Foundation
import VoiceBench

// MARK: - Config & Metrics

private struct CoreAIQwen3Config: Decodable {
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
}

public struct CoreAIQwen3Metrics: Codable, Sendable {
  public let computePreference: String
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

// MARK: - Deterministic Seeded PRNG (SplitMix64 + Box-Muller Gumbel)

private struct SeededRNG {
  private var state: UInt64
  init(seed: UInt64) { self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed }
  mutating func nextU64() -> UInt64 {
    state &+= 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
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

// MARK: - Native Core AI Qwen3-TTS 0.6B Backend

public final class CoreAIQwen3Backend: SpeechBackend, @unchecked Sendable {
  public let metadata: [String: String]
  public let sampleRate: Int = 24000
  public let preference: CoreAIComputePreference
  public let specializeTalkerMs: Double
  public let specializeCPMs: Double
  public let specializeDecMs: Double

  private let config: CoreAIQwen3Config
  private let tokenizer: CoreAIQwen3Tokenizer
  private let talkerModel: AIModel
  private let cpModel: AIModel
  private let decModel: AIModel
  private let textProjData: Data
  private let codecEmbeds: [Float]  // [vocabSize * 1024]
  private let stateNames: [String]

  private let hiddenDim = 1024
  private let maxSeqLen = 256
  private let decBuckets = [32, 64, 128]

  public init(
    baseDir: String = ".local/coreai",
    preference: CoreAIComputePreference = .auto
  ) async throws {
    self.preference = preference

    let cfgData = try Data(contentsOf: URL(fileURLWithPath: "\(baseDir)/qwen3_config.json"))
    self.config = try JSONDecoder().decode(CoreAIQwen3Config.self, from: cfgData)
    self.tokenizer = try CoreAIQwen3Tokenizer(tokenizerDir: "\(baseDir)/qwen3_tokenizer")

    self.textProjData = try Data(
      contentsOf: URL(fileURLWithPath: "\(baseDir)/qwen3_text_proj.fp16.bin"),
      options: .mappedIfSafe)
    let codecData = try Data(contentsOf: URL(fileURLWithPath: "\(baseDir)/qwen3_codec_embed.fp32.bin"))
    self.codecEmbeds = codecData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

    let tURL = URL(fileURLWithPath: "\(baseDir)/qwen3_talker.aimodel")
    let cpURL = URL(fileURLWithPath: "\(baseDir)/qwen3_code_predictor.aimodel")
    let decURL = URL(fileURLWithPath: "\(baseDir)/qwen3_speech_decoder.aimodel")
    for u in [tURL, cpURL, decURL] {
      guard FileManager.default.fileExists(atPath: u.path) else {
        throw CoreAIBackendError.modelNotFound(u.path)
      }
    }

    let opts = preference.specializationOptions
    let t0 = DispatchTime.now().uptimeNanoseconds
    self.talkerModel = try await AIModel.specialize(
      contentsOf: tURL, options: opts, cache: .default, cachePolicy: .default)
    let t1 = DispatchTime.now().uptimeNanoseconds
    self.cpModel = try await AIModel.specialize(
      contentsOf: cpURL, options: opts, cache: .default, cachePolicy: .default)
    let t2 = DispatchTime.now().uptimeNanoseconds
    self.decModel = try await AIModel.specialize(
      contentsOf: decURL, options: opts, cache: .default, cachePolicy: .default)
    let t3 = DispatchTime.now().uptimeNanoseconds

    self.specializeTalkerMs = Double(t1 &- t0) / 1_000_000.0
    self.specializeCPMs = Double(t2 &- t1) / 1_000_000.0
    self.specializeDecMs = Double(t3 &- t2) / 1_000_000.0

    let desc = talkerModel.functionDescriptor(for: "decode_step")
    self.stateNames = desc?.stateNames ?? ["k_cache", "v_cache"]

    let hw = CoreAIHardware.probe()
    self.metadata = [
      "backend": "apple-coreai-qwen3",
      "runtime": hw.runtime,
      "device_architecture": hw.deviceArchitecture,
      "compute_preference": preference.rawValue,
      "sample_rate": "24000",
    ]
  }

  private func textProjEmbed(_ tokenId: Int32) -> [Float] {
    let idx = max(0, Int(tokenId))
    let byteOffset = idx * hiddenDim * 2
    var out = [Float](repeating: 0, count: hiddenDim)
    guard byteOffset + hiddenDim * 2 <= textProjData.count else { return out }
    textProjData.withUnsafeBytes { raw in
      let ptr = raw.baseAddress!.advanced(by: byteOffset).assumingMemoryBound(to: Float16.self)
      for i in 0..<hiddenDim {
        out[i] = Float(ptr[i])
      }
    }
    return out
  }

  private func codecEmbed(_ tokenId: Int32) -> [Float] {
    let idx = max(0, min(config.vocabSize - 1, Int(tokenId)))
    let start = idx * hiddenDim
    return Array(codecEmbeds[start..<(start + hiddenDim)])
  }

  private func addVec(_ a: [Float], _ b: [Float]) -> [Float] {
    var out = [Float](repeating: 0, count: a.count)
    for i in 0..<a.count { out[i] = a[i] + b[i] }
    return out
  }

  private func buildPromptEmbeds(text: String, speaker: String, language: String) -> [[Float]] {
    let roleIds = Array(tokenizer.encode("<|im_start|>assistant\n").prefix(3))
    var embeds: [[Float]] = roleIds.map { textProjEmbed($0) }

    let langKey = language.lowercased() == "zh-cn" || language.lowercased() == "zh" ? "chinese" : (language.lowercased() == "en-us" || language.lowercased() == "en" ? "english" : language.lowercased())
    var codecPrefill: [Int32]
    if let langId = config.codecLanguageId[langKey] {
      codecPrefill = [config.codecThinkId, config.codecThinkBosId, langId, config.codecThinkEosId]
    } else {
      codecPrefill = [config.codecNothinkId, config.codecThinkBosId, config.codecThinkEosId]
    }
    if let spkId = config.spkId[speaker.lowercased()] {
      codecPrefill.append(spkId)
    }
    codecPrefill.append(config.codecPadId)
    codecPrefill.append(config.codecBosId)

    let ttsPad = textProjEmbed(config.ttsPadTokenId)
    let ttsBos = textProjEmbed(config.ttsBosTokenId)
    let ttsEos = textProjEmbed(config.ttsEosTokenId)
    let codecPad = codecEmbed(config.codecPadId)
    let codecBos = codecEmbed(config.codecBosId)

    // Combine pad/bos text embeddings with codecPrefill[0..<-1]
    for i in 0..<(codecPrefill.count - 1) {
      let tEmb = (i == codecPrefill.count - 2) ? ttsBos : ttsPad
      embeds.append(addVec(tEmb, codecEmbed(codecPrefill[i])))
    }

    // Variable text tokens
    let fullIds = tokenizer.encode("<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n")
    let start = min(3, fullIds.count)
    let end = max(start, fullIds.count - 5)
    for tid in fullIds[start..<end] {
      embeds.append(addVec(textProjEmbed(tid), codecPad))
    }
    embeds.append(addVec(ttsEos, codecPad))
    embeds.append(addVec(ttsPad, codecBos))
    return embeds
  }

  public func synthesize(
    text: String,
    speaker: String = "Uncle_Fu",
    language: String = "zh-CN",
    temperature: Float = 0.9,
    topK: Int = 50,
    repetitionPenalty: Float = 1.05,
    maxTokens: Int = 128,
    seed: UInt64 = 42
  ) async throws -> (samples: [Float], metrics: CoreAIQwen3Metrics) {
    let tStart = DispatchTime.now().uptimeNanoseconds
    let promptEmbeds = buildPromptEmbeds(text: text, speaker: speaker, language: language)

    let talkerFn = try talkerModel.loadFunction(named: "decode_step")!
    let cpFn = try cpModel.loadFunction(named: "predict")!

    var kState = NDArray(shape: [28, 8, maxSeqLen, 128], scalarType: .float16)
    var vState = NDArray(shape: [28, 8, maxSeqLen, 128], scalarType: .float16)
    let kName = stateNames.first(where: { $0.contains("k_cache") }) ?? stateNames[0]
    let vName = stateNames.first(where: { $0.contains("v_cache") }) ?? stateNames[1]

    var maskBuf = [Float](repeating: -1e4, count: maxSeqLen)
    var pos: Int = 0
    var lastLogits = [Float](repeating: 0, count: config.vocabSize)
    var lastHidden = [Float](repeating: 0, count: hiddenDim)

    func runTalkerStep(_ xVec: [Float]) async throws {
      maskBuf[pos] = 0.0
      var states = InferenceFunction.MutableViews()
      states.insert(&kState, for: kName)
      states.insert(&vState, for: vName)
      var out = try await talkerFn.run(
        inputs: [
          "x": NDArray(scalars: xVec, shape: [1, 1, hiddenDim]),
          "pos": NDArray(scalars: [Int32(pos)], shape: [1]),
          "attn_mask": NDArray(scalars: maskBuf, shape: [1, 1, 1, maxSeqLen]),
        ],
        states: states
      )
      lastLogits = extractFloats(out.remove("logits")?.ndArray)
      lastHidden = extractFloats(out.remove("hidden")?.ndArray)
      pos += 1
    }

    // 1. Prefill
    for emb in promptEmbeds {
      if pos >= maxSeqLen - 1 { break }
      try await runTalkerStep(emb)
    }
    let tPrefill = DispatchTime.now().uptimeNanoseconds

    // 2. Autoregressive loop
    let ttsPad = textProjEmbed(config.ttsPadTokenId)
    var rng = SeededRNG(seed: seed)
    var seenTokens = Set<Int>()
    var allFrames: [[Int32]] = []
    let effectiveMax = min(maxTokens, maxSeqLen - pos - 1)

    for _ in 0..<effectiveMax {
      // Suppress mask + repetition penalty + top-K Gumbel sampling
      var scores = lastLogits
      for i in (config.vocabSize - 1024)..<config.vocabSize where i != Int(config.codecEosTokenId) {
        scores[i] = -Float.infinity
      }
      if repetitionPenalty != 1.0 {
        for tok in seenTokens where tok < config.vocabSize {
          scores[tok] = scores[tok] < 0 ? scores[tok] * repetitionPenalty : scores[tok] / repetitionPenalty
        }
      }

      let code0: Int32
      if temperature <= 0 {
        code0 = Int32(scores.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0)
      } else {
        let topIdx = scores.enumerated().sorted(by: { $0.element > $1.element }).prefix(topK)
        var bestId = 0
        var bestVal = -Float.infinity
        for (idx, val) in topIdx {
          let noisy = val / temperature + rng.nextGumbel()
          if noisy > bestVal {
            bestVal = noisy
            bestId = idx
          }
        }
        code0 = Int32(bestId)
      }

      if code0 == config.codecEosTokenId { break }
      seenTokens.insert(Int(code0))

      let c0Emb = codecEmbed(code0)
      var gumbel = [Float](repeating: 0, count: 15 * config.cpVocabSize)
      if temperature > 0 {
        for i in 0..<gumbel.count {
          gumbel[i] = rng.nextGumbel() * temperature
        }
      }

      var cpOut = try await cpFn.run(inputs: [
        "code_hidden": NDArray(scalars: lastHidden, shape: [1, 1, hiddenDim]),
        "code0_embed": NDArray(scalars: c0Emb, shape: [1, 1, hiddenDim]),
        "gumbel": NDArray(scalars: gumbel, shape: [15, config.cpVocabSize]),
      ])
      let resCodes = extractInt32s(cpOut.remove("residual_codes")?.ndArray)
      let resEmbSum = extractFloats(cpOut.remove("residual_embed_sum")?.ndArray)

      var frame = [code0]
      frame.append(contentsOf: resCodes.prefix(15))
      allFrames.append(frame)

      var nextIn = addVec(ttsPad, c0Emb)
      nextIn = addVec(nextIn, resEmbSum)
      try await runTalkerStep(nextIn)
    }
    let tAR = DispatchTime.now().uptimeNanoseconds

    // 3. SpeechDecoder
    var samples: [Float] = []
    if !allFrames.isEmpty {
      let frameCount = min(allFrames.count, decBuckets.last!)
      let bucket = decBuckets.first(where: { $0 >= frameCount }) ?? decBuckets.last!
      var codesFlat = [Int32](repeating: 0, count: 16 * bucket)
      for t in 0..<frameCount {
        for q in 0..<16 {
          codesFlat[q * bucket + t] = allFrames[t][q]
        }
      }
      let decFn = try decModel.loadFunction(named: "dec_\(bucket)")!
      var decOut = try await decFn.run(inputs: [
        "codes": NDArray(scalars: codesFlat, shape: [1, 16, bucket])
      ])
      let rawAudio = extractFloats(decOut.remove("audio")?.ndArray)
      samples = Array(rawAudio.prefix(frameCount * 1920))
    }
    let tDec = DispatchTime.now().uptimeNanoseconds

    let prefillMs = Double(tPrefill &- tStart) / 1_000_000.0
    let arMs = Double(tAR &- tPrefill) / 1_000_000.0
    let speechDecMs = Double(tDec &- tAR) / 1_000_000.0
    let totalMs = Double(tDec &- tStart) / 1_000_000.0
    let audioSec = Double(samples.count) / Double(sampleRate)
    let rtf = audioSec > 0 ? (totalMs / 1000.0) / audioSec : 0
    let msPerFrame = allFrames.isEmpty ? 0 : arMs / Double(allFrames.count)

    let metrics = CoreAIQwen3Metrics(
      computePreference: preference.rawValue,
      deviceArchitecture: AIModel.deviceArchitectureName,
      specializeTalkerMs: specializeTalkerMs,
      specializeCPMs: specializeCPMs,
      specializeDecMs: specializeDecMs,
      prefillMs: prefillMs,
      arMs: arMs,
      arFrames: allFrames.count,
      msPerFrame: msPerFrame,
      speechDecMs: speechDecMs,
      totalMs: totalMs,
      audioSec: audioSec,
      rtf: rtf,
      peakAbs: samples.reduce(Float(0)) { max($0, abs($1)) },
      allFinite: samples.allSatisfy(\.isFinite)
    )
    return (samples, metrics)
  }

  public func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void)
    async throws
  {
    let spk = request.lang == "en-US" ? "Ryan" : "Uncle_Fu"
    let (samples, _) = try await synthesize(text: request.text, speaker: spk, language: request.lang, seed: request.seed)
    if !samples.isEmpty {
      emit(samples, sampleRate)
    }
  }

  private func extractFloats(_ nd: NDArray?) -> [Float] {
    guard let nd else { return [] }
    let view = nd.view(as: Float.self)
    var out: [Float] = []
    view.withUnsafePointer { ptr, shape, _ in
      var total = 1
      for i in 0..<shape.count { total *= shape[i] }
      out = Array(UnsafeBufferPointer(start: ptr, count: total))
    }
    return out
  }

  private func extractInt32s(_ nd: NDArray?) -> [Int32] {
    guard let nd else { return [] }
    let view = nd.view(as: Int32.self)
    var out: [Int32] = []
    view.withUnsafePointer { ptr, shape, _ in
      var total = 1
      for i in 0..<shape.count { total *= shape[i] }
      out = Array(UnsafeBufferPointer(start: ptr, count: total))
    }
    return out
  }
}
