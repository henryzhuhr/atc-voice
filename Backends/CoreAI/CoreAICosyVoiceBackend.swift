import CoreAI
import Foundation
import VoiceBench

// MARK: - Version, Config & Metrics

public enum CosyVoiceVersion: Int, Sendable {
  case v2 = 2
  case v3 = 3
}

private struct CosyVoiceCoreAIConfig: Decodable {
  let version: Int
  let hiddenSize: Int
  let numLayers: Int
  let numKVHeads: Int
  let headDim: Int
  let maxSeqLen: Int
  let speechTokenSize: Int
  let vocabOutSize: Int
  let eosToken: Int32
  let tokenMelRatio: Int
  let sampleRate: Int
  let cfgRate: Float

  enum CodingKeys: String, CodingKey {
    case version
    case hiddenSize = "hidden_size"
    case numLayers = "num_layers"
    case numKVHeads = "num_kv_heads"
    case headDim = "head_dim"
    case maxSeqLen = "max_seq_len"
    case speechTokenSize = "speech_token_size"
    case vocabOutSize = "vocab_out_size"
    case eosToken = "eos_token"
    case tokenMelRatio = "token_mel_ratio"
    case sampleRate = "sample_rate"
    case cfgRate = "cfg_rate"
  }
}

private struct CosyVoiceRefMeta: Decodable {
  let id: String
  let promptText: String
  let tokenLen: Int
  let melLen: Int

  enum CodingKeys: String, CodingKey {
    case id
    case promptText = "prompt_text"
    case tokenLen = "token_len"
    case melLen = "mel_len"
  }
}

private struct CosyVoiceRefPack: @unchecked Sendable {
  let id: String
  let promptText: String
  let spkEmb: [Float]      // [192]
  let tokens: [Int32]      // [tokenLen]
  let mel: [Float]         // [melLen * 80] (row-major [T_mel, 80])
  let melLen: Int
}

public struct CoreAICosyVoiceMetrics: Codable, Sendable {
  public let version: Int
  public let computePreference: String
  public let deviceArchitecture: String
  public let specializeLlmMs: Double
  public let specializeFlowEncMs: Double
  public let specializeFlowEstMs: Double
  public let specializeHiftMs: Double
  public let llmPrefillMs: Double
  public let llmArMs: Double
  public let arTokens: Int
  public let msPerToken: Double
  public let flowMs: Double
  public let hiftMs: Double
  public let totalMs: Double
  public let audioSec: Double
  public let rtf: Double
  public let peakAbs: Float
  public let allFinite: Bool
}

// MARK: - Deterministic Seeded PRNG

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
  mutating func nextFloat() -> Float {
    let u = Double(nextU64() >> 11) / Double(1 << 53)
    return Float(max(1e-7, min(1.0 - 1e-7, u)))
  }
}

// MARK: - Native Core AI CosyVoice 2 / 3 Backend

public final class CoreAICosyVoiceBackend: SpeechBackend, @unchecked Sendable {
  public let version: CosyVoiceVersion
  public let metadata: [String: String]
  public let sampleRate: Int
  public let preference: CoreAIComputePreference
  public let specializeLlmMs: Double
  public let specializeFlowEncMs: Double
  public let specializeFlowEstMs: Double
  public let specializeHiftMs: Double

  private let config: CosyVoiceCoreAIConfig
  private let tokenizer: CoreAIQwen3Tokenizer
  private let textEmbedData: Data
  private let speechEmbeds: [Float]
  private let sosEmbed: [Float]
  private let taskEmbed: [Float]
  private let randNoise: [Float]  // [80 * 1024]
  private let refs: [String: CosyVoiceRefPack]

  private let llmModel: AIModel
  private let flowEncModel: AIModel
  private let flowEstModel: AIModel
  private let hiftModel: AIModel
  private let stateNames: [String]

  public init(
    version: CosyVoiceVersion,
    baseDir: String? = nil,
    refsDir: String? = nil,
    preference: CoreAIComputePreference = .auto
  ) async throws {
    self.version = version
    self.preference = preference
    let resolvedBase = baseDir ?? ".local/coreai/cosyvoice\(version.rawValue)"
    let resolvedRefs = refsDir ?? ".local/coreai/cosyvoice\(version.rawValue)_refs"

    let cfgData = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedBase)/config.json"))
    self.config = try JSONDecoder().decode(CosyVoiceCoreAIConfig.self, from: cfgData)
    self.sampleRate = config.sampleRate
    self.tokenizer = try CoreAIQwen3Tokenizer(tokenizerDir: "\(resolvedBase)/tokenizer")

    self.textEmbedData = try Data(
      contentsOf: URL(fileURLWithPath: "\(resolvedBase)/llm_text_embed.fp16.bin"),
      options: .mappedIfSafe)
    let speechData = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedBase)/llm_speech_embed.fp32.bin"))
    self.speechEmbeds = speechData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

    let specData = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedBase)/llm_special_embed.fp32.bin"))
    let specFloats = specData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let h = config.hiddenSize
    self.sosEmbed = Array(specFloats[0..<h])
    self.taskEmbed = Array(specFloats[h..<(2 * h)])

    let noiseData = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedBase)/flow_rand_noise.fp32.bin"))
    self.randNoise = noiseData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

    var loadedRefs: [String: CosyVoiceRefPack] = [:]
    for rid in ["zh_male", "zh_female", "en_male"] {
      let metaURL = URL(fileURLWithPath: "\(resolvedRefs)/\(rid).json")
      guard FileManager.default.fileExists(atPath: metaURL.path) else { continue }
      let meta = try JSONDecoder().decode(CosyVoiceRefMeta.self, from: Data(contentsOf: metaURL))
      let spk = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedRefs)/\(rid).spk.bin"))
        .withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
      let tok = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedRefs)/\(rid).tok.bin"))
        .withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
      let mel = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedRefs)/\(rid).mel.bin"))
        .withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
      loadedRefs[rid] = CosyVoiceRefPack(
        id: meta.id, promptText: meta.promptText, spkEmb: spk, tokens: tok, mel: mel, melLen: meta.melLen)
    }
    guard !loadedRefs.isEmpty else {
      throw CoreAIBackendError.modelNotFound("\(resolvedRefs)/*.json")
    }
    self.refs = loadedRefs

    let llmURL = URL(fileURLWithPath: "\(resolvedBase)/llm.aimodel")
    let encURL = URL(fileURLWithPath: "\(resolvedBase)/flow_enc.aimodel")
    let estURL = URL(fileURLWithPath: "\(resolvedBase)/flow_est.aimodel")
    let hiftURL = URL(fileURLWithPath: "\(resolvedBase)/hift.aimodel")
    for u in [llmURL, encURL, estURL, hiftURL] {
      guard FileManager.default.fileExists(atPath: u.path) else {
        throw CoreAIBackendError.modelNotFound(u.path)
      }
    }

    let opts = preference.specializationOptions
    let t0 = DispatchTime.now().uptimeNanoseconds
    self.llmModel = try await AIModel.specialize(
      contentsOf: llmURL, options: opts, cache: .default, cachePolicy: .default)
    let t1 = DispatchTime.now().uptimeNanoseconds
    self.flowEncModel = try await AIModel.specialize(
      contentsOf: encURL, options: opts, cache: .default, cachePolicy: .default)
    let t2 = DispatchTime.now().uptimeNanoseconds
    self.flowEstModel = try await AIModel.specialize(
      contentsOf: estURL, options: opts, cache: .default, cachePolicy: .default)
    let t3 = DispatchTime.now().uptimeNanoseconds
    self.hiftModel = try await AIModel.specialize(
      contentsOf: hiftURL, options: opts, cache: .default, cachePolicy: .default)
    let t4 = DispatchTime.now().uptimeNanoseconds

    self.specializeLlmMs = Double(t1 &- t0) / 1_000_000.0
    self.specializeFlowEncMs = Double(t2 &- t1) / 1_000_000.0
    self.specializeFlowEstMs = Double(t3 &- t2) / 1_000_000.0
    self.specializeHiftMs = Double(t4 &- t3) / 1_000_000.0

    let desc = llmModel.functionDescriptor(for: "decode_step")
    self.stateNames = desc?.stateNames ?? ["k_cache", "v_cache"]

    let hw = CoreAIHardware.probe()
    self.metadata = [
      "backend": "apple-coreai-cosyvoice\(version.rawValue)",
      "runtime": hw.runtime,
      "device_architecture": hw.deviceArchitecture,
      "compute_preference": preference.rawValue,
      "sample_rate": "\(config.sampleRate)",
    ]
  }

  private func textEmbed(_ tokenId: Int32) -> [Float] {
    let h = config.hiddenSize
    let idx = max(0, Int(tokenId))
    let byteOffset = idx * h * 2
    var out = [Float](repeating: 0, count: h)
    guard byteOffset + h * 2 <= textEmbedData.count else { return out }
    textEmbedData.withUnsafeBytes { raw in
      let ptr = raw.baseAddress!.advanced(by: byteOffset).assumingMemoryBound(to: Float16.self)
      for i in 0..<h { out[i] = Float(ptr[i]) }
    }
    return out
  }

  private func speechEmbed(_ tokenId: Int32) -> [Float] {
    let h = config.hiddenSize
    let maxRow = max(0, speechEmbeds.count / h - 1)
    let idx = max(0, min(maxRow, Int(tokenId)))
    let start = idx * h
    return Array(speechEmbeds[start..<(start + h)])
  }

  private func rasSample(
    logits: [Float],
    decoded: [Int32],
    ignoreEos: Bool,
    rng: inout SeededRNG,
    topP: Float = 0.8,
    topK: Int = 25,
    winSize: Int = 10,
    tauR: Float = 0.1
  ) -> Int32 {
    var scores = logits
    if ignoreEos {
      for i in config.speechTokenSize..<config.vocabOutSize {
        scores[i] = -Float.infinity
      }
    }

    let maxLogit = scores.max() ?? 0
    var probs = [Float](repeating: 0, count: scores.count)
    var sumExp: Float = 0
    for i in 0..<scores.count {
      let v = scores[i]
      if v.isFinite {
        let e = exp(v - maxLogit)
        probs[i] = e
        sumExp += e
      }
    }
    if sumExp <= 0 { return Int32(config.eosToken) }
    let invSum = 1.0 / sumExp
    for i in 0..<probs.count { probs[i] *= invSum }

    // Top-p & top-k nucleus
    let sorted = probs.enumerated().sorted { $0.element > $1.element }
    var candIdx: [Int] = []
    var candProb: [Float] = []
    var cum: Float = 0
    for (idx, p) in sorted {
      if cum < topP && candIdx.count < topK {
        candIdx.append(idx)
        candProb.append(p)
        cum += p
      } else {
        break
      }
    }
    if candIdx.isEmpty, let first = sorted.first {
      candIdx.append(first.offset)
      candProb.append(1.0)
    }

    let candSum = candProb.reduce(0, +)
    var r = rng.nextFloat() * candSum
    var chosen = candIdx.last!
    for (i, p) in candProb.enumerated() {
      r -= p
      if r <= 0 {
        chosen = candIdx[i]
        break
      }
    }

    // Repetition-aware penalty
    let recent = decoded.suffix(winSize)
    let repCount = recent.reduce(0) { $0 + ($1 == Int32(chosen) ? 1 : 0) }
    if Float(repCount) >= Float(winSize) * tauR {
      scores[chosen] = -Float.infinity
      let maxL2 = scores.max() ?? 0
      var p2 = [Float](repeating: 0, count: scores.count)
      var s2: Float = 0
      for i in 0..<scores.count where scores[i].isFinite {
        let e = exp(scores[i] - maxL2)
        p2[i] = e
        s2 += e
      }
      if s2 > 0 {
        var r2 = rng.nextFloat() * s2
        for i in 0..<p2.count where p2[i] > 0 {
          r2 -= p2[i]
          if r2 <= 0 {
            chosen = i
            break
          }
        }
      }
    }
    return Int32(chosen)
  }

  public func synthesize(
    text: String,
    voice: String = "zh_male",
    seed: UInt64 = 42
  ) async throws -> (samples: [Float], metrics: CoreAICosyVoiceMetrics) {
    let tStart = DispatchTime.now().uptimeNanoseconds
    let ref = refs[voice] ?? refs["zh_male"] ?? refs.values.first!

    let promptTextIds = tokenizer.encode(ref.promptText)
    let textIds = tokenizer.encode(text)

    var prefillEmbeds: [[Float]] = [sosEmbed]
    prefillEmbeds.reserveCapacity(1 + promptTextIds.count + textIds.count + 1 + ref.tokens.count)
    for tid in promptTextIds { prefillEmbeds.append(textEmbed(tid)) }
    for tid in textIds { prefillEmbeds.append(textEmbed(tid)) }
    prefillEmbeds.append(taskEmbed)
    for stok in ref.tokens { prefillEmbeds.append(speechEmbed(stok)) }

    let llmFn = try llmModel.loadFunction(named: "decode_step")!
    var kState = NDArray(
      shape: [config.numLayers, config.numKVHeads, config.maxSeqLen, config.headDim],
      scalarType: .float16)
    var vState = NDArray(
      shape: [config.numLayers, config.numKVHeads, config.maxSeqLen, config.headDim],
      scalarType: .float16)
    let kName = stateNames.first(where: { $0.contains("k_cache") }) ?? stateNames[0]
    let vName = stateNames.first(where: { $0.contains("v_cache") }) ?? stateNames[1]

    var maskBuf = [Float](repeating: -1e4, count: config.maxSeqLen)
    var pos = 0
    var lastLogits = [Float](repeating: 0, count: config.vocabOutSize)

    func runStep(_ xVec: [Float]) async throws {
      maskBuf[pos] = 0.0
      var states = InferenceFunction.MutableViews()
      states.insert(&kState, for: kName)
      states.insert(&vState, for: vName)
      var out = try await llmFn.run(
        inputs: [
          "x": NDArray(scalars: xVec, shape: [1, 1, config.hiddenSize]),
          "pos": NDArray(scalars: [Int32(pos)], shape: [1]),
          "attn_mask": NDArray(scalars: maskBuf, shape: [1, 1, 1, config.maxSeqLen]),
        ],
        states: states
      )
      lastLogits = extractFloats(out.remove("logits")?.ndArray)
      pos += 1
    }

    // 1. LLM Prefill
    for emb in prefillEmbeds {
      if pos >= config.maxSeqLen - 1 { break }
      try await runStep(emb)
    }
    let tPrefill = DispatchTime.now().uptimeNanoseconds

    // 2. LLM Autoregressive Decode
    let minLen = max(1, textIds.count * 2)
    let maxFlowGenToks = min(384 - ref.tokens.count, 512 / config.tokenMelRatio)
    let maxLen = min(textIds.count * 20, config.maxSeqLen - pos - 1, maxFlowGenToks, 220)
    var rng = SeededRNG(seed: seed)
    var genTokens: [Int32] = []
    genTokens.reserveCapacity(max(0, maxLen))

    for step in 0..<max(0, maxLen) {
      let tok = rasSample(
        logits: lastLogits,
        decoded: genTokens,
        ignoreEos: step < minLen,
        rng: &rng)
      if Int(tok) >= config.speechTokenSize { break }
      genTokens.append(tok)
      if pos < config.maxSeqLen - 1 {
        try await runStep(speechEmbed(tok))
      } else {
        break
      }
    }
    let tAR = DispatchTime.now().uptimeNanoseconds

    // 3. Flow Encoder + 10-step Cosine Euler CFG
    var samples: [Float] = []
    var tFlowDone = tAR
    var tHiftDone = tAR

    if !genTokens.isEmpty {
      let allTokens = ref.tokens + genTokens
      let totalToks = min(allTokens.count, 384)
      let encBucket = totalToks <= 256 ? 256 : 384
      var tokBuf = [Int32](repeating: 0, count: encBucket)
      var tokMask = [Float](repeating: 0, count: encBucket)
      for i in 0..<totalToks {
        tokBuf[i] = allTokens[i]
        tokMask[i] = 1.0
      }

      let encFn = try flowEncModel.loadFunction(named: "enc_\(encBucket)")!
      var encOut = try await encFn.run(inputs: [
        "tokens": NDArray(scalars: tokBuf, shape: [1, encBucket]),
        "token_mask": NDArray(scalars: tokMask, shape: [1, encBucket]),
        "spk_emb": NDArray(scalars: ref.spkEmb, shape: [1, 192]),
      ])
      let muFull = extractFloats(encOut.remove("mu")?.ndArray)
      let spkProj = extractFloats(encOut.remove("spk_proj")?.ndArray)
      let muStride = encBucket * config.tokenMelRatio

      let promptMelLen = ref.melLen
      let genMelLen = min(genTokens.count * config.tokenMelRatio, 512)
      let totalMelLen = min(promptMelLen + genMelLen, 768)
      let estBucket = totalMelLen <= 512 ? 512 : 768

      var x = [Float](repeating: 0, count: 80 * estBucket)
      var maskIn = [Float](repeating: 0, count: 2 * estBucket)
      var muIn = [Float](repeating: 0, count: 2 * 80 * estBucket)
      var spksIn = [Float](repeating: 0, count: 2 * 80)
      var condIn = [Float](repeating: 0, count: 2 * 80 * estBucket)

      for c in 0..<80 {
        let xOff = c * estBucket
        let nOff = c * 1024
        let mOff = c * muStride
        for f in 0..<totalMelLen {
          x[xOff + f] = randNoise[nOff + f]
          muIn[xOff + f] = muFull[mOff + f]
        }
        for f in 0..<promptMelLen {
          condIn[xOff + f] = ref.mel[f * 80 + c]
        }
      }
      for f in 0..<totalMelLen {
        maskIn[f] = 1.0
        maskIn[estBucket + f] = 1.0
      }
      for c in 0..<80 {
        spksIn[c] = spkProj[c]
      }

      let estFn = try flowEstModel.loadFunction(named: "est_\(estBucket)")!
      let maskND = NDArray(scalars: maskIn, shape: [2, 1, estBucket])
      let muND = NDArray(scalars: muIn, shape: [2, 80, estBucket])
      let spksND = NDArray(scalars: spksIn, shape: [2, 80])
      let condND = NDArray(scalars: condIn, shape: [2, 80, estBucket])

      let tSpan: [Float] = (0...10).map { i in
        Float(1.0 - cos((Double(i) / 10.0) * 0.5 * Double.pi))
      }
      var xIn = [Float](repeating: 0, count: 2 * 80 * estBucket)
      let halfSize = 80 * estBucket
      let cfgRate = config.cfgRate

      for step in 0..<10 {
        let tCur = tSpan[step]
        let dt = tSpan[step + 1] - tCur
        xIn.withUnsafeMutableBufferPointer { dst in
          x.withUnsafeBufferPointer { src in
            dst.baseAddress!.update(from: src.baseAddress!, count: halfSize)
            dst.baseAddress!.advanced(by: halfSize).update(from: src.baseAddress!, count: halfSize)
          }
        }
        var estOut = try await estFn.run(inputs: [
          "x": NDArray(scalars: xIn, shape: [2, 80, estBucket]),
          "mask": maskND,
          "mu": muND,
          "t": NDArray(scalars: [tCur, tCur], shape: [2]),
          "spks": spksND,
          "cond": condND,
        ])
        let dphi = extractFloats(estOut.remove("dphi_dt")?.ndArray)
        for c in 0..<80 {
          let row = c * estBucket
          for f in 0..<totalMelLen {
            let idx = row + f
            let v = (1.0 + cfgRate) * dphi[idx] - cfgRate * dphi[halfSize + idx]
            x[idx] += dt * v
          }
        }
      }
      tFlowDone = DispatchTime.now().uptimeNanoseconds

      // 4. HiFT Vocoder
      let hiftBucket = genMelLen <= 256 ? 256 : 512
      var melBuf = [Float](repeating: 0, count: 80 * hiftBucket)
      for c in 0..<80 {
        let srcRow = c * estBucket
        let dstRow = c * hiftBucket
        for g in 0..<genMelLen {
          melBuf[dstRow + g] = x[srcRow + promptMelLen + g]
        }
        if genMelLen < hiftBucket {
          let lastVal = x[srcRow + promptMelLen + genMelLen - 1]
          for g in genMelLen..<hiftBucket {
            melBuf[dstRow + g] = lastVal
          }
        }
      }

      let hiftFn = try hiftModel.loadFunction(named: "hift_\(hiftBucket)")!
      var hiftOut = try await hiftFn.run(inputs: [
        "mel": NDArray(scalars: melBuf, shape: [1, 80, hiftBucket])
      ])
      let rawAudio = extractFloats(hiftOut.remove("audio")?.ndArray)
      samples = Array(rawAudio.prefix(genMelLen * 480))
      tHiftDone = DispatchTime.now().uptimeNanoseconds
    }

    let llmPrefillMs = Double(tPrefill &- tStart) / 1_000_000.0
    let llmArMs = Double(tAR &- tPrefill) / 1_000_000.0
    let flowMs = Double(tFlowDone &- tAR) / 1_000_000.0
    let hiftMs = Double(tHiftDone &- tFlowDone) / 1_000_000.0
    let totalMs = Double(tHiftDone &- tStart) / 1_000_000.0
    let audioSec = Double(samples.count) / Double(sampleRate)
    let rtf = audioSec > 0 ? (totalMs / 1000.0) / audioSec : 0
    let msPerToken = genTokens.isEmpty ? 0 : llmArMs / Double(genTokens.count)

    let metrics = CoreAICosyVoiceMetrics(
      version: version.rawValue,
      computePreference: preference.rawValue,
      deviceArchitecture: AIModel.deviceArchitectureName,
      specializeLlmMs: specializeLlmMs,
      specializeFlowEncMs: specializeFlowEncMs,
      specializeFlowEstMs: specializeFlowEstMs,
      specializeHiftMs: specializeHiftMs,
      llmPrefillMs: llmPrefillMs,
      llmArMs: llmArMs,
      arTokens: genTokens.count,
      msPerToken: msPerToken,
      flowMs: flowMs,
      hiftMs: hiftMs,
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
    let voice = request.lang == "en-US" ? "en_male" : "zh_male"
    let (samples, _) = try await synthesize(text: request.text, voice: voice, seed: request.seed)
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
}
