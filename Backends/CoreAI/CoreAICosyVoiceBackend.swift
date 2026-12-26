import CoreAI
import Foundation
import VoiceBench

// MARK: - Version, Config & Metrics

public enum CosyVoiceVersion: Int, Sendable {
  case v2 = 2
  case v3 = 3
}

public struct CoreAICosyVoiceChunkMetrics: Codable, Sendable {
  public let generatedTokens: Int
  public let decodedTokens: Int
  public let encoderBucket: Int
  public let estimatorBucket: Int
  public let hiftBucket: Int
  public let flowEncMs: Double
  public let flowEstMs: Double
  public let hiftMs: Double
  public let pcmCopyMs: Double
  public let emittedSamples: Int
  public let overlapRMSE: Double?
  public let final: Bool
}

public struct CoreAICosyVoiceMetrics: Codable, Sendable {
  public let version: Int
  public let voice: String
  public let promptMatched: Bool
  public let promptTextTokens: Int
  public let promptSpeechTokens: Int
  public let promptMelFrames: Int
  public let textTokens: Int
  public let prefillTokens: Int
  public let prefillBlock: Int
  public let prefillCalls: Int
  public let prefillBlockCalls: Int
  public let tokenLimit: Int
  /// Generated speech IDs only. The reference and the final stop ID are excluded.
  public let speechCodes: [Int32]
  public let stopToken: Int32
  public let isEOS: Bool
  public let flowSteps: Int
  public let streamMode: String
  public let chunkTokens: Int
  /// Present for streamed requests. Older results predate the choice of policy.
  public let chunkPolicy: String?
  public let lookaheadTokens: Int
  public let overlapSamples: Int
  public let chunks: [CoreAICosyVoiceChunkMetrics]
  public let pcmCopyMs: Double
  public let computePreference: String
  public let deviceArchitecture: String
  public let specializeLlmMs: Double
  public let specializeFlowEncMs: Double
  public let specializeFlowEstMs: Double
  public let specializeHiftMs: Double
  public let llmPrefillMs: Double
  public let llmArMs: Double
  public let sampler: String
  /// Part of llmArMs, including the final stop draw and any repetition resampling.
  public let samplingMs: Double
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

struct CosyVoiceSeededRNG {
  private var state: UInt64
  init(seed: UInt64) { self.state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed }
  mutating func nextU64() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
  mutating func nextFloat() -> Float {
    let u = Double(nextU64() >> 11) / Double(1 << 53)
    return Float(max(1e-7, min(1.0 - 1e-7, u)))
  }
}

// MARK: - Native Core AI CosyVoice 2 / 3 Backend

public final class CoreAICosyVoiceBackend: SpeechBackend, @unchecked Sendable {
  // A multi-entry export can give the same KV buffers different names in each function.
  private struct LLMEntry {
    let name: String
    let width: Int
    let k: String
    let v: String

    init(_ model: AIModel, width: Int) throws {
      let name = width == 1 ? "decode_step" : "prefill_\(width)"
      guard let states = model.functionDescriptor(for: name)?.stateNames else {
        throw CoreAIBackendError.functionNotFound(name, available: model.functionNames)
      }
      guard states.count == 2, let k = states.first(where: { $0.contains("k_cache") }),
        let v = states.first(where: { $0.contains("v_cache") }), k != v
      else {
        throw CoreAIBackendError.invalidOutput("Invalid CosyVoice \(name) KV states \(states)")
      }
      self.name = name
      self.width = width
      self.k = k
      self.v = v
    }
  }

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

  private let llmModel: CoreAIFunctions
  private let flowEncModel: CoreAIFunctions
  private let flowEstModel: CoreAIFunctions
  private let hiftModel: CoreAIFunctions
  private let decode: LLMEntry
  private let prefill: LLMEntry?
  private let fixedVoice: String?
  private let flowSteps: Int
  private let chunkTokens: Int
  private let chunkPolicy: CosyVoiceChunkPolicy
  private let sampler: CosyVoiceSampler
  private let allowPromptMatch: Bool
  private let requestLock = NSLock()
  private var active = false
  private var completed: CoreAICosyVoiceMetrics?

  public var lastMetrics: CoreAICosyVoiceMetrics? { requestLock.withLock { completed } }

  public init(
    version: CosyVoiceVersion,
    baseDir: String? = nil,
    refsDir: String? = nil,
    preference: CoreAIComputePreference = .auto,
    voice: String? = nil,
    flowSteps: Int = 10,
    llmPreference: CoreAIComputePreference? = nil,
    flowEncPreference: CoreAIComputePreference? = nil,
    flowEstPreference: CoreAIComputePreference? = nil,
    hiftPreference: CoreAIComputePreference? = nil,
    chunkTokens: Int = 25,
    chunkPolicy: String = "fixed",
    prefillBlock: Int = 1,
    sampler: String = "sort",
    allowPromptMatch: Bool = false
  ) async throws {
    self.version = version
    self.preference = preference
    self.fixedVoice = voice
    self.flowSteps = flowSteps
    self.chunkTokens = chunkTokens
    self.chunkPolicy = try CosyVoiceChunkPolicy(
      chunkPolicy, version: version, chunkTokens: chunkTokens)
    self.sampler = try CosyVoiceSampler(sampler)
    self.allowPromptMatch = allowPromptMatch
    let resolvedBase = baseDir ?? ".local/coreai/cosyvoice\(version.rawValue)"
    let resolvedRefs = refsDir ?? ".local/coreai/cosyvoice\(version.rawValue)_refs"

    let cfgData = try Data(contentsOf: URL(fileURLWithPath: "\(resolvedBase)/config.json"))
    self.config = try JSONDecoder().decode(CosyVoiceCoreAIConfig.self, from: cfgData)
    try config.validate(
      version: version, flowSteps: flowSteps, chunkTokens: chunkTokens, prefillBlock: prefillBlock)
    self.sampleRate = config.sampleRate

    let refFiles = try FileManager.default.contentsOfDirectory(
      at: URL(fileURLWithPath: resolvedRefs), includingPropertiesForKeys: nil,
      options: .skipsHiddenFiles)
    var loadedRefs: [String: CosyVoiceRefPack] = [:]
    for url in refFiles where url.pathExtension == "json" {
      let id = url.deletingPathExtension().lastPathComponent
      if let voice, id != voice { continue }
      if voice == nil
        && !FileManager.default.fileExists(
          atPath: url.deletingPathExtension().appendingPathExtension("tok.bin").path)
      {
        continue
      }
      loadedRefs[id] = try CosyVoiceRefPack(metadata: url, config: config)
    }
    guard !loadedRefs.isEmpty else {
      throw CoreAIBackendError.modelNotFound("\(resolvedRefs)/\(voice ?? "*").json")
    }
    self.refs = loadedRefs

    self.tokenizer = try CoreAIQwen3Tokenizer(tokenizerDir: "\(resolvedBase)/tokenizer")
    self.textEmbedData = try Data(
      contentsOf: URL(fileURLWithPath: "\(resolvedBase)/llm_text_embed.fp16.bin"),
      options: .mappedIfSafe)
    let h = config.hiddenSize
    guard !textEmbedData.isEmpty, textEmbedData.count.isMultiple(of: h * 2) else {
      throw CoreAIBackendError.invalidOutput("Invalid CosyVoice text embedding size")
    }
    self.speechEmbeds = try cosyReadBinary(
      URL(fileURLWithPath: "\(resolvedBase)/llm_speech_embed.fp32.bin"),
      count: config.vocabOutSize * h)
    let special: [Float] = try cosyReadBinary(
      URL(fileURLWithPath: "\(resolvedBase)/llm_special_embed.fp32.bin"), count: 2 * h)
    self.sosEmbed = Array(special.prefix(h))
    self.taskEmbed = Array(special.suffix(h))
    self.randNoise = try cosyReadBinary(
      URL(fileURLWithPath: "\(resolvedBase)/flow_rand_noise.fp32.bin"), count: 80 * 1024)
    guard special.allSatisfy(\.isFinite), randNoise.allSatisfy(\.isFinite),
      speechEmbeds.allSatisfy(\.isFinite)
    else {
      throw CoreAIBackendError.invalidOutput("Non-finite CosyVoice embedding or Flow noise")
    }

    let llmURL = URL(fileURLWithPath: "\(resolvedBase)/llm.aimodel")
    let encURL = URL(fileURLWithPath: "\(resolvedBase)/flow_enc.aimodel")
    let estURL = URL(fileURLWithPath: "\(resolvedBase)/flow_est.aimodel")
    let hiftURL = URL(fileURLWithPath: "\(resolvedBase)/hift.aimodel")
    for u in [llmURL, encURL, estURL, hiftURL] {
      guard FileManager.default.fileExists(atPath: u.path) else {
        throw CoreAIBackendError.modelNotFound(u.path)
      }
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    self.llmModel = CoreAIFunctions(try await AIModel.specialize(
      contentsOf: llmURL, options: (llmPreference ?? preference).specializationOptions,
      cache: .default, cachePolicy: .default))
    let t1 = DispatchTime.now().uptimeNanoseconds
    self.flowEncModel = CoreAIFunctions(try await AIModel.specialize(
      contentsOf: encURL, options: (flowEncPreference ?? preference).specializationOptions,
      cache: .default, cachePolicy: .default))
    let t2 = DispatchTime.now().uptimeNanoseconds
    self.flowEstModel = CoreAIFunctions(try await AIModel.specialize(
      contentsOf: estURL, options: (flowEstPreference ?? preference).specializationOptions,
      cache: .default, cachePolicy: .default))
    let t3 = DispatchTime.now().uptimeNanoseconds
    self.hiftModel = CoreAIFunctions(try await AIModel.specialize(
      contentsOf: hiftURL, options: (hiftPreference ?? preference).specializationOptions,
      cache: .default, cachePolicy: .default))
    let t4 = DispatchTime.now().uptimeNanoseconds

    self.specializeLlmMs = Double(t1 &- t0) / 1_000_000.0
    self.specializeFlowEncMs = Double(t2 &- t1) / 1_000_000.0
    self.specializeFlowEstMs = Double(t3 &- t2) / 1_000_000.0
    self.specializeHiftMs = Double(t4 &- t3) / 1_000_000.0

    self.decode = try LLMEntry(llmModel.model, width: 1)
    if prefillBlock > 1 {
      self.prefill = try LLMEntry(llmModel.model, width: prefillBlock)
    } else {
      self.prefill = nil
    }

    let hw = CoreAIHardware.probe()
    self.metadata = [
      "backend": "apple-coreai-cosyvoice\(version.rawValue)",
      "runtime": hw.runtime,
      "device_architecture": hw.deviceArchitecture,
      "compute_preference": preference.rawValue,
      "llm_preference": (llmPreference ?? preference).rawValue,
      "flow_enc_preference": (flowEncPreference ?? preference).rawValue,
      "flow_est_preference": (flowEstPreference ?? preference).rawValue,
      "hift_preference": (hiftPreference ?? preference).rawValue,
      "voice": voice ?? "per-language",
      "model_path": resolvedBase,
      "refs_dir": resolvedRefs,
      "allow_prompt_match": String(allowPromptMatch),
      "prefill_block": String(prefillBlock),
      "function_cache": "per-model",
      "sampler": self.sampler.rawValue,
      "flow_steps": String(flowSteps),
      "flow_est_precision": config.flowEstPrecision ?? "unrecorded",
      "flow_token_buckets": config.flowBuckets.map(String.init).joined(separator: ","),
      "hift_mel_buckets": config.hiftBuckets.map(String.init).joined(separator: ","),
      "flow_chunk_tokens": String(config.flowChunkTokens ?? 0),
      "chunk_tokens": String(chunkTokens),
      "chunk_policy": self.chunkPolicy.rawValue,
      "streaming_strategy": config.streamMode,
      "native_streaming": "false",
      "delivery_mode": "prefix",
      "sample_rate": "\(config.sampleRate)",
    ]
  }

  private func textEmbed(_ tokenId: Int32) throws -> [Float] {
    let h = config.hiddenSize
    let start = Int(tokenId) * h
    guard start >= 0, start + h <= textEmbedData.count / 2 else {
      throw CoreAIBackendError.invalidOutput("No CosyVoice text embedding for \(tokenId)")
    }
    let row = textEmbedData.withUnsafeBytes { raw in
      raw.bindMemory(to: Float16.self)[start..<(start + h)].map(Float.init)
    }
    guard row.allSatisfy(\.isFinite) else {
      throw CoreAIBackendError.invalidOutput("Non-finite CosyVoice text embedding for \(tokenId)")
    }
    return row
  }

  // Reference IDs and sampled IDs have both been checked against speechTokenSize.
  private func speechEmbed(_ tokenId: Int32) -> [Float] {
    let start = Int(tokenId) * config.hiddenSize
    return Array(speechEmbeds[start..<(start + config.hiddenSize)])
  }

  static func rasSample(
    logits: [Float],
    decoded: [Int32],
    ignoreEos: Bool,
    config: CosyVoiceCoreAIConfig,
    sampler: CosyVoiceSampler,
    rng: inout CosyVoiceSeededRNG,
    topP: Float = 0.8,
    winSize: Int = 10,
    tauR: Float = 0.1
  ) throws -> Int32 {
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
    guard sumExp.isFinite, sumExp > 0 else {
      throw CoreAIBackendError.invalidOutput("Invalid CosyVoice sampling probabilities")
    }
    let invSum = 1.0 / sumExp
    for i in 0..<probs.count { probs[i] *= invSum }

    // Top-p & top-k nucleus
    let sorted = sampler.ranked(probs)
    var candIdx: [Int] = []
    var candProb: [Float] = []
    var cum: Float = 0
    for (idx, p) in sorted {
      if cum < topP && candIdx.count < CosyVoiceSampler.topK {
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
    guard var chosen = candIdx.last else {
      throw CoreAIBackendError.invalidOutput("Empty CosyVoice sampling candidates")
    }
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

  /// Legacy single-utterance demo and smoke tests may reproduce the prompt. Such samples are
  /// marked in the metrics. The benchmark entry point below rejects them by default.
  public func synthesize(
    text: String,
    voice: String? = nil,
    seed: UInt64 = 42
  ) async throws -> (samples: [Float], metrics: CoreAICosyVoiceMetrics) {
    var samples: [Float] = []
    let metrics = try await run(
      text: text, voice: voice ?? fixedVoice ?? "zh_male", seed: seed, stream: false,
      allowMatch: true
    ) { chunk, _ in samples = chunk }
    return (samples, metrics)
  }

  public func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void)
    async throws
  {
    _ = try await run(
      text: request.text, voice: fixedVoice ?? (request.lang == "en-US" ? "en_male" : "zh_male"),
      seed: request.seed, stream: request.stream, allowMatch: allowPromptMatch,
      language: request.lang, emit: emit)
  }

  private func run(
    text: String, voice: String, seed: UInt64, stream: Bool, allowMatch: Bool,
    language: String? = nil, emit: ([Float], Int) -> Void
  ) async throws -> CoreAICosyVoiceMetrics {
    let tStart = DispatchTime.now().uptimeNanoseconds
    try requestLock.withLock {
      guard !active else {
        throw CoreAIBackendError.invalidOutput("Concurrent CosyVoice requests are unsupported")
      }
      active = true
      completed = nil
    }
    defer { requestLock.withLock { active = false } }
    try Task.checkCancellation()
    if let language, language != "zh-CN", language != "en-US" {
      throw CoreAIBackendError.invalidOutput("Unsupported CosyVoice language \(language)")
    }
    guard let ref = refs[voice] else {
      throw CoreAIBackendError.invalidOutput("Unknown CosyVoice reference \(voice)")
    }
    let promptMatched = try ref.checkTarget(text, allowMatch: allowMatch)
    let promptTextIds = tokenizer.encode(ref.promptText)
    let textIds = tokenizer.encode(text)
    guard !promptTextIds.isEmpty, version != .v3 || promptTextIds.contains(151_646) else {
      throw CoreAIBackendError.invalidOutput("Invalid CosyVoice reference text tokens")
    }
    let budget = try CosyVoiceTokenBudget(
      config: config, promptText: promptTextIds.count, promptSpeech: ref.tokens.count,
      text: textIds.count)
    var schedule = try CosyVoicePrefixSchedule(
      config: config, prompt: ref.tokens.count,
      hop: stream ? chunkTokens : max(1, config.flowChunkTokens ?? 0),
      policy: stream ? chunkPolicy : .fixed)
    // Eight Mel frames as in the v2 HiFT cache, shortened for very small experimental hops.
    let overlap = stream ? min(8 * 480, chunkTokens * 480) : 0
    var pcm = CosyVoicePCMTail(overlap: overlap)
    var chunks: [CoreAICosyVoiceChunkMetrics] = []

    let llmFn = try llmModel.load(decode.name)
    let prefillFn = try prefill.map { try llmModel.load($0.name) }
    let prefix = CosyVoicePrefill(
      promptText: promptTextIds, text: textIds, promptSpeech: ref.tokens, block: prefill?.width ?? 1)
    // One independent FP16 pair per utterance, shared by every entry and all streamed chunks.
    let shape = [config.numLayers, config.numKVHeads, config.maxSeqLen, config.headDim]
    let zeros = [Float16](repeating: 0, count: shape.reduce(1, *))
    var kState = NDArray(scalars: zeros, shape: shape)
    var vState = NDArray(scalars: zeros, shape: shape)
    var cursor = CosyVoiceLLMCursor(capacity: config.maxSeqLen)
    var lastLogits: [Float] = []

    func embedding(_ input: CosyVoicePrefill.Input) throws -> [Float] {
      switch input {
      case .sos: return sosEmbed
      case .text(let id): return try textEmbed(id)
      case .task: return taskEmbed
      case .speech(let id): return speechEmbed(id)
      }
    }

    func runStep(_ xVec: [Float], _ fn: InferenceFunction, _ entry: LLMEntry) async throws {
      try Task.checkCancellation()
      let width = entry.width
      let batch = try cursor.take(width)
      var states = InferenceFunction.MutableViews()
      states.insert(&kState, for: entry.k)
      states.insert(&vState, for: entry.v)
      var out = try await fn.run(
        inputs: [
          "x": NDArray(scalars: xVec, shape: [1, width, config.hiddenSize]),
          "pos": NDArray(scalars: batch.positions, shape: [width]),
          "attn_mask": NDArray(scalars: batch.attention, shape: [1, 1, width, config.maxSeqLen]),
        ],
        states: states
      )
      do {
        lastLogits = try Self.floats(
          out.remove("logits")?.ndArray, "logits", [1, config.vocabOutSize])
      } catch CoreAIBackendError.invalidOutput(let reason) {
        // A failed graph may already have mutated its request-local state. Only
        // inspect it on the error path. Never continue sampling or reuse this KV.
        let k = Self.firstInvalidLayer(kState)
        let v = Self.firstInvalidLayer(vState)
        throw CoreAIBackendError.invalidOutput(
          "\(reason) in \(entry.name) positions \(cursor.position - width)..<\(cursor.position)"
            + ", first invalid layer (zero-based) K=\(k) V=\(v)")
      }
    }

    if let prefill, let prefillFn {
      for range in prefix.blocks {
        var block: [Float] = []
        block.reserveCapacity(prefill.width * config.hiddenSize)
        for input in prefix.inputs[range] { block.append(contentsOf: try embedding(input)) }
        try await runStep(block, prefillFn, prefill)
      }
    }
    for input in prefix.inputs[prefix.remainder] {
      try await runStep(embedding(input), llmFn, decode)
    }
    guard cursor.position == budget.prefill else {
      throw CoreAIBackendError.invalidOutput("Incorrect CosyVoice prefill length")
    }
    let llmPrefillMs = Self.elapsed(tStart)

    var rng = CosyVoiceSeededRNG(seed: seed)
    var genTokens: [Int32] = []
    genTokens.reserveCapacity(budget.maximum)
    var llmArMs = 0.0
    var samplingMs = 0.0
    var arStart = DispatchTime.now().uptimeNanoseconds
    let stopToken: Int32
    while true {
      try Task.checkCancellation()
      let sampleStart = DispatchTime.now().uptimeNanoseconds
      let token = try Self.rasSample(
        logits: lastLogits, decoded: genTokens, ignoreEos: genTokens.count < budget.minimum,
        config: config, sampler: sampler, rng: &rng)
      samplingMs += Self.elapsed(sampleStart)
      if try budget.isStop(token, generated: genTokens.count, config: config) {
        stopToken = token
        llmArMs += Self.elapsed(arStart)
        break
      }
      genTokens.append(token)
      if stream, genTokens.count == schedule.next, genTokens.count < budget.maximum {
        llmArMs += Self.elapsed(arStart)
        // The AR cache survives across callbacks. Flow and HiFT still rerun the full prefix.
        let part = try await render(
          ref: ref, tokens: genTokens, lookahead: schedule.lookahead, pcm: &pcm)
        try Task.checkCancellation()
        emit(part.samples, sampleRate)
        chunks.append(part.metrics)
        schedule.advance()
        arStart = DispatchTime.now().uptimeNanoseconds
      }
      try await runStep(speechEmbed(token), llmFn, decode)
    }
    let final = try await render(ref: ref, tokens: genTokens, lookahead: 0, pcm: &pcm)
    guard pcm.emitted == genTokens.count * config.tokenMelRatio * 480 else {
      throw CoreAIBackendError.invalidOutput("Inconsistent CosyVoice sample count")
    }
    try Task.checkCancellation()
    emit(final.samples, sampleRate)
    try Task.checkCancellation()
    chunks.append(final.metrics)
    let totalMs = Self.elapsed(tStart)
    let audioSec = Double(pcm.emitted) / Double(sampleRate)
    let metrics = CoreAICosyVoiceMetrics(
      version: version.rawValue, voice: voice, promptMatched: promptMatched,
      promptTextTokens: promptTextIds.count, promptSpeechTokens: ref.tokens.count,
      promptMelFrames: ref.melLen, textTokens: textIds.count, prefillTokens: budget.prefill,
      prefillBlock: prefill?.width ?? 1, prefillCalls: prefix.blocks.count + prefix.remainder.count,
      prefillBlockCalls: prefix.blocks.count, tokenLimit: budget.maximum, speechCodes: genTokens,
      stopToken: stopToken, isEOS: stopToken == config.eosToken,
      flowSteps: flowSteps, streamMode: stream ? config.streamMode : "whole",
      chunkTokens: stream ? chunkTokens : 0, chunkPolicy: stream ? chunkPolicy.rawValue : nil,
      lookaheadTokens: stream ? schedule.lookahead : 0,
      overlapSamples: overlap, chunks: chunks, pcmCopyMs: chunks.reduce(0) { $0 + $1.pcmCopyMs },
      computePreference: preference.rawValue, deviceArchitecture: AIModel.deviceArchitectureName,
      specializeLlmMs: specializeLlmMs, specializeFlowEncMs: specializeFlowEncMs,
      specializeFlowEstMs: specializeFlowEstMs, specializeHiftMs: specializeHiftMs,
      llmPrefillMs: llmPrefillMs, llmArMs: llmArMs,
      sampler: sampler.rawValue, samplingMs: samplingMs, arTokens: genTokens.count,
      msPerToken: llmArMs / Double(genTokens.count),
      flowMs: chunks.reduce(0) { $0 + $1.flowEncMs + $1.flowEstMs },
      hiftMs: chunks.reduce(0) { $0 + $1.hiftMs },
      totalMs: totalMs, audioSec: audioSec, rtf: totalMs / (audioSec * 1000),
      peakAbs: pcm.peak, allFinite: true)
    requestLock.withLock { completed = metrics }
    return metrics
  }

  private func render(
    ref: CosyVoiceRefPack, tokens: [Int32], lookahead: Int, pcm: inout CosyVoicePCMTail
  ) async throws -> (samples: [Float], metrics: CoreAICosyVoiceChunkMetrics) {
    try Task.checkCancellation()
    let start = DispatchTime.now().uptimeNanoseconds
    let decoded = tokens.count - lookahead
    let buckets = try config.buckets(
      prompt: ref.tokens.count, generated: tokens.count, decoded: decoded)
    let encBucket = buckets.encoder
    let estBucket = buckets.estimator
    let hiftBucket = buckets.hift
    let allTokens = ref.tokens + tokens
    let padding = encBucket - allTokens.count
    let tokBuf = allTokens + Array(repeating: Int32(0), count: padding)
    let tokMask =
      Array(repeating: Float(1), count: allTokens.count)
      + Array(repeating: Float(0), count: padding)

    let encFn = try flowEncModel.load("enc_\(encBucket)")
    var encOut = try await encFn.run(inputs: [
      "tokens": NDArray(scalars: tokBuf, shape: [1, encBucket]),
      "token_mask": NDArray(scalars: tokMask, shape: [1, encBucket]),
      "spk_emb": NDArray(scalars: ref.spkEmb, shape: [1, 192]),
    ])
    let muStride = encBucket * config.tokenMelRatio
    let muFull = try Self.floats(encOut.remove("mu")?.ndArray, "mu", [1, 80, muStride])
    let spkProj = try Self.floats(encOut.remove("spk_proj")?.ndArray, "spk_proj", [1, 80])
    let encEnd = DispatchTime.now().uptimeNanoseconds

    let promptMelLen = ref.melLen
    let genMelLen = decoded * config.tokenMelRatio
    let totalMelLen = promptMelLen + genMelLen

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

    let estFn = try flowEstModel.load("est_\(estBucket)")
    let maskND = NDArray(scalars: maskIn, shape: [2, 1, estBucket])
    let muND = NDArray(scalars: muIn, shape: [2, 80, estBucket])
    let spksND = NDArray(scalars: spksIn, shape: [2, 80])
    let condND = NDArray(scalars: condIn, shape: [2, 80, estBucket])

    var tCur: Float = 0
    var xIn = [Float](repeating: 0, count: 2 * 80 * estBucket)
    let halfSize = 80 * estBucket
    let cfgRate = config.cfgRate

    for step in 1...flowSteps {
      try Task.checkCancellation()
      let tNext = Float(1 - cos((Double(step) / Double(flowSteps)) * 0.5 * Double.pi))
      let dt = tNext - tCur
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
      let dphi = try Self.floats(
        estOut.remove("dphi_dt")?.ndArray, "dphi_dt step \(step)", [2, 80, estBucket])
      tCur = tNext
      for c in 0..<80 {
        let row = c * estBucket
        for f in 0..<totalMelLen {
          let idx = row + f
          let v = (1.0 + cfgRate) * dphi[idx] - cfgRate * dphi[halfSize + idx]
          x[idx] += dt * v
        }
      }
    }
    guard x.allSatisfy(\.isFinite) else {
      throw CoreAIBackendError.invalidOutput("Non-finite CosyVoice Flow result")
    }
    try Task.checkCancellation()
    let flowEnd = DispatchTime.now().uptimeNanoseconds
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

    let hiftFn = try hiftModel.load("hift_\(hiftBucket)")
    var hiftOut = try await hiftFn.run(inputs: [
      "mel": NDArray(scalars: melBuf, shape: [1, 80, hiftBucket])
    ])
    let hiftEnd = DispatchTime.now().uptimeNanoseconds
    let rawAudio = try Self.floats(
      hiftOut.remove("audio")?.ndArray, "audio", [1, hiftBucket * 480])
    let final = lookahead == 0
    let samples = try pcm.consume(Array(rawAudio.prefix(genMelLen * 480)), final: final)
    let metrics = CoreAICosyVoiceChunkMetrics(
      generatedTokens: tokens.count, decodedTokens: decoded,
      encoderBucket: encBucket, estimatorBucket: estBucket, hiftBucket: hiftBucket,
      flowEncMs: Self.elapsed(start, encEnd), flowEstMs: Self.elapsed(encEnd, flowEnd),
      hiftMs: Self.elapsed(flowEnd, hiftEnd), pcmCopyMs: Self.elapsed(hiftEnd),
      emittedSamples: samples.count, overlapRMSE: pcm.overlapRMSE, final: final)
    return (samples, metrics)
  }

  private static func elapsed(
    _ start: UInt64, _ end: UInt64 = DispatchTime.now().uptimeNanoseconds
  ) -> Double {
    Double(end &- start) / 1_000_000
  }

  private static func firstInvalidLayer(_ state: NDArray) -> String {
    let view = state.view(as: Float16.self)
    guard view.isContiguous, let layers = state.shape.first, layers > 0 else { return "unknown" }
    let stride = state.shape.dropFirst().reduce(1, *)
    guard stride > 0 else { return "unknown" }
    return view.withUnsafePointer { ptr, _, _ in
      let buffer = UnsafeBufferPointer(start: ptr, count: layers * stride)
      guard let first = buffer.firstIndex(where: { !$0.isFinite }) else { return "none" }
      return String(first / stride)
    }
  }

  static func floats(_ nd: NDArray?, _ name: String, _ shape: [Int]) throws -> [Float] {
    guard let nd, nd.scalarType == .float32, nd.shape == shape else {
      throw CoreAIBackendError.invalidOutput(
        "Expected CosyVoice \(name) Float32 \(shape), got \(String(describing: nd?.shape))")
    }
    let view = nd.view(as: Float.self)
    guard view.isContiguous else {
      throw CoreAIBackendError.invalidOutput("Non-contiguous CosyVoice \(name)")
    }
    let values = view.withUnsafePointer { ptr, _, _ in
      Array(UnsafeBufferPointer(start: ptr, count: shape.reduce(1, *)))
    }
    guard values.allSatisfy(\.isFinite) else {
      let nanCount = values.lazy.filter(\.isNaN).count
      let infCount = values.lazy.filter(\.isInfinite).count
      throw CoreAIBackendError.invalidOutput(
        "Non-finite CosyVoice \(name) (nan=\(nanCount), inf=\(infCount), n=\(values.count))")
    }
    return values
  }
}
