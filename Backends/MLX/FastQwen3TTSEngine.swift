import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN
import Tokenizers

// MARK: - Prefix KV Cache snapshot

struct PrefixCacheEntry {
  let kvStates: [(MLXArray, MLXArray)]
  let offset: Int
  let bufferBytes: Int

  var payloadBytes: Int {
    kvStates.reduce(0) { $0 + $1.0.nbytes + $1.1.nbytes }
  }
}

// MARK: - Complete Fast Qwen3-TTS Engine

final class FastQwen3TTSEngine: @unchecked Sendable {
  let modelConfig: FastQwen3ModelConfig
  let reference: MLXReference?
  let tokenizerConfig: FastTokenizerConfig
  let talker: FastTalkerModel
  let decoder: FastQwen3SpeechDecoder
  let tokenizer: Tokenizers.Tokenizer
  let sampleRate: Int
  let decoderDType: FastDecoderDType

  // Precomputed static tensors (zero per-step allocations!)
  var talkerCosTable: MLXArray
  var talkerSinTable: MLXArray
  let cpCosTable: MLXArray
  let cpSinTable: MLXArray
  let ropeView: Bool
  let suppressMask: MLXArray
  let ttsBosEmbed: MLXArray
  let ttsEosEmbed: MLXArray
  let ttsPadEmbed: MLXArray
  let codecPadEmbed: MLXArray
  let codecPromptEmbed: MLXArray
  let eosTokenArray: MLXArray
  let modelDType: DType

  // Static-KV compiled Talker parameters
  static let staticMaxLen = 256
  let staticPositions: MLXArray

  // Compiled graphs
  var compiledCP: (([MLXArray]) -> [MLXArray])?
  var compiledTalkerStep: (([MLXArray]) -> [MLXArray])?
  let cpCompiledEnabled: Bool
  let talkerCompiledEnabled: Bool
  let captureWeights: FastQwen3Target

  // A separate, one-shot KV cache builds each (speaker, language, instruction) prefix.
  let compactPrefix: Bool
  var prefixCache: [String: PrefixCacheEntry] = [:]

  var prefixCacheCount: Int { prefixCache.count }
  var isCodePredictorCompiled: Bool { compiledCP != nil }
  var isTalkerStepCompiled: Bool { compiledTalkerStep != nil }

  init(
    modelConfig: FastQwen3ModelConfig,
    reference: MLXReference?,
    tokenizerConfig: FastTokenizerConfig,
    talker: FastTalkerModel,
    decoder: FastQwen3SpeechDecoder,
    tokenizer: Tokenizers.Tokenizer,
    decoderDType: FastDecoderDType,
    modelDType: DType,
    enableCompile: Bool,
    compileTalker: Bool,
    captureWeights: FastQwen3Target,
    compactPrefix: Bool,
    ropeView: Bool = false
  ) {
    self.modelConfig = modelConfig
    self.reference = reference
    self.tokenizerConfig = tokenizerConfig
    self.talker = talker
    self.decoder = decoder
    self.tokenizer = tokenizer
    self.sampleRate = tokenizerConfig.outputSampleRate
    self.decoderDType = decoderDType
    self.modelDType = modelDType
    self.captureWeights = captureWeights
    self.compactPrefix = compactPrefix
    self.ropeView = ropeView

    let tc = modelConfig.talkerConfig
    let (tCos, tSin) = buildRoPETable(
      dim: tc.headDim, maxLen: 2048, base: tc.ropeTheta, dtype: modelDType, ropeView: ropeView)
    let (cCos, cSin) = buildRoPETable(
      dim: tc.codePredictorConfig.headDim, maxLen: 16, base: tc.codePredictorConfig.ropeTheta,
      dtype: modelDType, ropeView: ropeView)
    self.talkerCosTable = tCos
    self.talkerSinTable = tSin
    self.cpCosTable = cCos
    self.cpSinTable = cSin

    // Precompute suppress mask: -inf for [vocabSize-1024 ..< vocabSize] except eosTokenId.
    var maskVals = [Float](repeating: 0.0, count: tc.vocabSize)
    for i in (tc.vocabSize - 1024)..<tc.vocabSize where i != tc.codecEosTokenId {
      maskVals[i] = -Float.infinity
    }
    self.suppressMask = MLXArray(maskVals).reshaped(1, tc.vocabSize).asType(modelDType)

    // Precompute constant TTS / codec special embeddings once at load.
    let ttsTokens = MLXArray([
      Int32(modelConfig.ttsBosTokenId),
      Int32(modelConfig.ttsEosTokenId),
      Int32(modelConfig.ttsPadTokenId),
    ]).reshaped(1, 3)
    let ttsEmbeds = talker.textProjection(talker.model.textEmbedding(ttsTokens))
    self.ttsBosEmbed = ttsEmbeds[0..., 0..<1, 0...]
    self.ttsEosEmbed = ttsEmbeds[0..., 1..<2, 0...]
    self.ttsPadEmbed = ttsEmbeds[0..., 2..<3, 0...]

    let codecSuffix = talker.model.codecEmbedding(
      MLXArray([Int32(tc.codecPadId), Int32(tc.codecBosId)]).reshaped(1, 2))
    self.codecPadEmbed = codecSuffix[0..., 0..<1, 0...]
    // Base ICL follows codec BOS with one sum of all codebook embeddings
    // per reference frame. The reference is fixed for the engine's lifetime.
    var codecPrompt = codecSuffix[0..., 1..<2, 0...]
    if let codes = reference?.speechCodes {
      var embedded = talker.model.codecEmbedding(codes[0..., 0, 0...])
      for (i, embedding) in talker.codePredictor.codecEmbedding.enumerated() {
        embedded = embedded + embedding(codes[0..., i + 1, 0...])
      }
      codecPrompt = concatenated([codecPrompt, embedded], axis: 1)
    }
    self.codecPromptEmbed = ttsPadEmbed + codecPrompt
    self.eosTokenArray = MLXArray([Int32(tc.codecEosTokenId)]).reshaped(1, 1)
    self.staticPositions = MLXArray(Int32(0)..<Int32(Self.staticMaxLen)).reshaped(
      1, 1, 1, Self.staticMaxLen)

    eval(
      talkerCosTable, talkerSinTable, cpCosTable, cpSinTable,
      suppressMask, ttsBosEmbed, ttsEosEmbed, ttsPadEmbed,
      codecPadEmbed, codecPromptEmbed, eosTokenArray, staticPositions
    )
    self.cpCompiledEnabled = enableCompile
    self.talkerCompiledEnabled = enableCompile && compileTalker
  }

  // MARK: - Compiled CodePredictor wrapper

  func ensureCompiledCodePredictor(temperature: Float, topK: Int) -> (([MLXArray]) -> [MLXArray])? {
    guard cpCompiledEnabled else { return nil }
    if let compiledCP { return compiledCP }
    let cp = talker.codePredictor
    let cosT = cpCosTable
    let sinT = cpSinTable
    // mlx-swift 0.33.1 captures unlisted weights at trace time. Never replace weights
    // after loading. The caller supplies fresh hidden state, embeddings and noise.
    let inputs: [any Updatable] = captureWeights.includesCP ? [] : [cp]
    let fn = MLX.compile(inputs: inputs, shapeless: false) { arrays in
      let codeHidden = arrays[0]
      let code0Embed = arrays[1]
      let gumbel = arrays[2]
      let (codes, embedSum) = cp.predictAllResidualCodes(
        codeHidden: codeHidden,
        code0Embed: code0Embed,
        gumbel: gumbel,
        cosTable: cosT,
        sinTable: sinT,
        temperature: temperature,
        topK: topK
      )
      return [codes, embedSum]
    }
    self.compiledCP = fn
    return fn
  }

  func ensureCompiledTalkerStep() -> (([MLXArray]) -> [MLXArray])? {
    guard talkerCompiledEnabled else { return nil }
    if let compiledTalkerStep { return compiledTalkerStep }
    let tModel = talker
    let numLayers = tModel.model.layers.count
    let posTable = staticPositions
    // Position, RoPE slices and every KV buffer remain explicit graph arguments.
    let inputs: [any Updatable] = captureWeights.includesTalker ? [] : [tModel]
    let fn = MLX.compile(inputs: inputs, shapeless: false) { arrays in
      // arrays: [xIn, posScalar, cos, sin, k0..k{L-1}, v0..v{L-1}]
      let xIn = arrays[0]
      let posScalar = arrays[1]
      let cos = arrays[2]
      let sin = arrays[3]
      let kBufs = Array(arrays[4..<(4 + numLayers)])
      let vBufs = Array(arrays[(4 + numLayers)..<(4 + 2 * numLayers)])
      let (logits, hidden, kOut, vOut) = tModel.forwardStaticKV(
        xIn: xIn,
        posScalar: posScalar,
        cos: cos,
        sin: sin,
        kBufs: kBufs,
        vBufs: vBufs,
        staticPositions: posTable
      )
      return [logits, hidden] + kOut + vOut
    }
    self.compiledTalkerStep = fn
    return fn
  }

  // Long instructions also use RoPE when their prefix is cached at load time.
  func ensureTalkerPositions(_ count: Int) {
    guard count > talkerCosTable.dim(1) else { return }
    let tc = modelConfig.talkerConfig
    let newLen = min(tc.maxPositionEmbeddings, max(talkerCosTable.dim(1) * 2, count))
    let (c, s) = buildRoPETable(
      dim: tc.headDim, maxLen: newLen, base: tc.ropeTheta, dtype: modelDType, ropeView: ropeView)
    talkerCosTable = c
    talkerSinTable = s
    eval(talkerCosTable, talkerSinTable)
  }

  // MARK: - Generation (whole-sentence & native streaming)

  func generate(
    text: String,
    speaker: String,
    instruction: String?,
    language: String,
    temperature: Float,
    topK: Int,
    repetitionPenalty: Float,
    maxTokens: Int,
    frameMultiplier: Int,
    reportBudget: (FastFrameBudget) -> Void,
    seed: UInt64,
    stream: Bool,
    streaming: MLXStreamingSettings,
    trace: (([MLXArray]) -> Void)?,
    emit: @escaping @Sendable ([Float], Int) -> Void
  ) throws -> (samples: Int, tokens: Int, firstChunkMs: Double?, eosTokenID: Int) {
    let startNanos = DispatchTime.now().uptimeNanoseconds
    let tc = modelConfig.talkerConfig
    let numResidual = tc.numCodeGroups - 1
    let cpVocab = tc.codePredictorConfig.vocabSize

    // Seed MLX global PRNG deterministically per request.
    MLXRandom.seed(seed)

    // Restore prefix KV cache (or build on first use).
    let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
    if prefixCache[key] == nil {
      _ = try buildPrefixCache(speaker: speaker, language: language, instruction: instruction)
    }
    let cache = try restorePrefixCache(
      speaker: speaker, language: language, instruction: instruction)
    let (variableEmbeds, targetTokenCount) = try buildVariableTextEmbeds(text: text)
    let referenceCodes = reference?.speechCodes
    guard
      let budget = FastFrameBudget(
        targetTokenCount: targetTokenCount, prefillTokens: cache[0].offset + variableEmbeds.dim(1),
        maxTokens: maxTokens, multiplier: frameMultiplier, talkerContext: tc.maxPositionEmbeddings,
        decoderContext: tokenizerConfig.decoderConfig.maxPositionEmbeddings,
        referenceFrames: referenceCodes?.dim(2) ?? 0, stream: stream)
    else {
      throw MLXBackendError.invalidConfiguration(
        "Fast requires available Talker and decoder positions after prefill")
    }
    reportBudget(budget)
    let effectiveMaxTokens = budget.frameLimit
    ensureTalkerPositions(budget.prefillTokens + effectiveMaxTokens)

    // Prefill variable text tokens (prefix KV already restored!).
    var (logits, hidden) = talker.forward(
      variableEmbeds, cosTable: talkerCosTable, sinTable: talkerSinTable, cache: cache)

    let numLayers = talker.model.layers.count
    let talkerStepFn = ensureCompiledTalkerStep()
    var staticKBufs: [MLXArray]? = nil
    var staticVBufs: [MLXArray]? = nil
    var staticPos = cache[0].offset
    if talkerStepFn != nil && staticPos < Self.staticMaxLen {
      let padLen = Self.staticMaxLen - staticPos
      var kb: [MLXArray] = []
      var vb: [MLXArray] = []
      kb.reserveCapacity(numLayers)
      vb.reserveCapacity(numLayers)
      for i in 0..<numLayers {
        let st = cache[i].state
        guard st.count == 2 else {
          kb.removeAll()
          break
        }
        let kPad = padded(st[0], widths: [.init(0), .init(0), .init((0, padLen)), .init(0)])
        let vPad = padded(st[1], widths: [.init(0), .init(0), .init((0, padLen)), .init(0)])
        kb.append(kPad)
        vb.append(vPad)
      }
      if kb.count == numLayers {
        staticKBufs = kb
        staticVBufs = vb
      }
    }

    let cpFn = ensureCompiledCodePredictor(temperature: temperature, topK: topK)
    var decodedTokens = 0
    var totalSamples = 0
    var firstChunkMs: Double? = nil
    var pendingWav: MLXArray? = nil

    func emitWav(_ wav: MLXArray) throws {
      eval(wav)
      let samples = wav.asArray(Float.self)
      guard wav.ndim == 1, !samples.isEmpty, samples.allSatisfy({ $0.isFinite }) else {
        throw MLXBackendError.invalidConfiguration(
          "Fast decoder returned empty, non-finite or non-mono audio (shape=\(wav.shape))")
      }
      emit(samples, sampleRate)
      totalSamples += samples.count
      if firstChunkMs == nil {
        firstChunkMs = elapsedMs(since: startNanos)
      }
    }

    func drainPendingWav() throws {
      guard let wav = pendingWav else { return }
      pendingWav = nil
      try emitWav(wav)
    }

    if stream {
      decoder.resetStreamingState()
      if let referenceCodes {
        let start = referenceCodes.dim(2) - budget.decoderReferenceFrames
        eval(decoder.streamingStep(referenceCodes[0..., 0..., start...]))
      }
    }
    defer {
      if stream {
        decoder.resetStreamingState()
      }
    }

    var generatedCodes: [MLXArray] = []
    generatedCodes.reserveCapacity(effectiveMaxTokens)
    // No per-frame readback: only snapshot the already evaluated codes at return.
    defer { trace?(generatedCodes) }
    var seenTalkerTokens = Set<Int>()

    // Helper to compute one step's (nextToken, allCodes16, nextInputEmbeds) given (logits, hidden).
    func buildNextStep(
      stepLogits: MLXArray,
      stepHidden: MLXArray,
      stepRepTokens: Set<Int>
    ) -> (nextToken: MLXArray, allCodes: MLXArray, nextInput: MLXArray, isEOS: MLXArray) {
      var l2d = stepLogits.squeezed(axis: 1) + suppressMask  // [1, vocabSize]
      if repetitionPenalty != 1.0 && !stepRepTokens.isEmpty {
        let ids = stepRepTokens.filter { $0 < tc.vocabSize }.map { Int32($0) }
        if !ids.isEmpty {
          let idArr = MLXArray(ids).reshaped(1, -1)
          let selected = takeAlong(l2d, idArr, axis: -1)
          let penalized = which(
            selected .< 0, selected * repetitionPenalty, selected / repetitionPenalty)
          l2d = putAlong(l2d, idArr, values: penalized, axis: -1)
        }
      }
      let code0Gumbel = MLXRandom.gumbel([1, tc.vocabSize], dtype: .float32)
      let nextToken = sampleLogitsCompiled(
        l2d, gumbel: code0Gumbel, temperature: temperature, topK: topK,
        preserveEOS: reference == nil ? nil : eosTokenArray)
      let isEOS = nextToken .== eosTokenArray

      let code0Embed = talker.model.codecEmbedding(nextToken)  // [1, 1, H]
      let cpGumbel = MLXRandom.gumbel([numResidual, cpVocab], dtype: .float32)
      let residualCodes: MLXArray
      let residualEmbedSum: MLXArray
      if let cpFn {
        let out = cpFn([stepHidden, code0Embed, cpGumbel])
        residualCodes = out[0]
        residualEmbedSum = out[1]
      } else {
        (residualCodes, residualEmbedSum) = talker.codePredictor.predictAllResidualCodes(
          codeHidden: stepHidden,
          code0Embed: code0Embed,
          gumbel: cpGumbel,
          cosTable: cpCosTable,
          sinTable: cpSinTable,
          temperature: temperature,
          topK: topK
        )
      }
      let allCodes = concatenated([nextToken, residualCodes], axis: 1)  // [1, 16]
      let nextInput = ttsPadEmbed + code0Embed + residualEmbedSum
      return (nextToken, allCodes, nextInput, isEOS)
    }

    // Launch step 0 and run AR loop with 2-stage GPU pipelining + overlapped streaming decode.
    var step = 0
    var observedEOS: Int?
    while step < effectiveMaxTokens {
      try Task.checkCancellation()
      let cur = buildNextStep(
        stepLogits: logits, stepHidden: hidden, stepRepTokens: seenTalkerTokens)
      asyncEval(cur.nextToken, cur.isEOS, cur.allCodes, cur.nextInput)

      // Queue speculative next Talker forward before synchronizing on cur so the GPU
      // transitions immediately from CodePredictor -> Talker without a host bubble.
      // Talker uses no RNG, so discarding 1 speculative forward on EOS is bit-exact.
      let hasNext = (step + 1) < effectiveMaxTokens
      var nextLogits: MLXArray? = nil
      var nextHidden: MLXArray? = nil
      if hasNext {
        if let talkerStepFn, let kb = staticKBufs, let vb = staticVBufs,
          staticPos < Self.staticMaxLen
        {
          let posScalar = MLXArray(Int32(staticPos))
          let cosSlice = talkerCosTable[0..., staticPos..<(staticPos + 1), 0...]
          let sinSlice = talkerSinTable[0..., staticPos..<(staticPos + 1), 0...]
          let out = talkerStepFn([cur.nextInput, posScalar, cosSlice, sinSlice] + kb + vb)
          let nl = out[0]
          let nh = out[1]
          let newK = Array(out[2..<(2 + numLayers)])
          let newV = Array(out[(2 + numLayers)..<(2 + 2 * numLayers)])
          staticKBufs = newK
          staticVBufs = newV
          staticPos += 1
          nextLogits = nl
          nextHidden = nh
          asyncEval([nl, nh] + newK + newV)
        } else {
          // Seamless fallback when sequence exceeds staticMaxLen.
          if let kb = staticKBufs, let vb = staticVBufs {
            for i in 0..<numLayers {
              if let kv = cache[i] as? KVCacheSimple {
                kv.state = [
                  kb[i][0..., 0..., ..<staticPos, 0...], vb[i][0..., 0..., ..<staticPos, 0...],
                ]
              }
            }
            staticKBufs = nil
            staticVBufs = nil
          }
          let ns = talker.forward(
            cur.nextInput, cosTable: talkerCosTable, sinTable: talkerSinTable, cache: cache)
          nextLogits = ns.0
          nextHidden = ns.1
          asyncEval(ns.0, ns.1)
        }
      }

      // Overlap CPU readback/emit of the previous streaming audio chunk with GPU AR work!
      if stream {
        try drainPendingWav()
      }

      let tokenId = Int(cur.nextToken[0, 0].item(Int32.self))
      if cur.isEOS.item(Bool.self) {
        observedEOS = tokenId
        break
      }
      seenTalkerTokens.insert(tokenId)
      generatedCodes.append(cur.allCodes)

      // Streaming decode chunk if enough new tokens arrived.
      if stream,
        let range = streaming.nextFastChunk(decoded: decodedTokens, generated: generatedCodes.count)
      {
        let chunkCodes = stacked(Array(generatedCodes[range]), axis: 1).transposed(0, 2, 1)
        let wav = decoder.streamingStep(chunkCodes)
        decodedTokens = range.upperBound
        if firstChunkMs == nil {
          // First chunk: synchronous emit for minimal time-to-first-chunk.
          try emitWav(wav)
        } else {
          // Subsequent chunks: async eval and drain on next iteration while GPU runs AR step.
          asyncEval(wav)
          pendingWav = wav
        }
      }

      if let nl = nextLogits, let nh = nextHidden {
        logits = nl
        hidden = nh
      }
      step += 1
    }

    if stream {
      try drainPendingWav()
    }

    try Task.checkCancellation()
    guard let observedEOS, observedEOS == tc.codecEosTokenId else {
      throw MLXBackendError.truncated(limit: effectiveMaxTokens)
    }
    guard !generatedCodes.isEmpty else {
      return (0, 0, firstChunkMs, observedEOS)
    }

    if stream {
      if let range = streaming.nextFastChunk(
        decoded: decodedTokens, generated: generatedCodes.count, final: true)
      {
        let chunkCodes = stacked(Array(generatedCodes[range]), axis: 1).transposed(0, 2, 1)
        try emitWav(decoder.streamingStep(chunkCodes))
      }
    } else {
      let allCodes = stacked(generatedCodes, axis: 1).transposed(0, 2, 1)
      if let referenceCodes {
        try emitWav(decoder.decode(allCodes, referenceCodes: referenceCodes))
      } else {
        try emitWav(decoder.decode(allCodes))
      }
    }
    let expected = generatedCodes.count * tokenizerConfig.decodeUpsampleRate
    guard totalSamples == expected else {
      throw MLXBackendError.invalidSampleCount(expected: expected, actual: totalSamples)
    }
    return (totalSamples, generatedCodes.count, firstChunkMs, observedEOS)
  }
}
