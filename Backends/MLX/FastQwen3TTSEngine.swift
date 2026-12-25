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
}

// MARK: - Complete Fast Qwen3-TTS Engine

final class FastQwen3TTSEngine: @unchecked Sendable {
  let modelConfig: FastQwen3ModelConfig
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
  let suppressMask: MLXArray
  let ttsBosEmbed: MLXArray
  let ttsEosEmbed: MLXArray
  let ttsPadEmbed: MLXArray
  let codecPadEmbed: MLXArray
  let codecBosEmbed: MLXArray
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

  // Prefix KV cache keyed by "\(speaker.lowercased())|\(language.lowercased())"
  var prefixCache: [String: PrefixCacheEntry] = [:]

  var prefixCacheCount: Int { prefixCache.count }
  var isCodePredictorCompiled: Bool { compiledCP != nil }
  var isTalkerStepCompiled: Bool { compiledTalkerStep != nil }

  init(
    modelConfig: FastQwen3ModelConfig,
    tokenizerConfig: FastTokenizerConfig,
    talker: FastTalkerModel,
    decoder: FastQwen3SpeechDecoder,
    tokenizer: Tokenizers.Tokenizer,
    decoderDType: FastDecoderDType,
    modelDType: DType,
    enableCompile: Bool,
    compileTalker: Bool
  ) {
    self.modelConfig = modelConfig
    self.tokenizerConfig = tokenizerConfig
    self.talker = talker
    self.decoder = decoder
    self.tokenizer = tokenizer
    self.sampleRate = tokenizerConfig.outputSampleRate
    self.decoderDType = decoderDType
    self.modelDType = modelDType

    let tc = modelConfig.talkerConfig
    let (tCos, tSin) = buildRoPETable(
      dim: tc.headDim, maxLen: 2048, base: tc.ropeTheta, dtype: modelDType)
    let (cCos, cSin) = buildRoPETable(
      dim: tc.codePredictorConfig.headDim, maxLen: 16, base: tc.codePredictorConfig.ropeTheta,
      dtype: modelDType)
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
    self.codecBosEmbed = codecSuffix[0..., 1..<2, 0...]
    self.eosTokenArray = MLXArray([Int32(tc.codecEosTokenId)]).reshaped(1, 1)
    self.staticPositions = MLXArray(Int32(0)..<Int32(Self.staticMaxLen)).reshaped(
      1, 1, 1, Self.staticMaxLen)

    eval(
      talkerCosTable, talkerSinTable, cpCosTable, cpSinTable,
      suppressMask, ttsBosEmbed, ttsEosEmbed, ttsPadEmbed,
      codecPadEmbed, codecBosEmbed, eosTokenArray, staticPositions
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
    let fn = MLX.compile(inputs: [cp], shapeless: false) { arrays in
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
    let fn = MLX.compile(inputs: [tModel], shapeless: false) { arrays in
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
    seed: UInt64,
    stream: Bool,
    streamingInterval: Double,
    emit: @escaping @Sendable ([Float], Int) -> Void
  ) throws -> (samples: Int, tokens: Int, firstChunkMs: Double?) {
    let startNanos = DispatchTime.now().uptimeNanoseconds
    let tc = modelConfig.talkerConfig
    let numResidual = tc.numCodeGroups - 1
    let cpVocab = tc.codePredictorConfig.vocabSize

    // Seed MLX global PRNG deterministically per request.
    MLXRandom.seed(seed)

    // Restore prefix KV cache (or build on first use).
    let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
    if prefixCache[key] == nil {
      _ = buildPrefixCache(speaker: speaker, language: language, instruction: instruction)
    }
    let cache = restorePrefixCache(speaker: speaker, language: language, instruction: instruction)
    let (variableEmbeds, targetTokenCount) = buildVariableTextEmbeds(text: text)
    let effectiveMaxTokens = min(maxTokens, max(75, targetTokenCount * 6))

    // Ensure RoPE table covers the sequence length.
    let neededLen = cache[0].offset + variableEmbeds.dim(1) + effectiveMaxTokens + 8
    if neededLen > talkerCosTable.dim(1) {
      let newLen = max(talkerCosTable.dim(1) * 2, neededLen)
      let (c, s) = buildRoPETable(
        dim: tc.headDim, maxLen: newLen, base: tc.ropeTheta, dtype: modelDType)
      talkerCosTable = c
      talkerSinTable = s
      eval(talkerCosTable, talkerSinTable)
    }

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
    let streamingChunkSize = max(1, Int(streamingInterval * 12.5))
    var decodedTokens = 0
    var totalSamples = 0
    var firstChunkMs: Double? = nil
    var pendingWav: MLXArray? = nil

    func drainPendingWav() {
      guard let wav = pendingWav else { return }
      pendingWav = nil
      eval(wav)
      let samples = wav.asArray(Float.self)
      if !samples.isEmpty {
        emit(samples, sampleRate)
        totalSamples += samples.count
        if firstChunkMs == nil {
          firstChunkMs = Double(DispatchTime.now().uptimeNanoseconds &- startNanos) / 1_000_000.0
        }
      }
    }

    if stream {
      decoder.resetStreamingState()
    }
    defer {
      if stream {
        decoder.resetStreamingState()
      }
    }

    var generatedCodes: [MLXArray] = []
    generatedCodes.reserveCapacity(effectiveMaxTokens)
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
        l2d, gumbel: code0Gumbel, temperature: temperature, topK: topK)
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
        drainPendingWav()
      }

      let tokenId = Int(cur.nextToken[0, 0].item(Int32.self))
      if cur.isEOS.item(Bool.self) {
        break
      }
      seenTalkerTokens.insert(tokenId)
      generatedCodes.append(cur.allCodes)

      // Streaming decode chunk if enough new tokens arrived.
      if stream && (generatedCodes.count - decodedTokens) >= streamingChunkSize {
        let chunkCodes = stacked(Array(generatedCodes[decodedTokens...]), axis: 1).transposed(
          0, 2, 1)  // [1, 16, T]
        let wav = decoder.streamingStep(chunkCodes)
        decodedTokens = generatedCodes.count
        if firstChunkMs == nil {
          // First chunk: synchronous emit for minimal time-to-first-chunk.
          eval(wav)
          let samples = wav.asArray(Float.self)
          if !samples.isEmpty {
            emit(samples, sampleRate)
            totalSamples += samples.count
            firstChunkMs = Double(DispatchTime.now().uptimeNanoseconds &- startNanos) / 1_000_000.0
          }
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
      drainPendingWav()
    }

    try Task.checkCancellation()
    guard !generatedCodes.isEmpty else {
      return (0, 0, firstChunkMs)
    }

    if stream {
      if generatedCodes.count > decodedTokens {
        let chunkCodes = stacked(Array(generatedCodes[decodedTokens...]), axis: 1).transposed(
          0, 2, 1)
        let wav = decoder.streamingStep(chunkCodes)
        eval(wav)
        let samples = wav.asArray(Float.self)
        if !samples.isEmpty {
          emit(samples, sampleRate)
          totalSamples += samples.count
          if firstChunkMs == nil {
            firstChunkMs = Double(DispatchTime.now().uptimeNanoseconds &- startNanos) / 1_000_000.0
          }
        }
      }
      return (totalSamples, generatedCodes.count, firstChunkMs)
    }

    // Whole-sentence decode: [1, T, 16] -> [1, 16, T] -> waveform [samples]
    let allCodes = stacked(generatedCodes, axis: 1).transposed(0, 2, 1)
    let wav = decoder.decode(allCodes)
    eval(wav)
    let samples = wav.asArray(Float.self)
    if !samples.isEmpty {
      emit(samples, sampleRate)
      totalSamples = samples.count
      firstChunkMs = Double(DispatchTime.now().uptimeNanoseconds &- startNanos) / 1_000_000.0
    }
    return (totalSamples, generatedCodes.count, firstChunkMs)
  }
}
