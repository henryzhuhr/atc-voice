import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN
import Tokenizers

// MARK: - Compiled micro-kernels (Talker uncompiled path only — never call inside compiledCP!)

nonisolated(unsafe) private let compiledSiLUMul: (MLXArray, MLXArray) -> MLXArray = MLX.compile(
  shapeless: true
) {
  silu($0) * $1
}

// MARK: - Fast Talker Attention (1D RoPE table lookup)

final class FastTalkerAttention: Module {
  let numHeads: Int
  let numKvHeads: Int
  let headDim: Int
  let scale: Float

  // Fusion replaces q_proj with Q|K|V and removes the two other modules.
  @ModuleInfo(key: "q_proj") var qProj: Linear
  @ModuleInfo(key: "k_proj") var kProj: Linear?
  @ModuleInfo(key: "v_proj") var vProj: Linear?
  @ModuleInfo(key: "o_proj") var oProj: Linear
  @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
  @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

  init(hiddenSize: Int, numHeads: Int, numKvHeads: Int, headDim: Int, bias: Bool, rmsEps: Float) {
    self.numHeads = numHeads
    self.numKvHeads = numKvHeads
    self.headDim = headDim
    self.scale = 1.0 / Foundation.sqrt(Float(headDim))
    _qProj.wrappedValue = Linear(hiddenSize, numHeads * headDim, bias: bias)
    _kProj.wrappedValue = Linear(hiddenSize, numKvHeads * headDim, bias: bias)
    _vProj.wrappedValue = Linear(hiddenSize, numKvHeads * headDim, bias: bias)
    _oProj.wrappedValue = Linear(numHeads * headDim, hiddenSize, bias: bias)
    _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: rmsEps)
    _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: rmsEps)
  }

  private func projectQKV(_ x: MLXArray, cos: MLXArray, sin: MLXArray)
    -> (MLXArray, MLXArray, MLXArray)
  {
    let (b, t) = (x.dim(0), x.dim(1))
    let query: MLXArray
    let key: MLXArray
    let value: MLXArray
    if let kProj, let vProj {
      (query, key, value) = (qProj(x), kProj(x), vProj(x))
    } else {
      // Grouped-query attention has wider Q than K or V.
      let qWidth = numHeads * headDim
      let kvWidth = numKvHeads * headDim
      let parts = split(qProj(x), indices: [qWidth, qWidth + kvWidth], axis: -1)
      (query, key, value) = (parts[0], parts[1], parts[2])
    }
    var q = qNorm(query.reshaped(b, t, numHeads, headDim)).transposed(0, 2, 1, 3)
    var k = kNorm(key.reshaped(b, t, numKvHeads, headDim)).transposed(0, 2, 1, 3)
    let v = value.reshaped(b, t, numKvHeads, headDim).transposed(0, 2, 1, 3)
    let cosE = expandedDimensions(cos, axis: 1)
    let sinE = expandedDimensions(sin, axis: 1)
    if sin.ndim == 4 {
      // The signed tables have a separate half axis. Keep it until after the
      // multiply-add so the negative-stride slice can share the input buffer.
      func rotate(_ x: MLXArray, heads: Int) -> MLXArray {
        let halves = x.reshaped(b, heads, t, 2, headDim / 2)
        let swapped = halves[.ellipsis, .stride(by: -1), 0...]
        return (halves * cosE + swapped * sinE).reshaped(b, heads, t, headDim)
      }
      return (rotate(q, heads: numHeads), rotate(k, heads: numKvHeads), v)
    }
    q = q * cosE + fastRotateHalf(q) * sinE
    k = k * cosE + fastRotateHalf(k) * sinE
    return (q, k, v)
  }

  func callAsFunction(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    mask: MLXArray?, cache: (any KVCache)?
  ) -> MLXArray {
    let (b, t) = (x.dim(0), x.dim(1))
    let (q, newK, newV) = projectQKV(x, cos: cos, sin: sin)
    let (k, v) = cache?.update(keys: newK, values: newV) ?? (newK, newV)
    let out = MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: scale, mask: mask)
    return oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
  }

  /// Pure functional forward used by the compiled 15-step CodePredictor frame graph.
  func callFunctional(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    keysIn: MLXArray?, valuesIn: MLXArray?,
    causal: Bool
  ) -> (MLXArray, MLXArray, MLXArray) {
    let (b, t) = (x.dim(0), x.dim(1))
    let (q, newK, newV) = projectQKV(x, cos: cos, sin: sin)
    var (k, v) = (newK, newV)
    if let keysIn, let valuesIn {
      k = concatenated([keysIn, k], axis: 2)
      v = concatenated([valuesIn, v], axis: 2)
    }
    let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = causal ? .causal : .none
    let out = MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: scale, mask: maskMode)
    let projected = oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
    return (projected, k, v)
  }

  /// Pure functional single-token decode step with static-shape KV buffers (`[1, kvHeads, maxLen, headDim]`)
  /// so all Talker layers can run in one static graph.
  func callStaticKV(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    kBuf: MLXArray, vBuf: MLXArray, posScalar: MLXArray,
    mask: MLXArray
  ) -> (MLXArray, MLXArray, MLXArray) {
    let (b, t) = (x.dim(0), x.dim(1))
    let (q, k, v) = projectQKV(x, cos: cos, sin: sin)
    let posIdx = broadcast(posScalar.reshaped(1, 1, 1, 1), to: [b, numKvHeads, 1, headDim])
    let kBufNew = putAlong(kBuf, posIdx, values: k, axis: 2)
    let vBufNew = putAlong(vBuf, posIdx, values: v, axis: 2)
    let out = MLXFast.scaledDotProductAttention(
      queries: q, keys: kBufNew, values: vBufNew, scale: scale, mask: mask)
    let projected = oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
    return (projected, kBufNew, vBufNew)
  }
}

final class FastSwiGLUMLP: Module {
  // Fusion replaces gate_proj with gate|up and removes up_proj.
  @ModuleInfo(key: "gate_proj") var gateProj: Linear
  @ModuleInfo(key: "up_proj") var upProj: Linear?
  @ModuleInfo(key: "down_proj") var downProj: Linear

  init(hiddenSize: Int, intermediateSize: Int) {
    _gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
    _upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
    _downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
  }

  func callAsFunction(_ x: MLXArray, compiled: Bool = false) -> MLXArray {
    let gate: MLXArray
    let up: MLXArray
    if let upProj {
      (gate, up) = (gateProj(x), upProj(x))
    } else {
      (gate, up) = split(gateProj(x), axis: -1)
    }
    let hidden = compiled ? compiledSiLUMul(gate, up) : (silu(gate) * up)
    return downProj(hidden)
  }
}

final class FastResizeMLP: Module {
  @ModuleInfo(key: "linear_fc1") var fc1: Linear
  @ModuleInfo(key: "linear_fc2") var fc2: Linear

  init(inputSize: Int, intermediateSize: Int, outputSize: Int, bias: Bool = true) {
    _fc1.wrappedValue = Linear(inputSize, intermediateSize, bias: bias)
    _fc2.wrappedValue = Linear(intermediateSize, outputSize, bias: bias)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    fc2(silu(fc1(x)))
  }
}

final class FastTalkerDecoderLayer: Module {
  @ModuleInfo(key: "self_attn") var selfAttn: FastTalkerAttention
  @ModuleInfo var mlp: FastSwiGLUMLP
  @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm

  init(
    hiddenSize: Int, intermediateSize: Int, numHeads: Int, numKvHeads: Int,
    headDim: Int, bias: Bool, rmsEps: Float
  ) {
    _selfAttn.wrappedValue = FastTalkerAttention(
      hiddenSize: hiddenSize, numHeads: numHeads, numKvHeads: numKvHeads,
      headDim: headDim, bias: bias, rmsEps: rmsEps
    )
    _mlp.wrappedValue = FastSwiGLUMLP(hiddenSize: hiddenSize, intermediateSize: intermediateSize)
    _inputLayernorm.wrappedValue = RMSNorm(dimensions: hiddenSize, eps: rmsEps)
    _postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: hiddenSize, eps: rmsEps)
  }

  func callAsFunction(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    mask: MLXArray?, cache: (any KVCache)?
  ) -> MLXArray {
    var h = x + selfAttn(inputLayernorm(x), cos: cos, sin: sin, mask: mask, cache: cache)
    h = h + mlp(postAttentionLayernorm(h), compiled: true)
    return h
  }

  func callFunctional(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    keysIn: MLXArray?, valuesIn: MLXArray?,
    causal: Bool
  ) -> (MLXArray, MLXArray, MLXArray) {
    let (attnOut, kOut, vOut) = selfAttn.callFunctional(
      inputLayernorm(x), cos: cos, sin: sin, keysIn: keysIn, valuesIn: valuesIn, causal: causal
    )
    var h = x + attnOut
    h = h + mlp(postAttentionLayernorm(h))
    return (h, kOut, vOut)
  }

  func callStaticKV(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    kBuf: MLXArray, vBuf: MLXArray, posScalar: MLXArray,
    mask: MLXArray
  ) -> (MLXArray, MLXArray, MLXArray) {
    let (attnOut, kNew, vNew) = selfAttn.callStaticKV(
      inputLayernorm(x), cos: cos, sin: sin, kBuf: kBuf, vBuf: vBuf, posScalar: posScalar,
      mask: mask
    )
    var h = x + attnOut
    h = h + mlp(postAttentionLayernorm(h), compiled: false)
    return (h, kNew, vNew)
  }
}

// MARK: - Code Predictor

final class FastCodePredictorModel: Module {
  @ModuleInfo(key: "codec_embedding") var codecEmbedding: [Embedding]
  let layers: [FastTalkerDecoderLayer]
  @ModuleInfo var norm: RMSNorm

  init(config: FastCodePredictorConfig, talkerHiddenSize: Int) {
    _codecEmbedding.wrappedValue = (0..<config.numCodeGroups - 1).map { _ in
      Embedding(embeddingCount: config.vocabSize, dimensions: talkerHiddenSize)
    }
    self.layers = (0..<config.numHiddenLayers).map { _ in
      FastTalkerDecoderLayer(
        hiddenSize: config.hiddenSize,
        intermediateSize: config.intermediateSize,
        numHeads: config.numAttentionHeads,
        numKvHeads: config.numKeyValueHeads,
        headDim: config.headDim,
        bias: config.attentionBias,
        rmsEps: config.rmsNormEps
      )
    }
    _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
  }
}

final class FastCodePredictor: Module {
  let config: FastCodePredictorConfig
  @ModuleInfo(key: "small_to_mtp_projection") var projection: Linear?
  @ModuleInfo var model: FastCodePredictorModel
  @ModuleInfo(key: "lm_head") var lmHead: [Linear]

  var codecEmbedding: [Embedding] { model.codecEmbedding }

  init(config: FastCodePredictorConfig, talkerHiddenSize: Int) {
    self.config = config
    if config.hiddenSize != talkerHiddenSize {
      _projection.wrappedValue = Linear(talkerHiddenSize, config.hiddenSize, bias: true)
    } else {
      _projection.wrappedValue = nil
    }
    _model.wrappedValue = FastCodePredictorModel(config: config, talkerHiddenSize: talkerHiddenSize)
    _lmHead.wrappedValue = (0..<config.numCodeGroups - 1).map { _ in
      Linear(config.hiddenSize, config.vocabSize, bias: false)
    }
  }

  /// Runs ALL 15 residual code prediction steps purely functionally (no mutable KV cache)
  /// so `MLX.compile` can fuse all 5×15 transformer passes + Top-K Gumbel-max sampling +
  /// 16-codebook embedding sum into a single compiled graph.
  ///
  /// Inputs:
  /// - `codeHidden`: `[1, 1, hidden]`
  /// - `code0Embed`: `[1, 1, hidden]`
  /// - `gumbel`: `[15, vocabSize]` (pre-sampled via MLXRandom.gumbel)
  /// - `cosTable`, `sinTable`: `[1, 16, headDim]`, or `[1, 16, 2, headDim/2]`
  ///   with signed sine for the RoPE view experiment.
  ///
  /// Outputs:
  /// - `residualCodes`: `[1, 15]` (Int32, codes 1..15)
  /// - `residualEmbedSum`: `[1, 1, hidden]` (sum of codecEmbedding[0..14](code[1..15]))
  func predictAllResidualCodes(
    codeHidden: MLXArray,
    code0Embed: MLXArray,
    gumbel: MLXArray,
    cosTable: MLXArray,
    sinTable: MLXArray,
    temperature: Float,
    topK: Int
  ) -> (MLXArray, MLXArray) {
    let numLayers = model.layers.count
    let numSteps = config.numCodeGroups - 1
    var ks = [MLXArray?](repeating: nil, count: numLayers)
    var vs = [MLXArray?](repeating: nil, count: numLayers)
    var codes: [MLXArray] = []
    codes.reserveCapacity(numSteps)

    var embedSum: MLXArray? = nil
    var offset = 0

    for step in 0..<numSteps {
      var x: MLXArray
      if step == 0 {
        x = concatenated([codeHidden, code0Embed], axis: 1)  // [1, 2, H]
      } else {
        let prevCode = codes[step - 1]
        let prevEmbed = model.codecEmbedding[step - 1](prevCode)  // [1, 1, H]
        embedSum = embedSum.map { $0 + prevEmbed } ?? prevEmbed
        x = prevEmbed
      }
      if let projection {
        x = projection(x)
      }
      let seqLen = x.dim(1)
      let cos = cosTable[0..., offset..<(offset + seqLen), 0...]
      let sin = sinTable[0..., offset..<(offset + seqLen), 0...]
      let isCausal = seqLen > 1
      for l in 0..<numLayers {
        let (h, kOut, vOut) = model.layers[l].callFunctional(
          x, cos: cos, sin: sin, keysIn: ks[l], valuesIn: vs[l], causal: isCausal
        )
        x = h
        ks[l] = kOut
        vs[l] = vOut
      }
      offset += seqLen

      let lastHidden = model.norm(x[0..., (-1)..., 0...])  // [1, 1, H]
      let logits = lmHead[step](lastHidden).squeezed(axis: 1)  // [1, vocabSize]
      let noise = gumbel[step..<(step + 1), 0...]  // [1, vocabSize]
      let nextCode = sampleLogitsCompiled(
        logits, gumbel: noise, temperature: temperature, topK: topK)
      codes.append(nextCode)
    }

    // Add the last code's embedding to complete the sum of codes 1..15.
    let lastCode = codes[numSteps - 1]
    let lastEmbed = model.codecEmbedding[numSteps - 1](lastCode)
    let totalResidualEmbed = (embedSum ?? lastEmbed) + lastEmbed
    let allResidual = concatenated(codes, axis: 1)  // [1, 15]
    return (allResidual, totalResidualEmbed)
  }
}

// MARK: - Talker model

final class FastTalkerInnerModel: Module {
  @ModuleInfo(key: "codec_embedding") var codecEmbedding: Embedding
  @ModuleInfo(key: "text_embedding") var textEmbedding: Embedding
  let layers: [FastTalkerDecoderLayer]
  @ModuleInfo var norm: RMSNorm

  init(config: FastTalkerConfig) {
    _codecEmbedding.wrappedValue = Embedding(
      embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
    _textEmbedding.wrappedValue = Embedding(
      embeddingCount: config.textVocabSize, dimensions: config.textHiddenSize)
    self.layers = (0..<config.numHiddenLayers).map { _ in
      FastTalkerDecoderLayer(
        hiddenSize: config.hiddenSize,
        intermediateSize: config.intermediateSize,
        numHeads: config.numAttentionHeads,
        numKvHeads: config.numKeyValueHeads,
        headDim: config.headDim,
        bias: config.attentionBias,
        rmsEps: config.rmsNormEps
      )
    }
    _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
  }
}

final class FastTalkerModel: Module {
  let config: FastTalkerConfig
  @ModuleInfo var model: FastTalkerInnerModel
  @ModuleInfo(key: "text_projection") var textProjection: FastResizeMLP
  @ModuleInfo(key: "codec_head") var codecHead: Linear
  @ModuleInfo(key: "code_predictor") var codePredictor: FastCodePredictor

  init(config: FastTalkerConfig) {
    self.config = config
    _model.wrappedValue = FastTalkerInnerModel(config: config)
    _textProjection.wrappedValue = FastResizeMLP(
      inputSize: config.textHiddenSize,
      intermediateSize: config.textHiddenSize,
      outputSize: config.hiddenSize,
      bias: true
    )
    _codecHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
    _codePredictor.wrappedValue = FastCodePredictor(
      config: config.codePredictorConfig,
      talkerHiddenSize: config.hiddenSize
    )
  }

  func forward(
    _ xIn: MLXArray, cosTable: MLXArray, sinTable: MLXArray,
    cache: [any KVCache]
  ) -> (MLXArray, MLXArray) {
    let t = xIn.dim(1)
    let offset = cache[0].offset
    let cos = cosTable[0..., offset..<(offset + t), 0...]
    let sin = sinTable[0..., offset..<(offset + t), 0...]
    let mask: MLXArray? =
      t > 1 ? createAdditiveCausalMask(t, offset: offset, dtype: xIn.dtype) : nil
    var x = xIn
    for (i, layer) in model.layers.enumerated() {
      x = layer(x, cos: cos, sin: sin, mask: mask, cache: cache[i])
    }
    let hidden = model.norm(x)
    let logits = codecHead(hidden[0..., (-1)..., 0...])
    return (logits, hidden[0..., (-1)..., 0...])
  }

  func makeCache() -> [any KVCache] {
    model.layers.map { _ in KVCacheSimple() }
  }

  /// Pure functional single-token Talker forward with fixed-length KV buffers for static graph compilation.
  func forwardStaticKV(
    xIn: MLXArray,
    posScalar: MLXArray,
    cos: MLXArray,
    sin: MLXArray,
    kBufs: [MLXArray],
    vBufs: [MLXArray],
    staticPositions: MLXArray
  ) -> (MLXArray, MLXArray, [MLXArray], [MLXArray]) {
    let negInf = MLXArray(-Float.infinity, dtype: xIn.dtype)
    let zero = MLXArray(0, dtype: xIn.dtype)
    let mask = which(staticPositions .<= posScalar.reshaped(1, 1, 1, 1), zero, negInf)
    var x = xIn
    var kOut: [MLXArray] = []
    var vOut: [MLXArray] = []
    kOut.reserveCapacity(model.layers.count)
    vOut.reserveCapacity(model.layers.count)
    for (i, layer) in model.layers.enumerated() {
      let (h, kNew, vNew) = layer.callStaticKV(
        x, cos: cos, sin: sin, kBuf: kBufs[i], vBuf: vBufs[i], posScalar: posScalar, mask: mask
      )
      x = h
      kOut.append(kNew)
      vOut.append(vNew)
    }
    let hidden = model.norm(x)
    let logits = codecHead(hidden)
    return (logits, hidden, kOut, vOut)
  }
}

// MARK: - Compiled sampling helper (zero host round-trips!)

/// Gumbel-max top-K sampling inside compiled MLX graphs.
/// Returns `[1, 1]` Int32 token index.
func sampleLogitsCompiled(
  _ logits: MLXArray, gumbel: MLXArray, temperature: Float, topK: Int,
  preserveEOS: MLXArray? = nil
) -> MLXArray {
  if temperature <= 0 {
    return argMax(logits, axis: -1, keepDims: true).asType(.int32)
  }
  var filtered = logits
  let vocabSize = logits.dim(-1)
  if topK > 0 && topK < vocabSize {
    // Ascending partition of -logits puts the topK largest values in positions 0..<topK.
    // The value at index (topK - 1) is the kth largest negated, i.e., threshold = -part[topK-1].
    let negPart = partitioned(-logits, kth: topK - 1, axis: -1)
    let threshold = -negPart[0..., (topK - 1)..<topK]
    let negInf = MLXArray(-Float.infinity, dtype: logits.dtype)
    filtered = which(logits .>= threshold, logits, negInf)
    // Base's first codebook keeps EOS eligible at its original score, as upstream does.
    if let preserveEOS {
      filtered = putAlong(
        filtered, preserveEOS, values: takeAlong(logits, preserveEOS, axis: -1), axis: -1)
    }
  }
  let scaled = filtered.asType(.float32) / temperature + gumbel.asType(.float32)
  return argMax(scaled, axis: -1, keepDims: true).asType(.int32)
}

func createAdditiveCausalMask(_ seqLen: Int, offset: Int = 0, dtype: DType) -> MLXArray {
  let col = MLXArray(0..<(offset + seqLen)).reshaped(1, offset + seqLen)
  let row = MLXArray(offset..<(offset + seqLen)).reshaped(seqLen, 1)
  let negInf = MLXArray(-Float.infinity, dtype: dtype)
  return which(col .<= row, MLXArray(0, dtype: dtype), negInf)
}
