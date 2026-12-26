import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN

// MARK: - Decoder Pre-Transformer (precomputed RoPE table, sliding window RotatingKVCache)

final class FastLayerScale: Module {
  var scale: MLXArray

  init(channels: Int, initialScale: Float = 0.01) {
    self.scale = MLXArray.ones([channels]) * initialScale
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    scale * x
  }
}

final class FastDecoderAttention: Module {
  let numHeads: Int
  let numKvHeads: Int
  let headDim: Int
  let scale: Float

  @ModuleInfo(key: "q_proj") var qProj: Linear
  @ModuleInfo(key: "k_proj") var kProj: Linear
  @ModuleInfo(key: "v_proj") var vProj: Linear
  @ModuleInfo(key: "o_proj") var oProj: Linear

  init(config: FastTokenizerDecoderConfig) {
    self.numHeads = config.numAttentionHeads
    self.numKvHeads = config.numKeyValueHeads
    self.headDim = config.headDim
    self.scale = 1.0 / Foundation.sqrt(Float(headDim))
    _qProj.wrappedValue = Linear(config.hiddenSize, numHeads * headDim, bias: config.attentionBias)
    _kProj.wrappedValue = Linear(
      config.hiddenSize, numKvHeads * headDim, bias: config.attentionBias)
    _vProj.wrappedValue = Linear(
      config.hiddenSize, numKvHeads * headDim, bias: config.attentionBias)
    _oProj.wrappedValue = Linear(numHeads * headDim, config.hiddenSize, bias: config.attentionBias)
  }

  func callAsFunction(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    mask: MLXArray?, cache: (any KVCache)?
  ) -> MLXArray {
    let (b, t) = (x.dim(0), x.dim(1))
    var q = qProj(x).reshaped(b, t, numHeads, headDim).transposed(0, 2, 1, 3)
    var k = kProj(x).reshaped(b, t, numKvHeads, headDim).transposed(0, 2, 1, 3)
    var v = vProj(x).reshaped(b, t, numKvHeads, headDim).transposed(0, 2, 1, 3)
    let cosE = expandedDimensions(cos, axis: 1)
    let sinE = expandedDimensions(sin, axis: 1)
    q = q * cosE + fastRotateHalf(q) * sinE
    k = k * cosE + fastRotateHalf(k) * sinE
    if let cache {
      (k, v) = cache.update(keys: k, values: v)
    }
    let out = MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: scale, mask: mask)
    return oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
  }
}

final class FastDecoderMLP: Module {
  @ModuleInfo(key: "gate_proj") var gateProj: Linear
  @ModuleInfo(key: "up_proj") var upProj: Linear
  @ModuleInfo(key: "down_proj") var downProj: Linear

  init(config: FastTokenizerDecoderConfig) {
    _gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
    _upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
    _downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    downProj(compiledDecoderSiLUMul(gateProj(x), upProj(x)))
  }
}

final class FastDecoderTransformerLayer: Module {
  @ModuleInfo(key: "self_attn") var selfAttn: FastDecoderAttention
  @ModuleInfo var mlp: FastDecoderMLP
  @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
  @ModuleInfo(key: "self_attn_layer_scale") var selfAttnLayerScale: FastLayerScale
  @ModuleInfo(key: "mlp_layer_scale") var mlpLayerScale: FastLayerScale

  init(config: FastTokenizerDecoderConfig) {
    _selfAttn.wrappedValue = FastDecoderAttention(config: config)
    _mlp.wrappedValue = FastDecoderMLP(config: config)
    _inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    _postAttentionLayernorm.wrappedValue = RMSNorm(
      dimensions: config.hiddenSize, eps: config.rmsNormEps)
    _selfAttnLayerScale.wrappedValue = FastLayerScale(
      channels: config.hiddenSize, initialScale: config.layerScaleInitialScale)
    _mlpLayerScale.wrappedValue = FastLayerScale(
      channels: config.hiddenSize, initialScale: config.layerScaleInitialScale)
  }

  func callAsFunction(
    _ x: MLXArray, cos: MLXArray, sin: MLXArray,
    mask: MLXArray?, cache: (any KVCache)?
  ) -> MLXArray {
    var h = compiledResidualScale(
      x, selfAttnLayerScale.scale,
      selfAttn(inputLayernorm(x), cos: cos, sin: sin, mask: mask, cache: cache))
    h = compiledResidualScale(h, mlpLayerScale.scale, mlp(postAttentionLayernorm(h)))
    return h
  }
}

final class FastDecoderTransformer: Module {
  let config: FastTokenizerDecoderConfig
  let layers: [FastDecoderTransformerLayer]
  @ModuleInfo var norm: RMSNorm
  @ModuleInfo(key: "input_proj") var inputProj: Linear
  @ModuleInfo(key: "output_proj") var outputProj: Linear
  private var _cosTable: MLXArray
  private var _sinTable: MLXArray

  init(config: FastTokenizerDecoderConfig) {
    self.config = config
    self.layers = (0..<config.numHiddenLayers).map { _ in
      FastDecoderTransformerLayer(config: config)
    }
    _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    _inputProj.wrappedValue = Linear(config.latentDim, config.hiddenSize)
    _outputProj.wrappedValue = Linear(config.hiddenSize, config.latentDim)
    let (c, s) = buildRoPETable(
      dim: config.headDim, maxLen: 1024, base: config.ropeTheta, dtype: .float32)
    self._cosTable = c
    self._sinTable = s
  }

  func prepareRoPE(dtype: DType) {
    let (c, s) = buildRoPETable(
      dim: config.headDim, maxLen: 1024, base: config.ropeTheta, dtype: dtype)
    self._cosTable = c
    self._sinTable = s
    eval(_cosTable, _sinTable)
  }

  func callAsFunction(_ xIn: MLXArray, cache: [any KVCache]? = nil) -> MLXArray {
    let t = xIn.dim(1)
    var x = inputProj(xIn)
    let offset = cache?.first?.offset ?? 0
    if offset + t > _cosTable.dim(1) {
      let newLen = max(_cosTable.dim(1) * 2, offset + t + 256)
      let (c, s) = buildRoPETable(
        dim: config.headDim, maxLen: newLen, base: config.ropeTheta, dtype: x.dtype)
      _cosTable = c
      _sinTable = s
    }
    let cos = _cosTable[0..., offset..<(offset + t), 0...]
    let sin = _sinTable[0..., offset..<(offset + t), 0...]

    var mask: MLXArray? = nil
    if t > 1 {
      if let firstCache = cache?.first {
        if case .array(let m) = createAttentionMask(
          h: x, cache: firstCache, windowSize: config.slidingWindow, returnArray: true)
        {
          mask = m
        }
      } else {
        // Non-streaming sliding window causal mask
        let r = MLXArray(0..<t)
        let col = r.reshaped(1, t)
        let row = r.reshaped(t, 1)
        let allowed = (col .<= row) .&& ((row - col) .< config.slidingWindow)
        let negInf = MLXArray(-Float.infinity, dtype: x.dtype)
        mask = which(allowed, MLXArray(0, dtype: x.dtype), negInf)
      }
    }

    for (i, layer) in layers.enumerated() {
      x = layer(x, cos: cos, sin: sin, mask: mask, cache: cache?[i])
    }
    return outputProj(norm(x))
  }

  func makeCache() -> [any KVCache] {
    layers.map { _ in RotatingKVCache(maxSize: config.slidingWindow) }
  }
}

// MARK: - Shared RoPE helpers

func fastRotateHalf(_ x: MLXArray) -> MLXArray {
  let half = x.dim(-1) / 2
  return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
}

func buildRoPETable(
  dim: Int, maxLen: Int, base: Float, dtype: DType, ropeView: Bool = false
) -> (MLXArray, MLXArray) {
  let arange = MLXArray(stride(from: 0, to: dim, by: 2)).asType(.float32)
  let invFreq = 1.0 / MLXArray(base).pow(arange / Float(dim))  // [dim/2]
  let pos = MLXArray(0..<maxLen).asType(.float32).reshaped(maxLen, 1)
  let freqs = pos * invFreq.reshaped(1, -1)  // [maxLen, dim/2]
  let emb = concatenated([freqs, freqs], axis: -1)  // [maxLen, dim]
  let cosT = MLX.cos(emb).asType(dtype).reshaped(1, maxLen, dim)
  let sinT = MLX.sin(emb).asType(dtype).reshaped(1, maxLen, dim)
  if ropeView {
    // Talker and CodePredictor only. Since both halves are identical, rotate
    // the rounded sine table once to supply [-sin, sin] to every layer.
    let shape = [1, maxLen, 2, dim / 2]
    return (cosT.reshaped(shape), fastRotateHalf(sinT).reshaped(shape))
  }
  return (cosT, sinT)
}
