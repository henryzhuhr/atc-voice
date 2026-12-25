import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN

// MARK: - Compiled elementwise micro-kernels (shapeless: true)

nonisolated(unsafe) private let compiledSnakeBeta: (MLXArray, MLXArray, MLXArray) -> MLXArray =
  MLX.compile(shapeless: true) { x, a, ib in
    let s = MLX.sin(x * a)
    return x + ib * (s * s)
  }

nonisolated(unsafe) let compiledDecoderSiLUMul: (MLXArray, MLXArray) -> MLXArray =
  MLX.compile(shapeless: true) {
    silu($0) * $1
  }

nonisolated(unsafe) let compiledResidualScale: (MLXArray, MLXArray, MLXArray) -> MLXArray =
  MLX.compile(shapeless: true) { x, scale, y in
    x + scale * y
  }

// MARK: - NLC Causal Conv1d (native grouped Conv1d, no 7x 4D stack!)

/// All activations flow in NLC layout `[batch, time, channels]`, matching MLX's native
/// `Conv1d` / `ConvTransposed1d` kernels and eliminating the upstream per-layer transposes
/// and the 7x `stacked()` depthwise-conv activation blow-up.
final class FastCausalConv1d: Module {
  @ModuleInfo var conv: Conv1d
  let paddingAmount: Int
  var streamBuffer: MLXArray?

  init(
    inChannels: Int, outChannels: Int, kernelSize: Int,
    stride: Int = 1, dilation: Int = 1, groups: Int = 1
  ) {
    let effectiveKernel = (kernelSize - 1) * dilation + 1
    self.paddingAmount = effectiveKernel - stride
    _conv.wrappedValue = Conv1d(
      inputChannels: inChannels,
      outputChannels: outChannels,
      kernelSize: kernelSize,
      stride: stride,
      padding: 0,
      dilation: dilation,
      groups: groups
    )
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    if paddingAmount > 0 {
      let h = padded(x, widths: [.init(0), .init((paddingAmount, 0)), .init(0)])
      return conv(h)
    }
    return conv(x)
  }

  func step(_ x: MLXArray) -> MLXArray {
    guard paddingAmount > 0 else { return conv(x) }
    var h = x
    if let streamBuffer {
      h = concatenated([streamBuffer, h], axis: 1)
    } else {
      h = padded(h, widths: [.init(0), .init((paddingAmount, 0)), .init(0)])
    }
    let start = max(0, h.dim(1) - paddingAmount)
    streamBuffer = h[0..., start..., 0...]
    return conv(h)
  }

  func resetState() {
    streamBuffer = nil
  }
}

final class FastCausalTransposeConv1d: Module {
  @ModuleInfo var conv: ConvTransposed1d
  let trimRight: Int
  var overflow: MLXArray?

  init(inChannels: Int, outChannels: Int, kernelSize: Int, stride: Int) {
    _conv.wrappedValue = ConvTransposed1d(
      inputChannels: inChannels,
      outputChannels: outChannels,
      kernelSize: kernelSize,
      stride: stride,
      padding: 0
    )
    self.trimRight = kernelSize - stride
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    var h = conv(x)
    if trimRight > 0 {
      h = h[0..., ..<(-trimRight), 0...]
    }
    return h
  }

  func step(_ x: MLXArray) -> MLXArray {
    var h = conv(x)
    if let overflow {
      let overlapLen = overflow.dim(1)
      let overlap = h[0..., ..<overlapLen, 0...] + overflow
      if overlapLen < h.dim(1) {
        h = concatenated([overlap, h[0..., overlapLen..., 0...]], axis: 1)
      } else {
        h = overlap
      }
    }
    if trimRight > 0 {
      let split = max(0, h.dim(1) - trimRight)
      let tail = h[0..., split..., 0...]
      overflow = conv.bias.map { tail - $0.reshaped(1, 1, -1) } ?? tail
      h = h[0..., ..<split, 0...]
    } else {
      overflow = nil
    }
    return h
  }

  func resetState() {
    overflow = nil
  }
}

// MARK: - SnakeBeta (NLC layout, precomputed exp scales avoid bf16/fp16 underflow)

final class FastSnakeBeta: Module {
  var alpha: MLXArray
  var beta: MLXArray
  private var _invBeta: MLXArray?
  private var _expAlpha: MLXArray?
  private let eps: Float = 1e-9

  init(channels: Int) {
    self.alpha = MLXArray.zeros([channels])
    self.beta = MLXArray.zeros([channels])
  }

  func prepareForInference(dtype: DType) {
    // Compute exp() in float32 to avoid fp16/bf16 overflow/underflow, then cast to runtime dtype.
    let a32 = exp(alpha.asType(.float32))
    let b32 = exp(beta.asType(.float32))
    _expAlpha = a32.reshaped(1, 1, -1).asType(dtype)
    _invBeta = (Float(1.0) / (b32 + eps)).reshaped(1, 1, -1).asType(dtype)
    eval(_expAlpha!, _invBeta!)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let a = _expAlpha ?? exp(alpha.asType(.float32)).reshaped(1, 1, -1).asType(x.dtype)
    let ib =
      _invBeta
      ?? (Float(1.0) / (exp(beta.asType(.float32)) + eps)).reshaped(1, 1, -1).asType(x.dtype)
    return compiledSnakeBeta(x, a, ib)
  }
}

// MARK: - Fast RVQ codebook (decoded embeddings only, cluster_usage/embedding_sum discarded)

final class FastVectorQuantization: Module {
  @ModuleInfo(key: "project_out") var projectOut: Linear?
  var embedding: MLXArray

  init(dim: Int, codebookSize: Int, codebookDim: Int) {
    if codebookDim != dim {
      _projectOut.wrappedValue = Linear(codebookDim, dim)
    } else {
      _projectOut.wrappedValue = nil
    }
    self.embedding = MLXArray.zeros([codebookSize, codebookDim])
  }

  func decode(_ codes: MLXArray) -> MLXArray {
    // codes: [B, T] -> [B, T, dim]
    var q = take(embedding, codes, axis: 0)
    if let projectOut {
      q = projectOut(q)
    }
    return q
  }
}

final class FastResidualVQ: Module {
  @ModuleInfo var layers: [FastVectorQuantization]

  init(numQuantizers: Int, dim: Int, codebookSize: Int, codebookDim: Int) {
    _layers.wrappedValue = (0..<numQuantizers).map { _ in
      FastVectorQuantization(dim: dim, codebookSize: codebookSize, codebookDim: codebookDim)
    }
  }

  func decode(_ codes: MLXArray) -> MLXArray {
    // codes: [B, numQ, T] -> [B, T, dim]
    var q = layers[0].decode(codes[0..., 0, 0...])
    for i in 1..<layers.count {
      q = q + layers[i].decode(codes[0..., i, 0...])
    }
    return q
  }
}

final class FastRVQGroup: Module {
  @ModuleInfo(key: "output_proj") var outputProj: Conv1d
  @ModuleInfo var vq: FastResidualVQ

  init(dimension: Int, outputDimension: Int, nQ: Int, bins: Int) {
    _outputProj.wrappedValue = Conv1d(
      inputChannels: dimension, outputChannels: outputDimension, kernelSize: 1, bias: false)
    _vq.wrappedValue = FastResidualVQ(
      numQuantizers: nQ, dim: dimension, codebookSize: bins, codebookDim: dimension)
  }

  func decode(_ codes: MLXArray) -> MLXArray {
    // codes: [B, nQ, T] -> [B, T, outputDimension]
    return outputProj(vq.decode(codes))
  }
}

final class FastSplitRVQ: Module {
  let nQSemantic: Int
  @ModuleInfo(key: "rvq_first") var rvqFirst: FastRVQGroup
  @ModuleInfo(key: "rvq_rest") var rvqRest: FastRVQGroup

  init(nQ: Int, nQSemantic: Int, dimension: Int, outputDimension: Int, bins: Int) {
    self.nQSemantic = nQSemantic
    _rvqFirst.wrappedValue = FastRVQGroup(
      dimension: dimension, outputDimension: outputDimension, nQ: nQSemantic, bins: bins)
    _rvqRest.wrappedValue = FastRVQGroup(
      dimension: dimension, outputDimension: outputDimension, nQ: nQ - nQSemantic, bins: bins)
  }

  func decode(_ codes: MLXArray) -> MLXArray {
    // codes: [B, numQ, T] -> [B, T, outputDimension]
    var q = rvqFirst.decode(codes[0..., ..<nQSemantic, 0...])
    if codes.dim(1) > nQSemantic {
      q = q + rvqRest.decode(codes[0..., nQSemantic..., 0...])
    }
    return q
  }
}

// MARK: - ConvNeXt Block (NLC layout, native grouped dwconv)

final class FastConvNeXtBlock: Module {
  @ModuleInfo var dwconv: FastCausalConv1d
  @ModuleInfo var norm: LayerNorm
  @ModuleInfo var pwconv1: Linear
  @ModuleInfo var pwconv2: Linear
  var gamma: MLXArray

  init(dim: Int) {
    _dwconv.wrappedValue = FastCausalConv1d(
      inChannels: dim, outChannels: dim, kernelSize: 7, groups: dim)
    _norm.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
    _pwconv1.wrappedValue = Linear(dim, 4 * dim)
    _pwconv2.wrappedValue = Linear(4 * dim, dim)
    self.gamma = MLXArray.ones([dim]) * 1e-6
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    return compiledResidualScale(x, gamma, pwconv2(gelu(pwconv1(norm(dwconv(x))))))
  }

  func step(_ x: MLXArray) -> MLXArray {
    return compiledResidualScale(x, gamma, pwconv2(gelu(pwconv1(norm(dwconv.step(x))))))
  }

  func resetState() {
    dwconv.resetState()
  }
}

final class FastUpsampleLayer: Module {
  @ModuleInfo var conv: FastCausalTransposeConv1d
  @ModuleInfo var convnext: FastConvNeXtBlock

  init(latentDim: Int, factor: Int) {
    _conv.wrappedValue = FastCausalTransposeConv1d(
      inChannels: latentDim, outChannels: latentDim, kernelSize: factor, stride: factor)
    _convnext.wrappedValue = FastConvNeXtBlock(dim: latentDim)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    convnext(conv(x))
  }

  func step(_ x: MLXArray) -> MLXArray {
    convnext.step(conv.step(x))
  }

  func resetState() {
    conv.resetState()
    convnext.resetState()
  }
}

// MARK: - Decoder Residual & Upsample Blocks (NLC layout)

final class FastDecoderResidualUnit: Module {
  @ModuleInfo var act1: FastSnakeBeta
  @ModuleInfo var conv1: FastCausalConv1d
  @ModuleInfo var act2: FastSnakeBeta
  @ModuleInfo var conv2: FastCausalConv1d

  init(dim: Int, dilation: Int) {
    _act1.wrappedValue = FastSnakeBeta(channels: dim)
    _conv1.wrappedValue = FastCausalConv1d(
      inChannels: dim, outChannels: dim, kernelSize: 7, dilation: dilation)
    _act2.wrappedValue = FastSnakeBeta(channels: dim)
    _conv2.wrappedValue = FastCausalConv1d(inChannels: dim, outChannels: dim, kernelSize: 1)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    x + conv2(act2(conv1(act1(x))))
  }

  func step(_ x: MLXArray) -> MLXArray {
    x + conv2.step(act2(conv1.step(act1(x))))
  }

  func resetState() {
    conv1.resetState()
    conv2.resetState()
  }
}

final class FastDecoderBlock: Module {
  @ModuleInfo var act: FastSnakeBeta
  @ModuleInfo var upsample: FastCausalTransposeConv1d
  @ModuleInfo var res1: FastDecoderResidualUnit
  @ModuleInfo var res2: FastDecoderResidualUnit
  @ModuleInfo var res3: FastDecoderResidualUnit

  init(inDim: Int, outDim: Int, upsampleRate: Int) {
    _act.wrappedValue = FastSnakeBeta(channels: inDim)
    _upsample.wrappedValue = FastCausalTransposeConv1d(
      inChannels: inDim, outChannels: outDim, kernelSize: 2 * upsampleRate, stride: upsampleRate)
    _res1.wrappedValue = FastDecoderResidualUnit(dim: outDim, dilation: 1)
    _res2.wrappedValue = FastDecoderResidualUnit(dim: outDim, dilation: 3)
    _res3.wrappedValue = FastDecoderResidualUnit(dim: outDim, dilation: 9)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    res3(res2(res1(upsample(act(x)))))
  }

  func step(_ x: MLXArray) -> MLXArray {
    res3.step(res2.step(res1.step(upsample.step(act(x)))))
  }

  func resetState() {
    upsample.resetState()
    res1.resetState()
    res2.resetState()
    res3.resetState()
  }
}
