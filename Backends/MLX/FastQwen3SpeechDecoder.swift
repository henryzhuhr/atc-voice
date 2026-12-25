import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN

// MARK: - Compiled elementwise micro-kernels (shapeless: true)

nonisolated(unsafe) private let compiledSnakeBeta: (MLXArray, MLXArray, MLXArray) -> MLXArray = MLX.compile(shapeless: true) { x, a, ib in
    let s = MLX.sin(x * a)
    return x + ib * (s * s)
}

nonisolated(unsafe) private let compiledDecoderSiLUMul: (MLXArray, MLXArray) -> MLXArray = MLX.compile(shapeless: true) {
    silu($0) * $1
}

nonisolated(unsafe) private let compiledResidualScale: (MLXArray, MLXArray, MLXArray) -> MLXArray = MLX.compile(shapeless: true) { x, scale, y in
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

    init(inChannels: Int, outChannels: Int, kernelSize: Int,
         stride: Int = 1, dilation: Int = 1, groups: Int = 1) {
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
        let ib = _invBeta ?? (Float(1.0) / (exp(beta.asType(.float32)) + eps)).reshaped(1, 1, -1).asType(x.dtype)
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
        _layers.wrappedValue = (0 ..< numQuantizers).map { _ in
            FastVectorQuantization(dim: dim, codebookSize: codebookSize, codebookDim: codebookDim)
        }
    }

    func decode(_ codes: MLXArray) -> MLXArray {
        // codes: [B, numQ, T] -> [B, T, dim]
        var q = layers[0].decode(codes[0..., 0, 0...])
        for i in 1 ..< layers.count {
            q = q + layers[i].decode(codes[0..., i, 0...])
        }
        return q
    }
}

final class FastRVQGroup: Module {
    @ModuleInfo(key: "output_proj") var outputProj: Conv1d
    @ModuleInfo var vq: FastResidualVQ

    init(dimension: Int, outputDimension: Int, nQ: Int, bins: Int) {
        _outputProj.wrappedValue = Conv1d(inputChannels: dimension, outputChannels: outputDimension, kernelSize: 1, bias: false)
        _vq.wrappedValue = FastResidualVQ(numQuantizers: nQ, dim: dimension, codebookSize: bins, codebookDim: dimension)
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
        _rvqFirst.wrappedValue = FastRVQGroup(dimension: dimension, outputDimension: outputDimension, nQ: nQSemantic, bins: bins)
        _rvqRest.wrappedValue = FastRVQGroup(dimension: dimension, outputDimension: outputDimension, nQ: nQ - nQSemantic, bins: bins)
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
        _dwconv.wrappedValue = FastCausalConv1d(inChannels: dim, outChannels: dim, kernelSize: 7, groups: dim)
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
        _conv.wrappedValue = FastCausalTransposeConv1d(inChannels: latentDim, outChannels: latentDim, kernelSize: factor, stride: factor)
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
        _conv1.wrappedValue = FastCausalConv1d(inChannels: dim, outChannels: dim, kernelSize: 7, dilation: dilation)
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
        _upsample.wrappedValue = FastCausalTransposeConv1d(inChannels: inDim, outChannels: outDim, kernelSize: 2 * upsampleRate, stride: upsampleRate)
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
        _kProj.wrappedValue = Linear(config.hiddenSize, numKvHeads * headDim, bias: config.attentionBias)
        _vProj.wrappedValue = Linear(config.hiddenSize, numKvHeads * headDim, bias: config.attentionBias)
        _oProj.wrappedValue = Linear(numHeads * headDim, config.hiddenSize, bias: config.attentionBias)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                        mask: MLXArray?, cache: (any KVCache)?) -> MLXArray {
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
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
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
        _postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _selfAttnLayerScale.wrappedValue = FastLayerScale(channels: config.hiddenSize, initialScale: config.layerScaleInitialScale)
        _mlpLayerScale.wrappedValue = FastLayerScale(channels: config.hiddenSize, initialScale: config.layerScaleInitialScale)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                        mask: MLXArray?, cache: (any KVCache)?) -> MLXArray {
        var h = compiledResidualScale(x, selfAttnLayerScale.scale, selfAttn(inputLayernorm(x), cos: cos, sin: sin, mask: mask, cache: cache))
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
        self.layers = (0 ..< config.numHiddenLayers).map { _ in FastDecoderTransformerLayer(config: config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _inputProj.wrappedValue = Linear(config.latentDim, config.hiddenSize)
        _outputProj.wrappedValue = Linear(config.hiddenSize, config.latentDim)
        let (c, s) = buildRoPETable(dim: config.headDim, maxLen: 1024, base: config.ropeTheta, dtype: .float32)
        self._cosTable = c
        self._sinTable = s
    }

    func prepareRoPE(dtype: DType) {
        let (c, s) = buildRoPETable(dim: config.headDim, maxLen: 1024, base: config.ropeTheta, dtype: dtype)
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
            let (c, s) = buildRoPETable(dim: config.headDim, maxLen: newLen, base: config.ropeTheta, dtype: x.dtype)
            _cosTable = c
            _sinTable = s
        }
        let cos = _cosTable[0..., offset ..< (offset + t), 0...]
        let sin = _sinTable[0..., offset ..< (offset + t), 0...]

        var mask: MLXArray? = nil
        if t > 1 {
            if let firstCache = cache?.first {
                if case .array(let m) = createAttentionMask(h: x, cache: firstCache, windowSize: config.slidingWindow, returnArray: true) {
                    mask = m
                }
            } else {
                // Non-streaming sliding window causal mask
                let r = MLXArray(0 ..< t)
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

// MARK: - Complete Decoder-Only Speech Tokenizer (skips 225 MB encoder!)

final class FastQwen3SpeechDecoder: Module {
    let config: FastTokenizerDecoderConfig
    let totalUpsample: Int
    let dtype: DType
    private var transformerCache: [any KVCache]?

    @ModuleInfo(key: "pre_transformer") var preTransformer: FastDecoderTransformer
    @ModuleInfo var quantizer: FastSplitRVQ
    @ModuleInfo(key: "pre_conv") var preConv: FastCausalConv1d
    @ModuleInfo var upsample: [FastUpsampleLayer]
    @ModuleInfo(key: "init_conv") var initConv: FastCausalConv1d
    @ModuleInfo var blocks: [FastDecoderBlock]
    @ModuleInfo(key: "output_snake") var outputSnake: FastSnakeBeta
    @ModuleInfo(key: "output_conv") var outputConv: FastCausalConv1d

    init(config: FastTokenizerDecoderConfig, dtype: DType) {
        self.config = config
        self.dtype = dtype
        self.totalUpsample = (config.upsampleRates + config.upsamplingRatios).reduce(1, *)

        _preTransformer.wrappedValue = FastDecoderTransformer(config: config)
        _quantizer.wrappedValue = FastSplitRVQ(
            nQ: config.numQuantizers,
            nQSemantic: config.numSemanticQuantizers,
            dimension: config.codebookDim / 2,
            outputDimension: config.codebookDim,
            bins: config.codebookSize
        )
        _preConv.wrappedValue = FastCausalConv1d(inChannels: config.codebookDim, outChannels: config.latentDim, kernelSize: 3)
        _upsample.wrappedValue = config.upsamplingRatios.map { FastUpsampleLayer(latentDim: config.latentDim, factor: $0) }
        _initConv.wrappedValue = FastCausalConv1d(inChannels: config.latentDim, outChannels: config.decoderDim, kernelSize: 7)
        _blocks.wrappedValue = (0 ..< config.upsampleRates.count).map { idx in
            let inDim = config.decoderDim / (1 << idx)
            let outDim = config.decoderDim / (1 << (idx + 1))
            return FastDecoderBlock(inDim: inDim, outDim: outDim, upsampleRate: config.upsampleRates[idx])
        }
        let finalDim = config.decoderDim / (1 << config.upsampleRates.count)
        _outputSnake.wrappedValue = FastSnakeBeta(channels: finalDim)
        _outputConv.wrappedValue = FastCausalConv1d(inChannels: finalDim, outChannels: 1, kernelSize: 7)
    }

    func prepareForInference() {
        preTransformer.prepareRoPE(dtype: dtype)
        for b in blocks {
            b.act.prepareForInference(dtype: dtype)
            b.res1.act1.prepareForInference(dtype: dtype)
            b.res1.act2.prepareForInference(dtype: dtype)
            b.res2.act1.prepareForInference(dtype: dtype)
            b.res2.act2.prepareForInference(dtype: dtype)
            b.res3.act1.prepareForInference(dtype: dtype)
            b.res3.act2.prepareForInference(dtype: dtype)
        }
        outputSnake.prepareForInference(dtype: dtype)
    }

    /// Full decode for codes `[1, numQ, T]` -> mono waveform `[samples]` in float32.
    func decode(_ codes: MLXArray) -> MLXArray {
        let totalTime = codes.dim(2)
        let chunkSize = 300
        let leftContext = 25
        if totalTime <= chunkSize {
            let wav = forward(codes)
            return clip(wav.squeezed(axis: -1)[0].asType(.float32), min: -1, max: 1)
        }
        var parts: [MLXArray] = []
        var start = 0
        while start < totalTime {
            let end = min(start + chunkSize, totalTime)
            let ctx = min(leftContext, start)
            let chunk = codes[0..., 0..., (start - ctx) ..< end]
            let wav = forward(chunk)
            let trimmed = wav[0..., (ctx * totalUpsample)..., 0...]
            parts.append(trimmed)
            start = end
        }
        let full = concatenated(parts, axis: 1).squeezed(axis: -1)[0].asType(.float32)
        return clip(full, min: -1, max: 1)
    }

    private func forward(_ codes: MLXArray) -> MLXArray {
        // codes: [B, numQ, T] -> NLC [B, T, C] throughout!
        var h = quantizer.decode(codes)
        h = preConv(h)
        h = preTransformer(h)
        for u in upsample { h = u(h) }
        h = initConv(h)
        for b in blocks { h = b(h) }
        h = outputConv(outputSnake(h))
        return h
    }

    func resetStreamingState() {
        transformerCache = nil
        preConv.resetState()
        for u in upsample { u.resetState() }
        initConv.resetState()
        for b in blocks { b.resetState() }
        outputConv.resetState()
    }

    /// Incremental decode for codes `[1, numQ, newT]` -> mono chunk `[samples]` in float32.
    func streamingStep(_ codes: MLXArray) -> MLXArray {
        if transformerCache == nil {
            transformerCache = preTransformer.makeCache()
        }
        var h = quantizer.decode(codes)
        h = preConv.step(h)
        h = preTransformer(h, cache: transformerCache)
        for u in upsample { h = u.step(h) }
        h = initConv.step(h)
        for b in blocks { h = b.step(h) }
        h = outputConv.step(outputSnake(h))
        return clip(h.squeezed(axis: -1)[0].asType(.float32), min: -1, max: 1)
    }

    // MARK: - Loading (skips encoder.*, computes codebooks in fp32, casts to runtime dtype)

    static func load(from speechTokenizerDir: URL, config: FastTokenizerDecoderConfig, dtype: DType) throws -> FastQwen3SpeechDecoder {
        let fm = FileManager.default
        let files = try fm.contentsOfDirectory(at: speechTokenizerDir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        var rawWeights: [String: MLXArray] = [:]
        for file in files {
            let loaded = try MLX.loadArrays(url: file)
            for (k, v) in loaded {
                // Immediately drop the 225 MB encoder weights — never used for CustomVoice!
                if k.hasPrefix("encoder.") || k.hasPrefix("encoder_model.") { continue }
                rawWeights[k] = v
            }
        }

        var codebookSums: [String: MLXArray] = [:]
        var codebookUsage: [String: MLXArray] = [:]
        var mapped: [String: MLXArray] = [:]

        for (rawKey, rawVal) in rawWeights {
            var k = rawKey
            if k.hasPrefix("decoder.") {
                k = String(k.dropFirst("decoder.".count))
            }
            if k.hasPrefix("quantizer.rvq_first.input_proj.") || k.hasPrefix("quantizer.rvq_rest.input_proj.") {
                continue
            }
            if k.contains("._codebook.embedding_sum") {
                let base = k.replacingOccurrences(of: "._codebook.embedding_sum", with: "")
                codebookSums[base] = rawVal
                continue
            }
            if k.contains("._codebook.cluster_usage") {
                let base = k.replacingOccurrences(of: "._codebook.cluster_usage", with: "")
                codebookUsage[base] = rawVal
                continue
            }
            if k.contains("._codebook.initialized") { continue }

            var v = rawVal
            // Transpose PyTorch conv weights to MLX NLC layout.
            if k.hasSuffix(".conv.weight"), v.ndim == 3 {
                let isTranspose = (k.hasPrefix("upsample.") && k.contains(".0.conv.weight"))
                    || (k.hasPrefix("decoder.") && k.contains(".block.1.conv.weight"))
                if isTranspose {
                    // PyTorch ConvTranspose1d [in, out, k] -> MLX [out, k, in]
                    v = v.transposed(1, 2, 0)
                } else {
                    // PyTorch Conv1d [out, in/g, k] -> MLX [out, k, in/g]
                    v = v.transposed(0, 2, 1)
                }
            } else if k.hasSuffix("output_proj.weight"), k.hasPrefix("quantizer."), v.ndim == 3 {
                v = v.transposed(0, 2, 1)
            }

            // Remap keys to match FastQwen3SpeechDecoder module hierarchy.
            var newKey = k
            if newKey.hasPrefix("upsample.") {
                // upsample.<i>.0.conv.* -> upsample.<i>.conv.conv.*
                // upsample.<i>.1.*      -> upsample.<i>.convnext.*
                let parts = newKey.split(separator: ".")
                if parts.count >= 4 {
                    let idx = parts[1]
                    let sub = parts[2]
                    let rest = parts.dropFirst(3).joined(separator: ".")
                    if sub == "0" {
                        newKey = "upsample.\(idx).conv.\(rest)"
                    } else if sub == "1" {
                        newKey = "upsample.\(idx).convnext.\(rest)"
                    }
                }
            } else if newKey.hasPrefix("decoder.") {
                let parts = newKey.split(separator: ".")
                if parts.count >= 3, let layerIdx = Int(parts[1]) {
                    let rest = parts.dropFirst(2).joined(separator: ".")
                    if layerIdx == 0 {
                        newKey = "init_conv.\(rest)"
                    } else if layerIdx == 5 {
                        newKey = "output_snake.\(rest)"
                    } else if layerIdx == 6 {
                        newKey = "output_conv.\(rest)"
                    } else if layerIdx >= 1 && layerIdx <= 4 {
                        let blockIdx = layerIdx - 1
                        // block.0 -> act, block.1 -> upsample, block.2 -> res1, block.3 -> res2, block.4 -> res3
                        let bParts = rest.split(separator: ".")
                        if bParts.count >= 3, bParts[0] == "block" {
                            let sub = bParts[1]
                            let subRest = bParts.dropFirst(2).joined(separator: ".")
                            switch sub {
                            case "0": newKey = "blocks.\(blockIdx).act.\(subRest)"
                            case "1": newKey = "blocks.\(blockIdx).upsample.\(subRest)"
                            case "2": newKey = "blocks.\(blockIdx).res1.\(subRest)"
                            case "3": newKey = "blocks.\(blockIdx).res2.\(subRest)"
                            case "4": newKey = "blocks.\(blockIdx).res3.\(subRest)"
                            default: break
                            }
                        }
                    }
                }
            }

            // Cast runtime weights to target dtype (SnakeBeta alpha/beta stay fp32 for prepareForInference).
            let isSnakeParam = newKey.hasSuffix(".alpha") || newKey.hasSuffix(".beta")
            mapped[newKey] = isSnakeParam ? v.asType(.float32) : v.asType(dtype)
        }

        // Derive codebook embeddings in float32, cast to runtime dtype, discard sums & usage.
        let eps = Float(1e-5)
        for (base, sumArr) in codebookSums {
            guard let usageArr = codebookUsage[base] else { continue }
            let safeUsage = maximum(usageArr.asType(.float32), eps).reshaped(-1, 1)
            let emb = (sumArr.asType(.float32) / safeUsage).asType(dtype)
            mapped["\(base).embedding"] = emb
        }

        let decoder = FastQwen3SpeechDecoder(config: config, dtype: dtype)
        let pairs = mapped.map { ($0.key, $0.value) }
        try decoder.update(parameters: ModuleParameters.unflattened(pairs), verify: [.noUnusedKeys, .shapeMismatch])
        eval(decoder.parameters())
        decoder.prepareForInference()
        return decoder
    }
}

// MARK: - Shared RoPE helpers

func fastRotateHalf(_ x: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
}

func buildRoPETable(dim: Int, maxLen: Int, base: Float, dtype: DType) -> (MLXArray, MLXArray) {
    let arange = MLXArray(stride(from: 0, to: dim, by: 2)).asType(.float32)
    let invFreq = 1.0 / MLXArray(base).pow(arange / Float(dim)) // [dim/2]
    let pos = MLXArray(0 ..< maxLen).asType(.float32).reshaped(maxLen, 1)
    let freqs = pos * invFreq.reshaped(1, -1) // [maxLen, dim/2]
    let emb = concatenated([freqs, freqs], axis: -1) // [maxLen, dim]
    let cosT = MLX.cos(emb).asType(dtype).reshaped(1, maxLen, dim)
    let sinT = MLX.sin(emb).asType(dtype).reshaped(1, maxLen, dim)
    return (cosT, sinT)
}
