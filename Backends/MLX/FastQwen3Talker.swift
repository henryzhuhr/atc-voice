import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN
import Tokenizers

// MARK: - Compiled micro-kernels (Talker uncompiled path only — never call inside compiledCP!)

nonisolated(unsafe) private let compiledSiLUMul: (MLXArray, MLXArray) -> MLXArray = MLX.compile(shapeless: true) {
    silu($0) * $1
}

// MARK: - Fast Talker Attention (1D RoPE table lookup)

final class FastTalkerAttention: Module {
    let numHeads: Int
    let numKvHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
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

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                        mask: MLXArray?, cache: (any KVCache)?) -> MLXArray {
        let (b, t) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(b, t, numHeads, headDim)).transposed(0, 2, 1, 3)
        var k = kNorm(kProj(x).reshaped(b, t, numKvHeads, headDim)).transposed(0, 2, 1, 3)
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

    /// Pure functional forward used by the compiled 15-step CodePredictor frame graph.
    func callFunctional(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                        keysIn: MLXArray?, valuesIn: MLXArray?,
                        causal: Bool) -> (MLXArray, MLXArray, MLXArray) {
        let (b, t) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(b, t, numHeads, headDim)).transposed(0, 2, 1, 3)
        var k = kNorm(kProj(x).reshaped(b, t, numKvHeads, headDim)).transposed(0, 2, 1, 3)
        var v = vProj(x).reshaped(b, t, numKvHeads, headDim).transposed(0, 2, 1, 3)
        let cosE = expandedDimensions(cos, axis: 1)
        let sinE = expandedDimensions(sin, axis: 1)
        q = q * cosE + fastRotateHalf(q) * sinE
        k = k * cosE + fastRotateHalf(k) * sinE
        if let keysIn, let valuesIn {
            k = concatenated([keysIn, k], axis: 2)
            v = concatenated([valuesIn, v], axis: 2)
        }
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = causal ? .causal : .none
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: maskMode)
        let projected = oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
        return (projected, k, v)
    }

    /// Pure functional single-token decode step with static-shape KV buffers (`[1, kvHeads, maxLen, headDim]`)
    /// so `MLX.compile(inputs: [talker], shapeless: false)` fuses all 28 Talker layers into one static graph.
    func callStaticKV(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                      kBuf: MLXArray, vBuf: MLXArray, posScalar: MLXArray,
                      mask: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let (b, t) = (x.dim(0), x.dim(1))
        var q = qNorm(qProj(x).reshaped(b, t, numHeads, headDim)).transposed(0, 2, 1, 3)
        var k = kNorm(kProj(x).reshaped(b, t, numKvHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(b, t, numKvHeads, headDim).transposed(0, 2, 1, 3)
        let cosE = expandedDimensions(cos, axis: 1)
        let sinE = expandedDimensions(sin, axis: 1)
        q = q * cosE + fastRotateHalf(q) * sinE
        k = k * cosE + fastRotateHalf(k) * sinE
        let posIdx = broadcast(posScalar.reshaped(1, 1, 1, 1), to: [b, numKvHeads, 1, headDim])
        let kBufNew = putAlong(kBuf, posIdx, values: k, axis: 2)
        let vBufNew = putAlong(vBuf, posIdx, values: v, axis: 2)
        let out = MLXFast.scaledDotProductAttention(queries: q, keys: kBufNew, values: vBufNew, scale: scale, mask: mask)
        let projected = oProj(out.transposed(0, 2, 1, 3).reshaped(b, t, -1))
        return (projected, kBufNew, vBufNew)
    }
}

final class FastSwiGLUMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        _gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray, compiled: Bool = false) -> MLXArray {
        let gate = gateProj(x)
        let up = upProj(x)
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

    init(hiddenSize: Int, intermediateSize: Int, numHeads: Int, numKvHeads: Int,
         headDim: Int, bias: Bool, rmsEps: Float) {
        _selfAttn.wrappedValue = FastTalkerAttention(
            hiddenSize: hiddenSize, numHeads: numHeads, numKvHeads: numKvHeads,
            headDim: headDim, bias: bias, rmsEps: rmsEps
        )
        _mlp.wrappedValue = FastSwiGLUMLP(hiddenSize: hiddenSize, intermediateSize: intermediateSize)
        _inputLayernorm.wrappedValue = RMSNorm(dimensions: hiddenSize, eps: rmsEps)
        _postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: hiddenSize, eps: rmsEps)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                        mask: MLXArray?, cache: (any KVCache)?) -> MLXArray {
        var h = x + selfAttn(inputLayernorm(x), cos: cos, sin: sin, mask: mask, cache: cache)
        h = h + mlp(postAttentionLayernorm(h), compiled: true)
        return h
    }

    func callFunctional(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                        keysIn: MLXArray?, valuesIn: MLXArray?,
                        causal: Bool) -> (MLXArray, MLXArray, MLXArray) {
        let (attnOut, kOut, vOut) = selfAttn.callFunctional(
            inputLayernorm(x), cos: cos, sin: sin, keysIn: keysIn, valuesIn: valuesIn, causal: causal
        )
        var h = x + attnOut
        h = h + mlp(postAttentionLayernorm(h))
        return (h, kOut, vOut)
    }

    func callStaticKV(_ x: MLXArray, cos: MLXArray, sin: MLXArray,
                      kBuf: MLXArray, vBuf: MLXArray, posScalar: MLXArray,
                      mask: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let (attnOut, kNew, vNew) = selfAttn.callStaticKV(
            inputLayernorm(x), cos: cos, sin: sin, kBuf: kBuf, vBuf: vBuf, posScalar: posScalar, mask: mask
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
        _codecEmbedding.wrappedValue = (0 ..< config.numCodeGroups - 1).map { _ in
            Embedding(embeddingCount: config.vocabSize, dimensions: talkerHiddenSize)
        }
        self.layers = (0 ..< config.numHiddenLayers).map { _ in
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
        _lmHead.wrappedValue = (0 ..< config.numCodeGroups - 1).map { _ in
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
    /// - `cosTable`: `[1, 16, headDim]`
    /// - `sinTable`: `[1, 16, headDim]`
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

        for step in 0 ..< numSteps {
            var x: MLXArray
            if step == 0 {
                x = concatenated([codeHidden, code0Embed], axis: 1) // [1, 2, H]
            } else {
                let prevCode = codes[step - 1]
                let prevEmbed = model.codecEmbedding[step - 1](prevCode) // [1, 1, H]
                embedSum = embedSum.map { $0 + prevEmbed } ?? prevEmbed
                x = prevEmbed
            }
            if let projection {
                x = projection(x)
            }
            let seqLen = x.dim(1)
            let cos = cosTable[0..., offset ..< (offset + seqLen), 0...]
            let sin = sinTable[0..., offset ..< (offset + seqLen), 0...]
            let isCausal = seqLen > 1
            for l in 0 ..< numLayers {
                let (h, kOut, vOut) = model.layers[l].callFunctional(
                    x, cos: cos, sin: sin, keysIn: ks[l], valuesIn: vs[l], causal: isCausal
                )
                x = h
                ks[l] = kOut
                vs[l] = vOut
            }
            offset += seqLen

            let lastHidden = model.norm(x[0..., (-1)..., 0...]) // [1, 1, H]
            let logits = lmHead[step](lastHidden).squeezed(axis: 1) // [1, vocabSize]
            let noise = gumbel[step ..< (step + 1), 0...] // [1, vocabSize]
            let nextCode = sampleLogitsCompiled(logits, gumbel: noise, temperature: temperature, topK: topK)
            codes.append(nextCode)
        }

        // Add the last code's embedding to complete the sum of codes 1..15.
        let lastCode = codes[numSteps - 1]
        let lastEmbed = model.codecEmbedding[numSteps - 1](lastCode)
        let totalResidualEmbed = (embedSum ?? lastEmbed) + lastEmbed
        let allResidual = concatenated(codes, axis: 1) // [1, 15]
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
        _codecEmbedding.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        _textEmbedding.wrappedValue = Embedding(embeddingCount: config.textVocabSize, dimensions: config.textHiddenSize)
        self.layers = (0 ..< config.numHiddenLayers).map { _ in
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

    func forward(_ xIn: MLXArray, cosTable: MLXArray, sinTable: MLXArray,
                 cache: [any KVCache]) -> (MLXArray, MLXArray) {
        let t = xIn.dim(1)
        let offset = cache[0].offset
        let cos = cosTable[0..., offset ..< (offset + t), 0...]
        let sin = sinTable[0..., offset ..< (offset + t), 0...]
        let mask: MLXArray? = t > 1 ? createAdditiveCausalMask(t, offset: offset, dtype: xIn.dtype) : nil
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
func sampleLogitsCompiled(_ logits: MLXArray, gumbel: MLXArray, temperature: Float, topK: Int) -> MLXArray {
    if temperature <= 0 {
        return argMax(logits, axis: -1, keepDims: true).asType(.int32)
    }
    var filtered = logits
    let vocabSize = logits.dim(-1)
    if topK > 0 && topK < vocabSize {
        // Ascending partition of -logits puts the topK largest values in positions 0..<topK.
        // The value at index (topK - 1) is the kth largest negated, i.e., threshold = -part[topK-1].
        let negPart = partitioned(-logits, kth: topK - 1, axis: -1)
        let threshold = -negPart[0..., (topK - 1) ..< topK]
        let negInf = MLXArray(-Float.infinity, dtype: logits.dtype)
        filtered = which(logits .>= threshold, logits, negInf)
    }
    let scaled = filtered.asType(.float32) / temperature + gumbel.asType(.float32)
    return argMax(scaled, axis: -1, keepDims: true).asType(.int32)
}

private func createAdditiveCausalMask(_ seqLen: Int, offset: Int = 0, dtype: DType) -> MLXArray {
    let col = MLXArray(0 ..< (offset + seqLen)).reshaped(1, offset + seqLen)
    let row = MLXArray(offset ..< (offset + seqLen)).reshaped(seqLen, 1)
    let negInf = MLXArray(-Float.infinity, dtype: dtype)
    return which(col .<= row, MLXArray(0, dtype: dtype), negInf)
}

// MARK: - Prefix KV Cache snapshot

private struct PrefixCacheEntry {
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
    private var talkerCosTable: MLXArray
    private var talkerSinTable: MLXArray
    private let cpCosTable: MLXArray
    private let cpSinTable: MLXArray
    private let suppressMask: MLXArray
    private let ttsBosEmbed: MLXArray
    private let ttsEosEmbed: MLXArray
    private let ttsPadEmbed: MLXArray
    private let codecPadEmbed: MLXArray
    private let codecBosEmbed: MLXArray
    private let eosTokenArray: MLXArray
    private let modelDType: DType

    // Static-KV compiled Talker parameters
    private static let staticMaxLen = 256
    private let staticPositions: MLXArray

    // Compiled graphs
    private var compiledCP: (([MLXArray]) -> [MLXArray])?
    private var compiledTalkerStep: (([MLXArray]) -> [MLXArray])?
    private let cpCompiledEnabled: Bool
    private let talkerCompiledEnabled: Bool

    // Prefix KV cache keyed by "\(speaker.lowercased())|\(language.lowercased())"
    private var prefixCache: [String: PrefixCacheEntry] = [:]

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
        let (tCos, tSin) = buildRoPETable(dim: tc.headDim, maxLen: 2048, base: tc.ropeTheta, dtype: modelDType)
        let (cCos, cSin) = buildRoPETable(dim: tc.codePredictorConfig.headDim, maxLen: 16, base: tc.codePredictorConfig.ropeTheta, dtype: modelDType)
        self.talkerCosTable = tCos
        self.talkerSinTable = tSin
        self.cpCosTable = cCos
        self.cpSinTable = cSin

        // Precompute suppress mask: -inf for [vocabSize-1024 ..< vocabSize] except eosTokenId.
        var maskVals = [Float](repeating: 0.0, count: tc.vocabSize)
        for i in (tc.vocabSize - 1024) ..< tc.vocabSize where i != tc.codecEosTokenId {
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
        self.ttsBosEmbed = ttsEmbeds[0..., 0 ..< 1, 0...]
        self.ttsEosEmbed = ttsEmbeds[0..., 1 ..< 2, 0...]
        self.ttsPadEmbed = ttsEmbeds[0..., 2 ..< 3, 0...]

        let codecSuffix = talker.model.codecEmbedding(MLXArray([Int32(tc.codecPadId), Int32(tc.codecBosId)]).reshaped(1, 2))
        self.codecPadEmbed = codecSuffix[0..., 0 ..< 1, 0...]
        self.codecBosEmbed = codecSuffix[0..., 1 ..< 2, 0...]
        self.eosTokenArray = MLXArray([Int32(tc.codecEosTokenId)]).reshaped(1, 1)
        self.staticPositions = MLXArray(Int32(0) ..< Int32(Self.staticMaxLen)).reshaped(1, 1, 1, Self.staticMaxLen)

        eval(
            talkerCosTable, talkerSinTable, cpCosTable, cpSinTable,
            suppressMask, ttsBosEmbed, ttsEosEmbed, ttsPadEmbed,
            codecPadEmbed, codecBosEmbed, eosTokenArray, staticPositions
        )
        self.cpCompiledEnabled = enableCompile
        self.talkerCompiledEnabled = enableCompile && compileTalker
    }

    // MARK: - Loading

    static func load(
        from modelDir: URL,
        modelConfig: FastQwen3ModelConfig,
        decoderDType: FastDecoderDType,
        enableCompile: Bool,
        compileTalker: Bool = true
    ) async throws -> FastQwen3TTSEngine {
        let fm = FileManager.default
        let tc = modelConfig.talkerConfig

        // 1. Load Talker + CodePredictor weights
        var talkerWeights: [String: MLXArray] = [:]
        let modelFiles = try fm.contentsOfDirectory(at: modelDir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        for file in modelFiles {
            let loaded = try MLX.loadArrays(url: file)
            for (k, v) in loaded where k.hasPrefix("talker.") {
                talkerWeights[String(k.dropFirst("talker.".count))] = v
            }
        }

        // Detect model floating dtype from a floating tensor (scales or norms).
        let modelDType: DType = talkerWeights.values.first(where: { $0.dtype == .bfloat16 || $0.dtype == .float16 || $0.dtype == .float32 })?.dtype ?? .bfloat16

        let talker = FastTalkerModel(config: tc)
        if let q = modelConfig.quantization {
            let qTuple = (groupSize: q.groupSize, bits: q.bits, mode: QuantizationMode.affine)
            quantize(model: talker) { path, _ in
                guard talkerWeights["\(path).scales"] != nil else { return nil }
                return qTuple
            }
        }
        try talker.update(parameters: ModuleParameters.unflattened(talkerWeights.map { ($0.key, $0.value) }), verify: .all)
        eval(talker.parameters())
        // Release raw dictionary immediately before loading decoder.
        talkerWeights.removeAll(keepingCapacity: false)

        // 2. Load Tokenizer (requires tokenizer.json; fallback to existing overlay generation handled by BackendMLX)
        let tokenizer = try await AutoTokenizer.from(modelFolder: modelDir)

        // 3. Load Decoder-only Speech Tokenizer (skips 225 MB encoder!)
        let stDir = modelDir.appendingPathComponent("speech_tokenizer", isDirectory: true)
        let stConfigURL = stDir.appendingPathComponent("config.json")
        let stConfigData = try Data(contentsOf: stConfigURL)
        let stConfig = try JSONDecoder().decode(FastTokenizerConfig.self, from: stConfigData)
        let decoder = try FastQwen3SpeechDecoder.load(
            from: stDir,
            config: stConfig.decoderConfig,
            dtype: decoderDType.mlxDType
        )

        return FastQwen3TTSEngine(
            modelConfig: modelConfig,
            tokenizerConfig: stConfig,
            talker: talker,
            decoder: decoder,
            tokenizer: tokenizer,
            decoderDType: decoderDType,
            modelDType: modelDType,
            enableCompile: enableCompile,
            compileTalker: compileTalker
        )
    }

    // MARK: - Prefix KV Cache

    /// Prebuilds invariant `(speaker, language)` prefix KV state for instant per-request reuse.
    func buildPrefixCache(speaker: String, language: String, instruction: String?) -> Int {
        let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
        if let existing = prefixCache[key] { return existing.offset }

        let prefixEmbeds = buildInvariantPrefixEmbeds(speaker: speaker, language: language, instruction: instruction)
        let cache = talker.makeCache()
        _ = talker.forward(prefixEmbeds, cosTable: talkerCosTable, sinTable: talkerSinTable, cache: cache)
        var snapshot: [(MLXArray, MLXArray)] = []
        var toEval: [MLXArray] = []
        for layerCache in cache {
            let st = layerCache.state
            if st.count == 2 {
                let ks = st[0]
                let vs = st[1]
                snapshot.append((ks, vs))
                toEval.append(ks)
                toEval.append(vs)
            }
        }
        eval(toEval)
        let offset = cache[0].offset
        prefixCache[key] = PrefixCacheEntry(kvStates: snapshot, offset: offset)
        return offset
    }

    private func restorePrefixCache(speaker: String, language: String, instruction: String?) -> [any KVCache] {
        let key = "\(speaker.lowercased())|\(language.lowercased())|\(instruction ?? "")"
        let cache = talker.makeCache()
        guard let entry = prefixCache[key], entry.kvStates.count == cache.count else {
            return cache
        }
        for i in 0 ..< cache.count {
            if let kv = cache[i] as? KVCacheSimple {
                kv.state = [entry.kvStates[i].0, entry.kvStates[i].1]
            }
        }
        return cache
    }

    private func buildInvariantPrefixEmbeds(speaker: String, language: String, instruction: String?) -> MLXArray {
        let tc = modelConfig.talkerConfig
        let chatPrefix = "<|im_start|>assistant\n"
        let roleIds = tokenizer.encode(text: chatPrefix).prefix(3).map { Int32($0) }
        let roleEmbed = talker.textProjection(talker.model.textEmbedding(MLXArray(roleIds).reshaped(1, -1)))

        var langId = tc.codecLanguageId[language.lowercased()]
        if let dialect = tc.spkIsDialect[speaker.lowercased()], dialect.isDialect,
           let dName = dialect.dialectName, let dId = tc.codecLanguageId[dName] {
            langId = dId
        }
        let codecPrefill: [Int32] = if let langId {
            [Int32(tc.codecThinkId), Int32(tc.codecThinkBosId), Int32(langId), Int32(tc.codecThinkEosId)]
        } else {
            [Int32(tc.codecNothinkId), Int32(tc.codecThinkBosId), Int32(tc.codecThinkEosId)]
        }
        var codecEmbed = talker.model.codecEmbedding(MLXArray(codecPrefill).reshaped(1, -1))
        if let spkId = tc.spkId[speaker.lowercased()]?.intValue {
            let spkEmbed = talker.model.codecEmbedding(MLXArray([Int32(spkId)]).reshaped(1, 1))
            codecEmbed = concatenated([codecEmbed, spkEmbed.asType(codecEmbed.dtype), codecPadEmbed, codecBosEmbed], axis: 1)
        } else {
            codecEmbed = concatenated([codecEmbed, codecPadEmbed, codecBosEmbed], axis: 1)
        }
        let padCount = codecEmbed.dim(1) - 2
        let padEmbeds = broadcast(ttsPadEmbed, to: [1, padCount, ttsPadEmbed.dim(-1)])
        var combined = concatenated([padEmbeds, ttsBosEmbed], axis: 1)
        combined = combined + codecEmbed[0..., ..<(-1), 0...]

        if let instruction, !instruction.isEmpty {
            let instText = "<|im_start|>user\n\(instruction)<|im_end|>\n"
            let instIds = tokenizer.encode(text: instText).map { Int32($0) }
            let instEmbed = talker.textProjection(talker.model.textEmbedding(MLXArray(instIds).reshaped(1, -1)))
            return concatenated([instEmbed, roleEmbed, combined], axis: 1)
        }
        return concatenated([roleEmbed, combined], axis: 1)
    }

    private func buildVariableTextEmbeds(text: String) -> (MLXArray, Int) {
        let chatText = "<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n"
        let fullIds = tokenizer.encode(text: chatText).map { Int32($0) }
        let start = min(3, fullIds.count)
        let end = max(start, fullIds.count - 5)
        let textIds = Array(fullIds[start ..< end])
        let textEmbed = talker.textProjection(talker.model.textEmbedding(MLXArray(textIds).reshaped(1, -1)))
        let textAll = concatenated([textEmbed, ttsEosEmbed], axis: 1)
        let textWithCodecPad = textAll + codecPadEmbed
        let bosStep = ttsPadEmbed + codecBosEmbed
        let variable = concatenated([textWithCodecPad, bosStep], axis: 1)
        return (variable, textIds.count)
    }

    // MARK: - Compiled CodePredictor wrapper

    private func ensureCompiledCodePredictor(temperature: Float, topK: Int) -> (([MLXArray]) -> [MLXArray])? {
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

    private func ensureCompiledTalkerStep() -> (([MLXArray]) -> [MLXArray])? {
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
            let kBufs = Array(arrays[4 ..< (4 + numLayers)])
            let vBufs = Array(arrays[(4 + numLayers) ..< (4 + 2 * numLayers)])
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
            let (c, s) = buildRoPETable(dim: tc.headDim, maxLen: newLen, base: tc.ropeTheta, dtype: modelDType)
            talkerCosTable = c
            talkerSinTable = s
            eval(talkerCosTable, talkerSinTable)
        }

        // Prefill variable text tokens (prefix KV already restored!).
        var (logits, hidden) = talker.forward(variableEmbeds, cosTable: talkerCosTable, sinTable: talkerSinTable, cache: cache)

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
            for i in 0 ..< numLayers {
                let st = cache[i].state
                guard st.count == 2 else { kb.removeAll(); break }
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
            var l2d = stepLogits.squeezed(axis: 1) + suppressMask // [1, vocabSize]
            if repetitionPenalty != 1.0 && !stepRepTokens.isEmpty {
                let ids = stepRepTokens.filter { $0 < tc.vocabSize }.map { Int32($0) }
                if !ids.isEmpty {
                    let idArr = MLXArray(ids).reshaped(1, -1)
                    let selected = takeAlong(l2d, idArr, axis: -1)
                    let penalized = which(selected .< 0, selected * repetitionPenalty, selected / repetitionPenalty)
                    l2d = putAlong(l2d, idArr, values: penalized, axis: -1)
                }
            }
            let code0Gumbel = MLXRandom.gumbel([1, tc.vocabSize], dtype: .float32)
            let nextToken = sampleLogitsCompiled(l2d, gumbel: code0Gumbel, temperature: temperature, topK: topK)
            let isEOS = nextToken .== eosTokenArray

            let code0Embed = talker.model.codecEmbedding(nextToken) // [1, 1, H]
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
            let allCodes = concatenated([nextToken, residualCodes], axis: 1) // [1, 16]
            let nextInput = ttsPadEmbed + code0Embed + residualEmbedSum
            return (nextToken, allCodes, nextInput, isEOS)
        }

        // Launch step 0 and run AR loop with 2-stage GPU pipelining + overlapped streaming decode.
        var step = 0
        while step < effectiveMaxTokens {
            try Task.checkCancellation()
            let cur = buildNextStep(stepLogits: logits, stepHidden: hidden, stepRepTokens: seenTalkerTokens)
            asyncEval(cur.nextToken, cur.isEOS, cur.allCodes, cur.nextInput)

            // Queue speculative next Talker forward before synchronizing on cur so the GPU
            // transitions immediately from CodePredictor -> Talker without a host bubble.
            // Talker uses no RNG, so discarding 1 speculative forward on EOS is bit-exact.
            let hasNext = (step + 1) < effectiveMaxTokens
            var nextLogits: MLXArray? = nil
            var nextHidden: MLXArray? = nil
            if hasNext {
                if let talkerStepFn, let kb = staticKBufs, let vb = staticVBufs, staticPos < Self.staticMaxLen {
                    let posScalar = MLXArray(Int32(staticPos))
                    let cosSlice = talkerCosTable[0..., staticPos ..< (staticPos + 1), 0...]
                    let sinSlice = talkerSinTable[0..., staticPos ..< (staticPos + 1), 0...]
                    let out = talkerStepFn([cur.nextInput, posScalar, cosSlice, sinSlice] + kb + vb)
                    let nl = out[0]
                    let nh = out[1]
                    let newK = Array(out[2 ..< (2 + numLayers)])
                    let newV = Array(out[(2 + numLayers) ..< (2 + 2 * numLayers)])
                    staticKBufs = newK
                    staticVBufs = newV
                    staticPos += 1
                    nextLogits = nl
                    nextHidden = nh
                    asyncEval([nl, nh] + newK + newV)
                } else {
                    // Seamless fallback when sequence exceeds staticMaxLen.
                    if let kb = staticKBufs, let vb = staticVBufs {
                        for i in 0 ..< numLayers {
                            if let kv = cache[i] as? KVCacheSimple {
                                kv.state = [kb[i][0..., 0..., ..<staticPos, 0...], vb[i][0..., 0..., ..<staticPos, 0...]]
                            }
                        }
                        staticKBufs = nil
                        staticVBufs = nil
                    }
                    let ns = talker.forward(cur.nextInput, cosTable: talkerCosTable, sinTable: talkerSinTable, cache: cache)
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
                let chunkCodes = stacked(Array(generatedCodes[decodedTokens...]), axis: 1).transposed(0, 2, 1) // [1, 16, T]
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
                let chunkCodes = stacked(Array(generatedCodes[decodedTokens...]), axis: 1).transposed(0, 2, 1)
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
