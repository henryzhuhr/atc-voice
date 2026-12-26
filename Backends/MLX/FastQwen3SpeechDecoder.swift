import Foundation
import MLX
import MLXAudioCore
import MLXFast
import MLXNN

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
    _preConv.wrappedValue = FastCausalConv1d(
      inChannels: config.codebookDim, outChannels: config.latentDim, kernelSize: 3)
    _upsample.wrappedValue = config.upsamplingRatios.map {
      FastUpsampleLayer(latentDim: config.latentDim, factor: $0)
    }
    _initConv.wrappedValue = FastCausalConv1d(
      inChannels: config.latentDim, outChannels: config.decoderDim, kernelSize: 7)
    _blocks.wrappedValue = (0..<config.upsampleRates.count).map { idx in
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
      let chunk = codes[0..., 0..., (start - ctx)..<end]
      let wav = forward(chunk)
      let trimmed = wav[0..., (ctx * totalUpsample)..., 0...]
      parts.append(trimmed)
      start = end
    }
    let full = concatenated(parts, axis: 1).squeezed(axis: -1)[0].asType(.float32)
    return clip(full, min: -1, max: 1)
  }

  /// Whole Base uses the upstream continuous decoder state over the entire ICL
  /// sequence. Drop an integer number of reference frames, including across steps.
  func decode(_ codes: MLXArray, referenceCodes: MLXArray) throws -> MLXArray {
    resetStreamingState()
    defer { resetStreamingState() }
    let all = concatenated([referenceCodes, codes], axis: 2)
    let referenceFrames = referenceCodes.dim(2)
    var parts: [MLXArray] = []
    for start in stride(from: 0, to: all.dim(2), by: 300) {
      try Task.checkCancellation()
      let end = min(start + 300, all.dim(2))
      let wav = streamingStep(all[0..., 0..., start..<end])
      eval(wav)
      if end > referenceFrames {
        let cut = max(0, referenceFrames - start) * totalUpsample
        parts.append(wav[cut...])
      }
    }
    return concatenated(parts, axis: 0)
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

  static func load(from speechTokenizerDir: URL, config: FastTokenizerDecoderConfig, dtype: DType)
    throws -> FastQwen3SpeechDecoder
  {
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
      if k.hasPrefix("quantizer.rvq_first.input_proj.")
        || k.hasPrefix("quantizer.rvq_rest.input_proj.")
      {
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
        let isTranspose =
          (k.hasPrefix("upsample.") && k.contains(".0.conv.weight"))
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
    try decoder.update(
      parameters: ModuleParameters.unflattened(pairs), verify: .all)
    eval(decoder.parameters())
    decoder.prepareForInference()
    return decoder
  }
}
