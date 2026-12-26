import Foundation
import MLX
import MLXNN
import XCTest

@testable import BackendMLX

/// Exercises both Base sizes without downloading weights or running a TTS model.
final class MLXQwen3Tests: XCTestCase {
  func testBaseNeedsPairedReferenceAndExplicitFastOptIn() async throws {
    try XCTSkipIf(nonEmpty(ProcessInfo.processInfo.environment["MLX_TTS_VOICE"]) != nil)
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: root) }
    for (size, width) in [("0b6", 1024), ("1b7", 2048)] {
      let json = """
        {"model_type":"qwen3_tts","tokenizer_type":"qwen3_tts_tokenizer_12hz",
         "tts_model_type":"base","tts_model_size":"\(size)",
         "talker_config":{"hidden_size":\(width),"codec_eos_token_id":2150,"vocab_size":3072,
         "num_code_groups":16,"codec_language_id":{"english":2050,"chinese":2055}}}
        """
      try Data(json.utf8).write(to: root.appendingPathComponent("config.json"))
      let base = ["model_path": root.path, "model_id": "local/qwen"]
      let pair = ["ref_audio": "reference.wav", "ref_text": "Reference."]
      let options = base.merging(pair) { _, new in new }
      let fast = pair.merging(["engine": "fast"]) { _, new in new }
      let invalid: [([String: String], String)] = [
        (["engine": "fast", "ref_audio": "reference.wav"], "ref_text"),
        (["engine": "fast", "ref_text": "Reference."], "ref_audio"),
        (pair.merging(["engine": "fast", "voice": "Vivian"]) { _, new in new }, "no preset"),
        (pair.merging(["fast_frame_multiplier": "8"]) { _, new in new }, "requires engine=fast"),
        (pair.merging(["fast_capture_weights": "cp"]) { _, new in new }, "requires engine=fast"),
        (pair.merging(["fast_fuse_projections": "both"]) { _, new in new }, "requires engine=fast"),
        (pair.merging(["fast_rope_view": "true"]) { _, new in new }, "requires engine=fast"),
        (pair.merging(["fast_steady_frames": "4"]) { _, new in new }, "requires engine=fast"),
        (fast.merging(["fast_steady_frames": "0"]) { _, new in new }, "1...32"),
        (fast.merging(["fast_steady_frames": "33"]) { _, new in new }, "1...32"),
        (fast.merging(["fast_steady_frames": "2.5"]) { _, new in new }, "1...32"),
        (fast.merging(["fast_rope_view": "1"]) { _, new in new }, "fast_rope_view must be"),
        (fast.merging(["fast_capture_weights": "true"]) { _, new in new }, "none|cp|talker|both"),
        (fast.merging(["fast_fuse_projections": "cp"]) { _, new in new }, "group_size=64"),
        (
          fast.merging(["compile": "false", "fast_capture_weights": "cp"]) { _, new in new },
          "requires compile=true"
        ),
        (
          fast.merging(["compile_talker": "false", "fast_capture_weights": "both"]) {
            _, new in new
          },
          "requires compile_talker=true"
        ),
      ]
      for (overrides, expected) in invalid {
        do {
          _ = try await MLXBackendFactory.make(base.merging(overrides) { _, new in new })
          XCTFail("Accepted invalid Base options")
        } catch MLXBackendError.invalidConfiguration(let message) {
          XCTAssertTrue(message.contains(expected), message)
        }
      }
      // Capturing only CP is valid with Talker compilation disabled.
      let accepted: [[String: String]] = [
        [:], ["engine": "fast"],
        ["engine": "fast", "fast_rope_view": "true", "compile": "false"],
        ["engine": "fast", "fast_rope_view": "false"],
        ["engine": "fast", "fast_steady_frames": "32"],
        ["engine": "fast", "fast_capture_weights": "cp", "compile_talker": "false"],
      ]
      for overrides in accepted {
        do {
          _ = try await MLXBackendFactory.make(options.merging(overrides) { _, new in new })
          XCTFail("Missing weights accepted")
        } catch MLXBackendError.invalidModelDirectory(_, let reason) {
          XCTAssertEqual(reason, "no safetensors")
        }
      }
    }
  }

  func testBaseFrameBudgetUsesOnlyTargetForMultiplier() throws {
    for stream in [true, false] {
      let budget = try XCTUnwrap(
        FastFrameBudget(
          targetTokenCount: 16, prefillTokens: 97, maxTokens: 8192, multiplier: 6,
          talkerContext: 32768, decoderContext: 8000, referenceFrames: 61, stream: stream))
      XCTAssertEqual(budget.frameLimit, 96)
      XCTAssertEqual(budget.decoderReferenceFrames, stream ? 25 : 61)
    }
  }

  func testFastStreamingChunksSwitchOnlyAtCompleteBoundariesAndFlushOnce() throws {
    func check(_ config: [String: String], total: Int, expected: [Int]) throws {
      let settings = try MLXStreamingSettings(config)
      try settings.validate(stream: true)
      var decoded = 0
      var chunks: [Range<Int>] = []
      for frame in 0..<total {
        if let range = settings.nextFastChunk(decoded: decoded, generated: frame + 1) {
          chunks.append(range)
          decoded = range.upperBound
        }
      }
      if let tail = settings.nextFastChunk(decoded: decoded, generated: total, final: true) {
        chunks.append(tail)
        decoded = tail.upperBound
      }
      XCTAssertNil(settings.nextFastChunk(decoded: decoded, generated: total, final: true))
      XCTAssertEqual(chunks.map(\.count), expected)
      XCTAssertEqual(chunks.flatMap { $0 }, Array(0..<total))
    }

    try check([:], total: 13, expected: [2, 2, 2, 2, 2, 2, 1])
    try check(["fast_steady_frames": "1"], total: 10, expected: [2, 2, 2, 2, 1, 1])
    try check(["fast_steady_frames": "32"], total: 41, expected: [2, 2, 2, 2, 32, 1])
    try check(
      ["fast_initial_frames": "12", "fast_steady_frames": "8"],
      total: 22, expected: [2, 2, 2, 2, 2, 2, 8, 2])
    try check(
      ["streaming_interval": "0.24", "fast_initial_frames": "10", "fast_steady_frames": "8"],
      total: 22, expected: [3, 3, 3, 3, 8, 2])
    XCTAssertThrowsError(try MLXStreamingSettings(["fast_initial_frames": "12"]))
    for invalid in ["0", "-1", "65", "2.5"] {
      XCTAssertThrowsError(try MLXStreamingSettings([
        "fast_steady_frames": "8", "fast_initial_frames": invalid,
      ]))
    }
    let three = ["streaming_interval": "0.24", "fast_steady_frames": "5"]
    try check(three, total: 0, expected: [])
    try check(three, total: 2, expected: [2])
    try check(three, total: 17, expected: [3, 3, 3, 5, 3])
    try check(
      ["streaming_interval": "0.8", "fast_steady_frames": "3"], total: 16, expected: [10, 3, 3])
  }

  func testFastSteadyFramesRequiresStreamingAtRequestTime() throws {
    try MLXStreamingSettings([:]).validate(stream: false)
    let settings = try MLXStreamingSettings(["fast_steady_frames": "2"])
    XCTAssertThrowsError(try settings.validate(stream: false)) { error in
      XCTAssertTrue(String(describing: error).contains("fast_steady_frames requires --stream"))
    }
  }

  private func tinyTalker() throws -> FastTalkerModel {
    let dimensions = """
      "hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,
      "num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,
      "num_code_groups":3,"vocab_size":64
      """
    let json = """
      {\(dimensions),"text_hidden_size":64,"text_vocab_size":64,
       "code_predictor_config":{\(dimensions),"attention_bias":true}}
      """
    let config = try JSONDecoder().decode(FastTalkerConfig.self, from: Data(json.utf8))
    return withRandomState(MLXRandom.RandomState(seed: 7)) { FastTalkerModel(config: config) }
  }

  private struct PackedRows: Equatable {
    let words: [UInt32]
    let scales: [Float]
    let offsets: [Float]
    let bias: [Float]

    init(_ layers: Linear?...) throws {
      let packed = try layers.map { try XCTUnwrap($0 as? QuantizedLinear) }
      words = packed.flatMap { $0.weight.asArray(UInt32.self) }
      scales = packed.flatMap { $0.scales.asArray(Float.self) }
      offsets = try packed.flatMap { try XCTUnwrap($0.biases).asArray(Float.self) }
      bias = packed.compactMap(\.bias).flatMap { $0.asArray(Float.self) }
    }
  }

  func testRoPEViewMatchesGroupedAttentionAfterPrefix() {
    MLX.Device.withDefaultDevice(.cpu) {
      for dtype in [DType.float32, .bfloat16] {
        let attention = withRandomState(MLXRandom.RandomState(seed: 7)) {
          FastTalkerAttention(
            hiddenSize: 64, numHeads: 4, numKvHeads: 2, headDim: 16, bias: true, rmsEps: 1e-6)
        }
        attention.apply { $0.asType(dtype) }
        let x = MLX.sin(MLXArray(0..<384).asType(.float32)).reshaped(1, 6, 64).asType(dtype)
        let baseline = buildRoPETable(dim: 16, maxLen: 6, base: 10_000, dtype: dtype)
        let view = buildRoPETable(dim: 16, maxLen: 6, base: 10_000, dtype: dtype, ropeView: true)
        XCTAssertEqual(baseline.1.shape, [1, 6, 16])
        XCTAssertEqual(view.1.shape, [1, 6, 2, 8])

        func forward(_ table: (MLXArray, MLXArray)) -> [MLXArray] {
          let (cos, sin) = table
          let (_, prefixK, prefixV) = attention.callFunctional(
            x[0..., 0..<3, 0...], cos: cos[0..., 0..<3, 0...], sin: sin[0..., 0..<3, 0...],
            keysIn: nil, valuesIn: nil, causal: true)
          let (out, k, v) = attention.callFunctional(
            x[0..., 3..<5, 0...], cos: cos[0..., 3..<5, 0...], sin: sin[0..., 3..<5, 0...],
            keysIn: prefixK, valuesIn: prefixV, causal: true)
          let slot = MLXArray.zeros([1, 2, 1, 16], dtype: dtype)
          let (step, keys, values) = attention.callStaticKV(
            x[0..., 5..., 0...], cos: cos[0..., 5..., 0...], sin: sin[0..., 5..., 0...],
            kBuf: concatenated([k, slot], axis: 2), vBuf: concatenated([v, slot], axis: 2),
            posScalar: MLXArray(Int32(5)), mask: MLXArray.zeros([1, 1, 1, 6], dtype: dtype))
          XCTAssertEqual(keys.shape, [1, 2, 6, 16])
          return [out, step, keys, values]
        }
        for (expected, actual) in zip(forward(baseline), forward(view)) {
          XCTAssertEqual(actual.dtype, dtype)
          XCTAssertTrue(arrayEqual(expected, actual).item(Bool.self))
        }
      }
    }
  }

  func testPackedProjectionFusionPreservesRowsAndGroupedAttention() throws {
    try MLX.Device.withDefaultDevice(.cpu) {
      let x = MLXArray(0..<128).asType(.float32).reshaped(1, 2, 64) / Float(128)
      let (cos, sin) = buildRoPETable(dim: 64, maxLen: 2, base: 10_000, dtype: .float32)
      for bits in [4, 8] {
        let model = try tinyTalker()
        quantize(model: model, groupSize: 64, bits: bits)
        eval(model.parameters())
        let bytes = model.innerState().reduce(0) { $0 + $1.nbytes }
        for (target, layer) in [
          (FastQwen3Target.cp, model.codePredictor.model.layers[0]),
          (.talker, model.model.layers[0]),
        ] {
          let attention = layer.selfAttn
          let mlp = layer.mlp
          weak var originalQuery: Linear? = attention.qProj
          let qkv = try PackedRows(attention.qProj, attention.kProj, attention.vProj)
          let gateUp = try PackedRows(mlp.gateProj, mlp.upProj)
          func forward() -> [MLXArray] {
            if target == .talker {
              let mask = createAdditiveCausalMask(2, dtype: .float32)
              let prefill = layer(x, cos: cos, sin: sin, mask: mask, cache: nil)
              let buffer = MLXArray.zeros([1, 1, 2, 64])
              let (step, k, v) = layer.callStaticKV(
                x[0..., 0..<1, 0...], cos: cos[0..., 0..<1, 0...], sin: sin[0..., 0..<1, 0...],
                kBuf: buffer, vBuf: buffer, posScalar: MLXArray(Int32(0)),
                mask: mask[0..<1, 0...].reshaped(1, 1, 1, 2))
              eval(prefill, step, k, v)
              return [prefill, step, k, v]
            }
            let (out, k, v) = layer.callFunctional(
              x, cos: cos, sin: sin, keysIn: nil, valuesIn: nil, causal: true)
            eval(out, k, v)
            return [out, k, v]
          }
          let before = forward()
          try model.fuseProjections(target)
          if target == .cp { XCTAssertNotNil(model.model.layers[0].selfAttn.kProj) }
          XCTAssertNil(originalQuery)
          XCTAssertNil(attention.kProj)
          XCTAssertNil(attention.vProj)
          XCTAssertNil(mlp.upProj)
          XCTAssertEqual(try PackedRows(attention.qProj), qkv)
          XCTAssertEqual(try PackedRows(mlp.gateProj), gateUp)
          XCTAssertEqual(model.innerState().reduce(0) { $0 + $1.nbytes }, bytes)
          for (expected, actual) in zip(before, forward()) {
            XCTAssertTrue(allClose(expected, actual, atol: 1e-6).item(Bool.self))
          }
        }
      }
    }
  }

  func testProjectionFusionRejectsUnpackedAndWrongGroupSize() throws {
    try MLX.Device.withDefaultDevice(.cpu) {
      let model = try tinyTalker()
      try model.fuseProjections(.none)
      XCTAssertThrowsError(try model.fuseProjections(.both))
      quantize(model: model, groupSize: 32, bits: 4)
      XCTAssertThrowsError(try model.fuseProjections(.talker))
      XCTAssertNotNil(model.model.layers[0].selfAttn.kProj)
    }
  }

  func testTopKRestoresOnlyBaseEOSAtOriginalScore() {
    MLX.Device.withDefaultDevice(.cpu) {
      let logits = MLXArray([Float(5), 1, 2]).reshaped(1, 3)
      let eos = MLXArray([Int32(2)]).reshaped(1, 1)
      func sample(_ eosNoise: Float, preserve: Bool = true, temperature: Float = 1) -> Int32 {
        let noise = MLXArray([0, 100, eosNoise]).reshaped(1, 3)
        return sampleLogitsCompiled(
          logits, gumbel: noise, temperature: temperature, topK: 1,
          preserveEOS: preserve ? eos : nil
        ).item(Int32.self)
      }
      XCTAssertEqual(sample(4), 2)
      XCTAssertEqual(sample(2), 0)
      XCTAssertEqual(sample(4, preserve: false), 0)
      XCTAssertEqual(sample(4, temperature: 0), 0)
    }
  }
}
