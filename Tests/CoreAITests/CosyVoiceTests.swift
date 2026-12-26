import CoreAI
import Foundation
import XCTest

@testable import BackendCoreAI

final class CosyVoiceTests: XCTestCase {
  private func config(
    _ version: CosyVoiceVersion = .v2, extra: [String: Any] = [:]
  ) throws -> CosyVoiceCoreAIConfig {
    var fields: [String: Any] = [
      "version": version.rawValue, "hidden_size": 896, "num_layers": 24, "num_kv_heads": 2,
      "head_dim": 64, "max_seq_len": 512, "speech_token_size": 6561,
      "vocab_out_size": version == .v2 ? 6564 : 6761,
      "eos_token": version == .v2 ? 6561 : 6562,
      "token_mel_ratio": 2, "sample_rate": 24_000, "cfg_rate": 0.7,
    ]
    fields.merge(extra) { _, new in new }
    return try JSONDecoder().decode(
      CosyVoiceCoreAIConfig.self, from: JSONSerialization.data(withJSONObject: fields))
  }

  func testVersionStaticGraphAndParameterValidation() throws {
    let cfg = try config()
    XCTAssertNoThrow(try cfg.validate(version: .v2, flowSteps: 6, chunkTokens: 25))
    XCTAssertThrowsError(try cfg.validate(version: .v3, flowSteps: 6, chunkTokens: 25))
    XCTAssertThrowsError(try cfg.validate(version: .v2, flowSteps: 0, chunkTokens: 25))
    XCTAssertThrowsError(try cfg.validate(version: .v2, flowSteps: 10, chunkTokens: 0))
    let invalid = try config(extra: ["flow_token_buckets": [513]])
    XCTAssertThrowsError(try invalid.validate(version: .v2, flowSteps: 10, chunkTokens: 25))
    let partial = try config(extra: ["flow_chunk_tokens": 25])
    XCTAssertThrowsError(try partial.validate(version: .v2, flowSteps: 10, chunkTokens: 25))
  }

  func testTop25MatchesStableSortAtTiesAndCutoff() throws {
    XCTAssertEqual(try CosyVoiceSampler("sort"), .sort)
    XCTAssertEqual(try CosyVoiceSampler("top25"), .top25)
    XCTAssertThrowsError(try CosyVoiceSampler("top24"))
    for count in [0, 1, 24, 25, 26, 50, 6564, 6761] {
      let ties = [Float](repeating: 0.5, count: count)
      let ascending = (0..<count).map { Float($0) / Float(count) }
      let mixed = (0..<count).map { Float(($0 * 13) % 41) / 41 }
      for probabilities in [ties, ascending, mixed] {
        let expected = CosyVoiceSampler.sort.ranked(probabilities).prefix(25)
        let actual = CosyVoiceSampler.top25.ranked(probabilities)
        XCTAssertEqual(actual.map(\.offset), expected.map(\.offset))
        XCTAssertEqual(actual.map(\.element), expected.map(\.element))
      }
    }
  }

  func testSamplerStopMaskAndFullVocabularyRepetitionDraws() throws {
    for version in [CosyVoiceVersion.v2, .v3] {
      let cfg = try config(version)
      let stop = cfg.vocabOutSize - 1
      var logits = [Float](repeating: -10_000, count: cfg.vocabOutSize)
      logits[stop] = 2000
      logits[30] = 1000
      // This probability underflows to zero before resampling and falls outside the top 25.
      logits[6540] = 0
      for mode in [CosyVoiceSampler.sort, .top25] {
        var rng = CosyVoiceSeededRNG(seed: 42)
        var reference = rng
        func sample(_ decoded: [Int32], mask: Bool) throws -> Int32 {
          try CoreAICosyVoiceBackend.rasSample(
            logits: logits, decoded: decoded, ignoreEos: mask, config: cfg,
            sampler: mode, rng: &rng)
        }
        XCTAssertEqual(try sample([], mask: true), 30)
        XCTAssertEqual(try sample([30], mask: true), 6540)
        XCTAssertEqual(try sample([30] + Array(repeating: 0, count: 10), mask: true), 30)
        XCTAssertEqual(try sample([], mask: false), Int32(stop))
        for _ in 0..<5 { _ = reference.nextFloat() }  // Four samples, one additional draw.
        XCTAssertEqual(rng.nextU64(), reference.nextU64())
      }
    }
  }

  func testTop25MatchesSeededSortSequenceForBothVocabularies() throws {
    for version in [CosyVoiceVersion.v2, .v3] {
      let cfg = try config(version)
      for seed in [UInt64(0), 42, UInt64.max] {
        var sorted = CosyVoiceSeededRNG(seed: seed)
        var fast = sorted
        var history: [Int32] = []
        for step in 0..<12 {
          var logits = [Float](repeating: -1000, count: cfg.vocabOutSize)
          // Five equal scores hit the top-p boundary. More than 25 hit the top-k cutoff.
          let count = [5, 25, 32, cfg.vocabOutSize][step % 4]
          for i in 0..<count {
            logits[i] = count == cfg.vocabOutSize ? Float((i * 73 + step) % 89) / 8 : 0
          }
          let expected = try CoreAICosyVoiceBackend.rasSample(
            logits: logits, decoded: history, ignoreEos: step < 6, config: cfg,
            sampler: .sort, rng: &sorted)
          let actual = try CoreAICosyVoiceBackend.rasSample(
            logits: logits, decoded: history, ignoreEos: step < 6, config: cfg,
            sampler: .top25, rng: &fast)
          XCTAssertEqual(actual, expected)
          history.append(expected)
        }
        XCTAssertEqual(fast.nextU64(), sorted.nextU64())
      }
    }
  }

  func testPrefillWidthRequiresMatchingExportAndKeepsSingleStep() throws {
    for version in [CosyVoiceVersion.v2, .v3] {
      let legacy = try config(version)
      try legacy.validate(version: version, flowSteps: 5, chunkTokens: 25)
      for width in [16, 32] {
        XCTAssertThrowsError(
          try legacy.validate(version: version, flowSteps: 5, chunkTokens: 25, prefillBlock: width))
        let model = try config(version, extra: ["llm_prefill_block": width])
        try model.validate(version: version, flowSteps: 5, chunkTokens: 25, prefillBlock: 1)
        try model.validate(version: version, flowSteps: 5, chunkTokens: 25, prefillBlock: width)
        for invalid in [-1, 0, 2, 8, 16, 32, 64] where invalid != width {
          XCTAssertThrowsError(
            try model.validate(
              version: version, flowSteps: 5, chunkTokens: 25, prefillBlock: invalid))
        }
      }
    }
  }

  func testPrefillGroupsOnlyCompleteBlocksInOriginalOrder() {
    let prompt: [Int32] = [1, 151_646, 2]
    let text: [Int32] = [3, 4]
    let initial: [CosyVoicePrefill.Input] = [
      .sos, .text(1), .text(151_646), .text(2), .text(3), .text(4), .task,
    ]
    for length in [8, 15, 16, 17, 31, 32, 33, 160, 167, 511] {
      let speech = (0..<(length - initial.count)).map { Int32($0) }
      let expected = initial + speech.map(CosyVoicePrefill.Input.speech)
      for width in [1, 16, 32] {
        let plan = CosyVoicePrefill(
          promptText: prompt, text: text, promptSpeech: speech, block: width)
        XCTAssertEqual(plan.blocks.count, width == 1 ? 0 : length / width)
        XCTAssertEqual(plan.remainder.count, width == 1 ? length : length % width)
        var visited: [CosyVoicePrefill.Input] = []
        for range in plan.blocks {
          XCTAssertEqual(range.count, width)
          visited.append(contentsOf: plan.inputs[range])
        }
        visited.append(contentsOf: plan.inputs[plan.remainder])
        XCTAssertEqual(visited, expected)
      }
    }
  }

  func testPrefillAbsolutePositionsAndCausalMaskMatchSequentialDecoding() throws {
    for width in [16, 32] {
      let capacity = width * 2 + 2
      var cursor = CosyVoiceLLMCursor(capacity: capacity)
      var single = CosyVoiceLLMCursor(capacity: capacity)
      XCTAssertThrowsError(try cursor.take(0))
      for count in [width, width, 1, 1] {
        let start = cursor.position
        let batch = try cursor.take(count)
        XCTAssertEqual(batch.positions, (start..<(start + count)).map { Int32($0) })
        XCTAssertEqual(batch.attention.count, count * capacity)
        for row in 0..<count {
          let step = try single.take(1)
          let expected: [Float] = (0..<capacity).map { $0 <= start + row ? 0 : -1e4 }
          let mask = Array(batch.attention[(row * capacity)..<((row + 1) * capacity)])
          XCTAssertEqual(mask, expected)
          XCTAssertEqual(mask, step.attention)
          XCTAssertEqual(batch.positions[row], step.positions[0])
        }
      }
      XCTAssertEqual(cursor.position, capacity)
      XCTAssertThrowsError(try cursor.take(1))
      XCTAssertEqual(cursor.position, capacity)
      var fresh = CosyVoiceLLMCursor(capacity: capacity)
      XCTAssertEqual(try fresh.take(1).attention, [0] + Array(repeating: -1e4, count: capacity - 1))
      XCTAssertThrowsError(try fresh.take(capacity))
      XCTAssertEqual(fresh.position, 1)
    }
  }

  func testPromptSeparationAndReferenceIntegrity() throws {
    let cfg = try config(.v3)
    let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: path, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: path) }
    let metadata = path.appendingPathComponent("demo.json")
    let fields: [String: Any] = [
      "id": "demo",
      "prompt_text": "You are a helpful assistant.<|endofprompt|>Air China, 幺两。",
      "token_len": 2, "mel_len": 4,
    ]
    try JSONSerialization.data(withJSONObject: fields).write(to: metadata)
    let tok = path.appendingPathComponent("demo.tok.bin")
    try [Int32(1), 2].withUnsafeBytes { try Data($0).write(to: tok) }
    try Array(repeating: Float(1), count: 192).withUnsafeBytes {
      try Data($0).write(to: path.appendingPathComponent("demo.spk.bin"))
    }
    try Array(repeating: Float(0), count: 320).withUnsafeBytes {
      try Data($0).write(to: path.appendingPathComponent("demo.mel.bin"))
    }
    let ref = try CosyVoiceRefPack(metadata: metadata, config: cfg)
    XCTAssertThrowsError(try ref.checkTarget(" aIR—China 幺 两!", allowMatch: false))
    XCTAssertThrowsError(try ref.checkTarget("。 ", allowMatch: false))
    XCTAssertThrowsError(try ref.checkTarget("hi<|endofprompt|>", allowMatch: true))
    XCTAssertTrue(try ref.checkTarget("AIR CHINA幺两", allowMatch: true))
    XCTAssertFalse(try ref.checkTarget("AIR CHINA幺三", allowMatch: false))
    XCTAssertThrowsError(try CosyVoiceRefPack(metadata: metadata, config: config(.v2)))
    XCTAssertThrowsError(try CosyVoiceRefPack.transcript("missing marker", version: 3))
    try [Int32(1), 6561].withUnsafeBytes { try Data($0).write(to: tok) }
    XCTAssertThrowsError(try CosyVoiceRefPack(metadata: metadata, config: cfg))
    try Data([0]).write(to: tok)
    XCTAssertThrowsError(try CosyVoiceRefPack(metadata: metadata, config: cfg))
  }

  func testNoPrefillOrAudioTruncationAtCapacity() throws {
    let cfg = try config()
    let budget = try CosyVoiceTokenBudget(config: cfg, promptText: 24, promptSpeech: 147, text: 22)
    XCTAssertEqual(budget.prefill, 195)
    XCTAssertEqual(budget.maximum, 237)  // The 384-token Flow graph is the tightest limit.
    XCTAssertFalse(try budget.isStop(0, generated: 236, config: cfg))
    XCTAssertThrowsError(try budget.isStop(0, generated: 237, config: cfg))
    XCTAssertThrowsError(try budget.isStop(cfg.eosToken, generated: 43, config: cfg))
    XCTAssertTrue(try budget.isStop(cfg.eosToken, generated: 237, config: cfg))
    XCTAssertThrowsError(try budget.isStop(6564, generated: 44, config: cfg))
    XCTAssertThrowsError(
      try CosyVoiceTokenBudget(config: cfg, promptText: 480, promptSpeech: 20, text: 10))
    XCTAssertThrowsError(
      try CosyVoiceTokenBudget(config: cfg, promptText: 10, promptSpeech: 350, text: 20))
    XCTAssertThrowsError(
      try CosyVoiceTokenBudget(config: cfg, promptText: 10, promptSpeech: 50, text: 0))
    let cfg3 = try config(.v3)
    let budget3 = try CosyVoiceTokenBudget(config: cfg3, promptText: 10, promptSpeech: 60, text: 20)
    XCTAssertEqual(budget3.maximum, 256)  // The largest HiFT bucket has 512 Mel frames.
    XCTAssertTrue(try budget3.isStop(6760, generated: 45, config: cfg3))
    XCTAssertTrue(try budget3.isStop(6562, generated: 256, config: cfg3))
  }

  func testLongC2NeedsBothFlowAndHiFTCapacityAndStillRequiresAStop() throws {
    // C2 with the independent donor has 121 prompt speech tokens, 9 prompt text tokens
    // and 28 target tokens. The old 256-token cap was HiFT, then Flow would cap at 263.
    func budget(_ cfg: CosyVoiceCoreAIConfig) throws -> CosyVoiceTokenBudget {
      try CosyVoiceTokenBudget(config: cfg, promptText: 9, promptSpeech: 121, text: 28)
    }
    let flow = [256, 384, 512]
    let hift = [256, 512, 768]
    let legacy = try config()
    XCTAssertEqual(try budget(legacy).maximum, 256)
    XCTAssertEqual(try budget(config(extra: ["flow_token_buckets": flow])).maximum, 256)
    XCTAssertEqual(try budget(config(extra: ["hift_mel_buckets": hift])).maximum, 263)

    let long = try config(extra: ["flow_token_buckets": flow, "hift_mel_buckets": hift])
    try long.validate(version: .v2, flowSteps: 5, chunkTokens: 25)
    let limit = try budget(long)
    XCTAssertEqual(limit.prefill, 160)
    XCTAssertEqual(limit.maximum, 352)
    XCTAssertFalse(try limit.isStop(1, generated: 256, config: long))
    XCTAssertThrowsError(try limit.isStop(1, generated: 352, config: long))
    XCTAssertTrue(try limit.isStop(long.eosToken, generated: 352, config: long))
    XCTAssertEqual(
      try long.buckets(prompt: 121, generated: 256, decoded: 256),
      try legacy.buckets(prompt: 121, generated: 256, decoded: 256))
    XCTAssertEqual(
      try long.buckets(prompt: 121, generated: 257, decoded: 257),
      CosyVoiceBuckets(encoder: 384, estimator: 768, hift: 768))
    XCTAssertEqual(
      try long.buckets(prompt: 121, generated: 352, decoded: 352),
      CosyVoiceBuckets(encoder: 512, estimator: 1024, hift: 768))
  }

  func testExtendedHiFTSupportsShorterReferencesWithinNoiseAndKVLimits() throws {
    let cfg = try config(
      .v3,
      extra: [
        "flow_token_buckets": [256, 384, 512], "hift_mel_buckets": [256, 512, 768, 1024],
      ])
    try cfg.validate(version: .v3, flowSteps: 5, chunkTokens: 25)
    let donor = try CosyVoiceTokenBudget(
      config: cfg, promptText: 16, promptSpeech: 121, text: 28)
    XCTAssertEqual(donor.maximum, 345)
    let short = try CosyVoiceTokenBudget(
      config: cfg, promptText: 26, promptSpeech: 62, text: 28)
    XCTAssertEqual(short.maximum, 394)
    XCTAssertEqual(
      try cfg.buckets(prompt: 62, generated: 394, decoded: 394),
      CosyVoiceBuckets(encoder: 512, estimator: 1024, hift: 1024))
    let invalid = try config(.v3, extra: ["hift_mel_buckets": [1025]])
    XCTAssertThrowsError(try invalid.validate(version: .v3, flowSteps: 5, chunkTokens: 25))
  }

  func testCausalAlignmentAndSmallestFittingBuckets() throws {
    let cfg = try config(extra: [
      "flow_chunk_tokens": 25, "flow_lookahead_tokens": 3,
      "flow_token_buckets": [384, 128, 256], "hift_mel_buckets": [64, 256, 512],
    ])
    XCTAssertEqual(cfg.streamMode, "block-causal-flow-prefix-recompute")
    var schedule = try CosyVoicePrefixSchedule(config: cfg, prompt: 109, hop: 25)
    XCTAssertEqual(schedule.next, 44)  // 109 + 41 = 150 complete, plus three lookahead tokens.
    schedule.advance()
    XCTAssertEqual(schedule.next, 69)
    XCTAssertEqual(try CosyVoicePrefixSchedule(config: cfg, prompt: 109, hop: 25).next, 44)
    XCTAssertThrowsError(try CosyVoicePrefixSchedule(config: cfg, prompt: 109, hop: 20))
    let full = try config()
    XCTAssertEqual(full.streamMode, "prefix-recompute")
    XCTAssertEqual(try CosyVoicePrefixSchedule(config: full, prompt: 109, hop: 20).next, 23)
    XCTAssertEqual(
      try cfg.buckets(prompt: 100, generated: 28, decoded: 25),
      CosyVoiceBuckets(encoder: 128, estimator: 256, hift: 64))
    XCTAssertEqual(
      try cfg.buckets(prompt: 200, generated: 59, decoded: 56),
      CosyVoiceBuckets(encoder: 384, estimator: 512, hift: 256))
    XCTAssertThrowsError(try cfg.buckets(prompt: 200, generated: 185, decoded: 182))
    XCTAssertThrowsError(try cfg.buckets(prompt: 100, generated: 257, decoded: 257))
  }

  func testGrowingPolicyRequiresCosyVoice2AndOriginalInitialHop() throws {
    XCTAssertEqual(try CosyVoiceChunkPolicy("fixed", version: .v3, chunkTokens: 20), .fixed)
    XCTAssertEqual(try CosyVoiceChunkPolicy("growing", version: .v2, chunkTokens: 25), .growing)
    XCTAssertThrowsError(try CosyVoiceChunkPolicy("unknown", version: .v2, chunkTokens: 25))
    XCTAssertThrowsError(try CosyVoiceChunkPolicy("growing", version: .v3, chunkTokens: 25))
    XCTAssertThrowsError(try CosyVoiceChunkPolicy("growing", version: .v2, chunkTokens: 50))
  }

  func testGrowingPrefixesAlignOnceDoubleAndResetForEachRequest() throws {
    let global = try config()
    let causal = try config(extra: ["flow_chunk_tokens": 25, "flow_lookahead_tokens": 3])
    for cfg in [global, causal] {
      // The 121-token donor needs four extra tokens in the first prefix only.
      var growing = try CosyVoicePrefixSchedule(
        config: cfg, prompt: 121, hop: 25, policy: .growing)
      XCTAssertEqual(growing.lookahead, 3)
      for (generated, hop) in [(32, 25), (82, 50), (182, 100), (282, 100), (382, 100)] {
        XCTAssertEqual(growing.next, generated)
        XCTAssertEqual(growing.hop, hop)
        XCTAssertTrue((121 + growing.next - growing.lookahead).isMultiple(of: 25))
        growing.advance()
      }
      for (prompt, first) in [(100, 28), (101, 52), (121, 32), (124, 29)] {
        let fresh = try CosyVoicePrefixSchedule(
          config: cfg, prompt: prompt, hop: 25, policy: .growing)
        XCTAssertEqual(fresh.next, first)
      }

      var fixed = try CosyVoicePrefixSchedule(config: cfg, prompt: 121, hop: 25)
      for generated in (cfg.causal ? [32, 57, 82] : [28, 53, 78]) {
        XCTAssertEqual(fixed.next, generated)
        fixed.advance()
      }
    }
  }

  func testPrefixTailIsFlushedExactlyOnceAndStateIsLocal() throws {
    var pcm = CosyVoicePCMTail(overlap: 2)
    let first = try pcm.consume([1, 2, 3, 4], final: false)
    XCTAssertEqual(first, [1, 2])
    XCTAssertNil(pcm.overlapRMSE)
    let second = try pcm.consume([1, 2, 5, 6, 7, 8], final: false)
    XCTAssertEqual(second, [3, 6])
    XCTAssertEqual(pcm.overlapRMSE, 2)
    let last = try pcm.consume([1, 2, 5, 6, 7, 8, 9], final: true)
    XCTAssertEqual(last, [7, 8, 9])
    XCTAssertEqual(pcm.emitted, 7)
    XCTAssertEqual(pcm.peak, 9)
    var fresh = CosyVoicePCMTail(overlap: 2)
    XCTAssertEqual(try fresh.consume([1], final: true), [1])
    XCTAssertEqual(fresh.emitted, 1)
    XCTAssertNil(fresh.overlapRMSE)
  }

  func testMissingShortSilentAndNonFiniteResultsFail() throws {
    for values: [Float] in [[], [0, 0], [.nan], [.infinity]] {
      var pcm = CosyVoicePCMTail(overlap: 0)
      XCTAssertThrowsError(try pcm.consume(values, final: true))
    }
    var pending = CosyVoicePCMTail(overlap: 2)
    _ = try pending.consume([1, 2, 3, 4], final: false)
    XCTAssertThrowsError(try pending.consume([1, 2, 3], final: true))
    XCTAssertThrowsError(try CoreAICosyVoiceBackend.floats(nil, "audio", [1, 2]))
    let good = NDArray(scalars: [Float(1), 2], shape: [1, 2])
    XCTAssertEqual(try CoreAICosyVoiceBackend.floats(good, "audio", [1, 2]), [1, 2])
    XCTAssertThrowsError(try CoreAICosyVoiceBackend.floats(good, "audio", [2, 1]))
    let bad = NDArray(scalars: [Float.nan], shape: [1, 1])
    XCTAssertThrowsError(try CoreAICosyVoiceBackend.floats(bad, "audio", [1, 1]))
    let wrongType = NDArray(scalars: [Int32(1)], shape: [1, 1])
    XCTAssertThrowsError(try CoreAICosyVoiceBackend.floats(wrongType, "audio", [1, 1]))
  }
}
