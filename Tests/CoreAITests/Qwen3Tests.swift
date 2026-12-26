import Foundation
import XCTest

@testable import BackendCoreAI

final class Qwen3Tests: XCTestCase {
  private func config(version: Int? = 3, buckets: [Int]? = nil) throws -> CoreAIQwen3Config {
    let json = """
      {
        \(version.map { "\"export_version\": \($0)," } ?? "")
        \(buckets.map { "\"decoder_buckets\": \($0)," } ?? "")
        "im_start_token_id": 151644, "im_end_token_id": 151645,
        "tts_bos_token_id": 151672, "tts_eos_token_id": 151673, "tts_pad_token_id": 151671,
        "codec_bos_id": 2149, "codec_eos_token_id": 2150, "codec_pad_id": 2148,
        "codec_think_id": 2154, "codec_nothink_id": 2155,
        "codec_think_bos_id": 2156, "codec_think_eos_id": 2157,
        "vocab_size": 3072, "cp_vocab_size": 2048,
        "spk_id": {"vivian": 3065, "eric": 2875},
        "codec_language_id": {"chinese": 2055, "english": 2050, "sichuan_dialect": 2062},
        "spk_is_dialect": {"vivian": false, "eric": "sichuan_dialect"}
      }
      """
    return try JSONDecoder().decode(CoreAIQwen3Config.self, from: Data(json.utf8))
  }

  func testLegacyGraphAndUnknownPresetCannotRun() throws {
    let old = try config(version: nil)
    XCTAssertThrowsError(try old.validate()) { error in
      XCTAssertTrue(String(describing: error).contains("--attention-only"))
    }
    XCTAssertThrowsError(try config(version: 2).validate())
    let cfg = try config()
    XCTAssertNoThrow(try cfg.validate())
    XCTAssertThrowsError(try cfg.speakerID("missing"))
    XCTAssertThrowsError(try cfg.languageID("xx", speaker: "Vivian"))
    XCTAssertEqual(try cfg.speakerID("VIVIAN"), 3065)
    XCTAssertEqual(try cfg.languageID("zh-CN", speaker: "Vivian"), 2055)
    XCTAssertEqual(try cfg.languageID("en-US", speaker: "Vivian"), 2050)
    XCTAssertEqual(try cfg.languageID("zh", speaker: "Eric"), 2062)
    XCTAssertNil(try cfg.languageID("auto", speaker: "Vivian"))
  }

  func testCustomVoicePromptAlignsTextAndCodecChannels() throws {
    let cfg = try config()
    let role: [Int32] = [151644, 77091, 198]
    let pairs = try cfg.prompt(
      role: role, text: [28404, 99440], speakerID: 3065, languageID: 2055)
    XCTAssertEqual(
      pairs.map(\.text),
      role + Array(repeating: 151671, count: 5) + [151672, 28404, 99440, 151673, 151671])
    XCTAssertEqual(
      pairs.map(\.codec),
      [nil, nil, nil, 2154, 2156, 2055, 2157, 3065, 2148, 2148, 2148, 2148, 2149])
    let auto = try cfg.prompt(role: role, text: [1773], speakerID: 3065, languageID: nil)
    XCTAssertEqual(auto.compactMap(\.codec), [2155, 2156, 2157, 3065, 2148, 2148, 2148, 2149])
    XCTAssertThrowsError(try cfg.prompt(role: [], text: [42], speakerID: 3065, languageID: nil))
    XCTAssertThrowsError(try cfg.prompt(role: role, text: [], speakerID: 3065, languageID: nil))
    XCTAssertThrowsError(
      try cfg.prompt(role: role, text: [151645], speakerID: 3065, languageID: nil))
  }

  func testGreedyMasksControlTokensAndPenalizesSeenSpeechOnly() throws {
    let sampling = try Qwen3Decoding(temperature: 0, topK: 50, repetitionPenalty: 2, maxTokens: 128)
    var random = Qwen3SeededRNG(seed: 42)
    func token(_ logits: [Float], seen: Set<Int> = []) throws -> Int32 {
      try sampling.sample(logits: logits, codecCount: 2, eos: 3, seen: seen, rng: &random)
    }
    XCTAssertEqual(try token([8, 6, 99, 5]), 0)
    XCTAssertEqual(try token([8, 6, 99, 5], seen: [0]), 1)
    XCTAssertEqual(try token([-2, -3, 99, -4], seen: [0]), 1)
    XCTAssertEqual(try token([8, 6, 99, 9]), 3)
    XCTAssertEqual(try token([8, 8, 99, 8]), 0)
    XCTAssertThrowsError(try token([.nan, 0, 0, 1]))
    XCTAssertThrowsError(
      try Qwen3Decoding(temperature: -1, topK: 1, repetitionPenalty: 1, maxTokens: 1))
    XCTAssertThrowsError(
      try Qwen3Decoding(temperature: 0, topK: 1, repetitionPenalty: 0, maxTokens: 1))
    XCTAssertThrowsError(
      try Qwen3Decoding(temperature: 0, topK: 1, repetitionPenalty: 1, maxTokens: 129))
  }

  func testResidualOverflowSignaturesAreRejected() throws {
    func validate(_ codes: [Int32]) throws {
      try Qwen3Decoding.validateResidual(codes, primary: 1995, frame: 0, vocab: 2048)
    }
    XCTAssertThrowsError(try validate(Array(repeating: -1, count: 15)))
    XCTAssertThrowsError(try validate(Array(repeating: 0, count: 15)))
    XCTAssertThrowsError(try validate(Array(repeating: 2048, count: 15)))
    XCTAssertThrowsError(try validate(Array(repeating: 3, count: 14)))
    XCTAssertNoThrow(try validate([0] + Array(repeating: 2047, count: 14)))
  }

  func testSeededTopKCanStillReachEOS() throws {
    let sampling = try Qwen3Decoding(temperature: 1, topK: 1, repetitionPenalty: 1, maxTokens: 128)
    func picks(seed: UInt64) throws -> [Int32] {
      var rng = Qwen3SeededRNG(seed: seed)
      return try (0..<64).map { _ in
        try sampling.sample(logits: [2, 1, 99, 1.9], codecCount: 2, eos: 3, seen: [], rng: &rng)
      }
    }
    let codes = try picks(seed: 0)
    XCTAssertEqual(Set(codes), [0, 3])
    XCTAssertEqual(codes, try picks(seed: 0))
    XCTAssertNotEqual(codes, try picks(seed: 1))
  }

  func testEOSAfterLastAllowedFrameAndKVBoundary() throws {
    let sampling = try Qwen3Decoding(temperature: 0, topK: 0, repetitionPenalty: 1, maxTokens: 128)
    let frames = Array(repeating: [Int32](repeating: 1, count: 16), count: 128)
    func stop(next: Int32, count: Int, prompt: Int) throws -> Bool {
      try sampling.shouldStop(
        next: next, eos: 2150, frames: Array(frames.prefix(count)), promptCount: prompt,
        capacity: 256)
    }
    XCTAssertFalse(try stop(next: 1, count: 127, prompt: 25))
    XCTAssertTrue(try stop(next: 2150, count: 128, prompt: 25))
    XCTAssertThrowsError(try stop(next: 1, count: 128, prompt: 25))
    XCTAssertTrue(try stop(next: 2150, count: 6, prompt: 250))
    XCTAssertThrowsError(try stop(next: 1, count: 6, prompt: 250))
  }

  func testDecoderPreservesLastFrameInEveryBucket() throws {
    let frame = (1...16).map(Int32.init)
    let sampling = try Qwen3Decoding(
      temperature: 0, topK: 0, repetitionPenalty: 1, maxTokens: 192,
      decoderBuckets: Qwen3Decoding.longBuckets)
    for (count, expected) in [
      (1, 32), (32, 32), (33, 64), (64, 64), (65, 128), (128, 128), (129, 192), (192, 192),
    ] {
      var frames = Array(repeating: [Int32](repeating: 0, count: 16), count: count)
      frames[count - 1] = frame
      let (codes, bucket) = try sampling.decoderInput(frames)
      XCTAssertEqual(bucket, expected)
      XCTAssertEqual(codes.count, 16 * bucket)
      XCTAssertEqual(codes.filter { $0 != 0 }.count, 16)
      for i in frame.indices { XCTAssertEqual(codes[i * bucket + count - 1], frame[i]) }
    }
    XCTAssertThrowsError(try sampling.decoderInput([]))
    XCTAssertThrowsError(try sampling.decoderInput([[1, 2, 3]]))
    XCTAssertThrowsError(try sampling.decoderInput(Array(repeating: frame, count: 193)))
  }

  func testLongDecoderIsOptInAndHonorsRemainingKV() throws {
    func decoding(_ cfg: CoreAIQwen3Config, maxTokens: Int) throws -> Qwen3Decoding {
      try Qwen3Decoding(
        temperature: 0, topK: 0, repetitionPenalty: 1, maxTokens: maxTokens,
        decoderBuckets: cfg.decoderBuckets ?? Qwen3Decoding.standardBuckets)
    }
    let old = try config()
    XCTAssertNil(old.decoderBuckets)
    XCTAssertThrowsError(try decoding(old, maxTokens: 192))
    let legacy = try decoding(old, maxTokens: 128)
    let frame = [Int32](repeating: 1, count: 16)
    XCTAssertThrowsError(try legacy.decoderInput(Array(repeating: frame, count: 129)))
    XCTAssertThrowsError(try decoding(config(buckets: [32, 64, 192]), maxTokens: 128))
    let long = try config(buckets: [32, 64, 128, 192])
    XCTAssertThrowsError(try decoding(long, maxTokens: 193))
    let sampling = try decoding(long, maxTokens: 192)
    XCTAssertEqual(try sampling.frameLimit(promptCount: 39, capacity: 256), 192)
    XCTAssertEqual(try sampling.frameLimit(promptCount: 64, capacity: 256), 192)
    XCTAssertEqual(try sampling.frameLimit(promptCount: 65, capacity: 256), 191)
    XCTAssertEqual(try sampling.frameLimit(promptCount: 255, capacity: 256), 1)
    XCTAssertThrowsError(try sampling.frameLimit(promptCount: 256, capacity: 256))
    for (prompt, count) in [(39, 192), (64, 192), (65, 191)] {
      let frames = Array(repeating: frame, count: count)
      XCTAssertTrue(
        try sampling.shouldStop(
          next: 2150, eos: 2150, frames: frames, promptCount: prompt, capacity: 256))
      XCTAssertThrowsError(
        try sampling.shouldStop(
          next: 178, eos: 2150, frames: frames, promptCount: prompt, capacity: 256))
    }
  }

  func testRealTokenizerMatchesLocalMLXChatMLAndATC() throws {
    let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
      .deletingLastPathComponent().deletingLastPathComponent()
    let dir = root.appendingPathComponent(".local/coreai/qwen3-v3-mixed/qwen3_tokenizer")
    try XCTSkipUnless(
      FileManager.default.fileExists(atPath: dir.path), "Requires local Qwen3 tokenizer")
    let tokenizer = try CoreAIQwen3Tokenizer(tokenizerDir: dir.path, includeEndOfPrompt: false)
    // Independent IDs from the local MLX 0.6B CustomVoice tokenizer.json.
    XCTAssertEqual(tokenizer.encode("<|im_start|>assistant\n"), [151644, 77091, 198])
    XCTAssertEqual(
      tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"), [151645, 198, 151644, 77091, 198])
    XCTAssertEqual(
      tokenizer.encode("国航幺两三四，跑道洞九左，可以起飞。"),
      [
        28404, 99440, 119538, 77540, 110621, 3837, 115280, 100743, 99609, 77559, 3837, 73670,
        114929, 1773,
      ])
    XCTAssertEqual(
      tokenizer.encode(
        "Air China One Two Three Four, Runway Zero Niner Left, cleared for takeoff."),
      [
        25693, 5616, 3776, 9043, 14513, 13322, 11, 6452, 3117, 18306, 451, 10453, 13727, 11, 22949,
        369, 1896, 1847, 13,
      ])
    XCTAssertEqual(tokenizer.encode("A09L 118.10"), [32, 15, 24, 43, 220, 16, 16, 23, 13, 16, 15])
    XCTAssertEqual(tokenizer.encode("<|endofprompt|>"), [27, 91, 408, 1055, 40581, 91, 29])
    let cosy = try CoreAIQwen3Tokenizer(tokenizerDir: dir.path)
    XCTAssertEqual(cosy.encode("<|endofprompt|>"), [151646])
  }
}
