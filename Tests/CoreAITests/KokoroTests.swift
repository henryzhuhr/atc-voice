import Foundation
import XCTest

@testable import BackendCoreAI

final class KokoroTests: XCTestCase {
  func testKokoroRowUsesUnpaddedScalarCountAndNeverClamps() {
    XCTAssertNil(CoreAIKokoroStyleRow.official.index(for: 0))
    XCTAssertEqual(CoreAIKokoroStyleRow.official.index(for: 1), 0)
    XCTAssertEqual(CoreAIKokoroStyleRow.legacy.index(for: 1), 1)
    XCTAssertEqual(CoreAIKokoroStyleRow.official.index(for: 510), 509)
    XCTAssertNil(CoreAIKokoroStyleRow.legacy.index(for: 510))
    XCTAssertNil(CoreAIKokoroStyleRow.official.index(for: 511))
  }

  func testKokoroMandarinVersionPreservesTonesAndUsesWordBoundaries() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let vocab = root.appendingPathComponent("vocab.json")
    let symbols = Array("ㄅㄉ中4要1ㄎㄜ2ㄧ3/, .a").map(String.init)
    let ids = Dictionary(uniqueKeysWithValues: symbols.enumerated().map { ($1, $0 + 1) })
    try JSONEncoder().encode(ids).write(to: vocab)
    for (file, data) in [
      ("lexicon-zh.txt", "洞 ㄉ中4\n幺 要1\n可以 ㄎㄜ2ㄧ3\n坏 x"),
      ("lexicon-us-en.txt", "one a"), ("lexicon-supplement.txt", "zero a"),
    ] {
      try data.write(to: root.appendingPathComponent(file), atomically: true, encoding: .utf8)
    }
    let g2p = try CoreAIKokoroPhonemizer(
      vocabURL: vocab, lexicons: .local(root), pronunciation: .sandhi)
    XCTAssertEqual(g2p.phonemize("洞幺，可以。"), "ㄉ中4/要1, ㄎㄜ2ㄧ3.")
    XCTAssertEqual(g2p.phonemize("Zero One."), "a a .")
    XCTAssertEqual(g2p.tokenize("洞幺").count, 6)
    XCTAssertTrue(g2p.tokenize("洞坏").isEmpty)
    XCTAssertTrue(g2p.tokenize("洞错").isEmpty)
  }

  // A miniature local dictionary is sufficient to exercise the actual file parser.
  // No model, SDK runtime session, network access or downloaded lexicons are needed.
  private func makePhonemizer(
    _ mode: CoreAIKokoroPronunciation = .original
  ) throws -> CoreAIKokoroPhonemizer {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let zh = """
      国 k w o ↗
      航 x a ↗ ŋ
      可以 k ʰ ɤ ↓ i ↓
      起 ʨ ʰ i ↓
      飞 f e i →
      进 ʨ i ↘ n
      近 ʨ i ↘ n
      外 w a i ↘
      等 t ə ↓ ŋ
      待 t a i ↘
      洞 t ʊ ↘ ŋ
      幺 j a u →
      八 p a →
      点 t j ɛ ↓ n
      两 l j a ↓ ŋ
      拐 k w a i ↓
      九 ʨ j o u ↓
      左 ʦ w o ↓
      左转 ʦ w o ↓ ꭧ w a ↓ n
      九左 ʦ w o ↓
      吗 m a ↗
      落地 l w o ↘ t i ↘
      """
    let en = """
      air ˈ ɛ ɹ
      zero z ˈ ɪ ɹ O
      one w ˈ ʌ n
      six s ˈ ɪ k s
      nine n ˈ a I n
      contact k ɑ n t a k t
      tower t ˈ a ʌ ɹ
      eight ˈ A t
      decimal d ˈ ɛ s ə m ə l
      bad ɘ
      """
    let alphabet = Set(
      " ,.!?→↗↓↘ˈˌkwoxaŋʰɤiʨfentʊjuʦꭧəpɹɪOIʌAmldzsɑbhɜɛ".unicodeScalars.map(String.init))
    let vocab = Dictionary(
      uniqueKeysWithValues: alphabet.sorted().enumerated().map { ($1, $0 + 1) })
    let vocabURL = root.appendingPathComponent("vocab.json")
    try JSONEncoder().encode(vocab).write(to: vocabURL)
    func write(_ file: String, _ text: String) throws -> String {
      let url = root.appendingPathComponent(file)
      try text.write(to: url, atomically: true, encoding: .utf8)
      return url.path
    }
    return try CoreAIKokoroPhonemizer(
      vocabPath: vocabURL.path, zhLexiconPath: write("zh", zh), enLexiconPath: write("en", en),
      supplementPath: write("supplement", "niner n ˈ I n ə ɹ"), pronunciation: mode)
  }

  func testHostResourceURLsUseOnlyTheSuppliedLexiconsAndVocab() throws {
    let root = FileManager.default.temporaryDirectory
      .appendingPathComponent("词典 #\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let vocab = root.appendingPathComponent("tokens.json")
    let zh = root.appendingPathComponent("zh")
    let en = root.appendingPathComponent("en")
    let supplement = root.appendingPathComponent("extra")
    try JSONEncoder().encode(["k": 17, " ": 3, "a": 4, "n": 9]).write(to: vocab)
    try "国 k".write(to: zh, atomically: true, encoding: .utf8)
    try "air a".write(to: en, atomically: true, encoding: .utf8)
    try "niner n".write(to: supplement, atomically: true, encoding: .utf8)

    let base = try CoreAIKokoroPhonemizer(vocabURL: vocab, lexicons: .init(zh: zh, en: en))
    XCTAssertEqual(base.tokenize("国 Air"), [17, 3, 4])
    XCTAssertEqual(base.analyze("Air 9").unknownWords, ["9"])
    let supplemented = try CoreAIKokoroPhonemizer(
      vocabURL: vocab, lexicons: .init(zh: zh, en: en, supplement: supplement))
    XCTAssertEqual(supplemented.tokenize("Air 9"), [4, 3, 9])
  }

  func testATCAndSandhiAreIndependentOfOriginalLexicon() throws {
    let text = "国航，可以起飞，进近，外等待。"
    let original = try makePhonemizer()
    let atc = try makePhonemizer(.atc)
    let sandhi = try makePhonemizer(.sandhi)
    XCTAssertEqual(
      original.analyze("国航，可以起飞。").words, ["国", "航", "，", "可以", "起", "飞", "。"])
    XCTAssertEqual(
      atc.analyze(text).words, ["国航", "，", "可以", "起飞", "，", "进近", "，", "外等待", "。"])
    XCTAssertEqual(atc.phonemize("可以起飞"), "kʰɤ↓i↓ ʨʰi↓fei→")
    XCTAssertEqual(sandhi.phonemize("可以起飞"), "kʰɤ↗i↓ ʨʰi↓fei→")
    XCTAssertEqual(sandhi.phonemize("左转，落地吗？"), "ʦwo↗ꭧwa↓n , lwo↘ti↘ ma ?")
    XCTAssertEqual(sandhi.phonemize("洞九左，两拐。"), "tʊ↘ŋ ʨjou↓ ʦwo↓ , lja↓ŋ kwai↓ .")
    XCTAssertEqual(sandhi.phonemize("左，左。"), "ʦwo↓ , ʦwo↓ .")
    XCTAssertFalse(sandhi.tokenize(text).isEmpty)
  }

  func testUnknownWordOrMissingPhonemeRejectsEntireInput() throws {
    let original = try makePhonemizer()
    let report = original.analyze("Air国航 Lufthansa Speedbird 未 bad.")
    XCTAssertEqual(report.unknownWords, ["Lufthansa", "Speedbird", "未"])
    XCTAssertEqual(report.unknownPhonemes, ["ɘ"])
    XCTAssertThrowsError(try original.validatedTokens(report))
    XCTAssertTrue(original.tokenize("Air bad.").isEmpty)
    XCTAssertTrue(original.phonemize("Air 未.").isEmpty)
    XCTAssertTrue(original.tokenize("Air 未.").isEmpty)
    XCTAssertTrue(original.tokenize("，。").isEmpty)

    let atc = try makePhonemizer(.atc)
    let complete = atc.analyze("Air国航 Lufthansa SPEEDBIRD.")
    XCTAssertEqual(complete.words, ["Air", "国航", "Lufthansa", "SPEEDBIRD", "."])
    XCTAssertEqual(complete.unknownWords, [])
    XCTAssertEqual(complete.unknownPhonemes, [])
    XCTAssertEqual(try atc.validatedTokens(complete).count, complete.phonemes.unicodeScalars.count)
    let demo = atc.analyze("Speedbird 169, contact Tower 118.1.")
    XCTAssertFalse(try atc.validatedTokens(demo).isEmpty)
  }

  func testFrequenciesRetainDecimalAndLeadingZero() throws {
    let g2p = try makePhonemizer(.sandhi)
    XCTAssertEqual(g2p.phonemize("Air 0118.1."), "ˈɛɹ zˈɪɹO wˈʌn wˈʌn ˈAt dˈɛsəməl wˈʌn .")
    XCTAssertEqual(g2p.phonemize("国航118.1。"), "kwo↗xa↗ŋ jau→ jau→ pa→ tjɛ↓n jau→ .")
    XCTAssertEqual(
      g2p.analyze("118.1。", language: "zh-CN").phonemes, "jau→ jau→ pa→ tjɛ↓n jau→ .")
    XCTAssertFalse(g2p.tokenize("Air 0118.1.").isEmpty)
  }

  func testWholeAndPunctuationModesRemainSeparate() {
    let text = "国航幺两三四，跑道洞九左，可以起飞。"
    XCTAssertEqual(
      CoreAIKokoroClauseSplitter.split(text, maxUnits: 1, segmentation: .whole),
      [CoreAIKokoroClause(text: text)])
    let clauses = CoreAIKokoroClauseSplitter.split(text, segmentation: .clauses)
    XCTAssertEqual(clauses.map(\.text), ["国航幺两三四，", "跑道洞九左，", "可以起飞。"])
    XCTAssertEqual(clauses.map(\.pauseMs), [80, 80, 0])
    XCTAssertEqual(
      CoreAIKokoroClauseSplitter.split(
        "Air China, contact Tower 118.1. Hold short.", segmentation: .clauses
      ).map(\.text),
      ["Air China,", "contact Tower 118.1.", "Hold short."])
  }

  func testBucketOverflowNeverDropsTokensOrFrames() throws {
    XCTAssertEqual(try KokoroBucketError.encoderBucket(for: 62), 64)
    XCTAssertEqual(try KokoroBucketError.encoderBucket(for: 63), 128)
    XCTAssertEqual(try KokoroBucketError.encoderBucket(for: 254), 256)
    XCTAssertThrowsError(try KokoroBucketError.encoderBucket(for: 255))
    XCTAssertEqual(try KokoroBucketError.decoderBucket(for: 128), 128)
    XCTAssertEqual(try KokoroBucketError.decoderBucket(for: 129), 256)
    XCTAssertEqual(try KokoroBucketError.decoderBucket(for: 384), 384)
    XCTAssertThrowsError(try KokoroBucketError.decoderBucket(for: 385))

    let clause = CoreAIKokoroClause(
      text: String(repeating: "进近", count: 80) + "幺两四点五。", pauseMs: 180)
    let parts = CoreAIKokoroClauseSplitter.subdivide(clause)
    XCTAssertGreaterThan(parts.count, 1)
    XCTAssertEqual(parts.map(\.text).joined(), clause.text)
    XCTAssertEqual(parts.last?.pauseMs, 180)
    XCTAssertTrue(parts.last?.text.hasSuffix("幺两四点五。") == true)
    let digits = "One One Eight Decimal One"
    XCTAssertTrue(CoreAIKokoroClauseSplitter.subdivide(.init(text: digits)).isEmpty)
    let sentence = "Tower \(digits), hold short."
    let forced = CoreAIKokoroClauseSplitter.split(sentence, maxUnits: 1)
    XCTAssertTrue(forced.contains(where: { $0.text.contains(digits) }))
    let runway = CoreAIKokoroClauseSplitter.split("Runway Zero Niner Left.", maxUnits: 1)
    XCTAssertEqual(runway.map(\.text), ["Runway", "Zero Niner Left."])
  }

  func testDecoderDiscoversOnlyValidBucketsAndKeepsExistingCoverage() throws {
    let original = ["dec_384", "dec_128", "dec_256"]
    let extras = ["enc_160", "dec_176_extra", "dec_0144", "dec_0", "dec_512"]
    XCTAssertEqual(try KokoroBucketError.decoderBuckets(in: original + extras), [128, 256, 384])
    XCTAssertThrowsError(try KokoroBucketError.decoderBuckets(in: ["dec_128", "dec_256"]))

    let compact = try KokoroBucketError.decoderBuckets(
      in: original + ["dec_224", "dec_176", "dec_160", "dec_192", "dec_144"])
    XCTAssertEqual(compact, [128, 144, 160, 176, 192, 224, 256, 384])
    for frames in 1...384 {
      let bucket = try KokoroBucketError.decoderBucket(for: frames, available: compact)
      XCTAssertGreaterThanOrEqual(bucket, frames)
      XCTAssertFalse(compact.contains { $0 >= frames && $0 < bucket })
    }
    XCTAssertThrowsError(try KokoroBucketError.decoderBucket(for: 385, available: compact))
    XCTAssertThrowsError(try KokoroBucketError.decoderBucket(for: 0, available: compact))
    XCTAssertEqual(
      try KokoroBucketError.decoderBucket(for: 176, available: [176, 192, 224], padding: 8),
      192)
    XCTAssertThrowsError(try KokoroBucketError.decoderBucket(for: 380, padding: 8))
    XCTAssertThrowsError(try KokoroBucketError.decoderBucket(for: 1, padding: -1))
    XCTAssertThrowsError(try KokoroBucketError.decoderBucket(for: .max, padding: 1))
    let observed = [131, 176, 109, 166, 204, 161]
    XCTAssertEqual(
      try observed.map { try KokoroBucketError.decoderBucket(for: $0, available: compact) },
      [144, 176, 128, 176, 224, 176])
  }

  func testExplicitVoiceOverridesBothLanguageDefaults() {
    for language in ["zh-CN", "en-US"] {
      XCTAssertEqual(
        CoreAIKokoroBackend.selectVoice("zf_xiaobei", language: language), "zf_xiaobei")
      XCTAssertEqual(
        CoreAIKokoroBackend.selectVoice("am_michael", language: language), "am_michael")
    }
    XCTAssertEqual(CoreAIKokoroBackend.selectVoice(nil, language: "zh-CN"), "zm_yunxi")
    XCTAssertEqual(CoreAIKokoroBackend.selectVoice(nil, language: "en-US"), "am_michael")
  }

  func testSilenceTrimKeepsSpeechAndAddsRequestedPause() {
    let silence = [Float](repeating: 0, count: 100)
    let speech = [Float](repeating: 0.5, count: 100)
    let trimmed = CoreAIKokoroBackend.trimAndPadClause(
      silence + speech + silence, sampleRate: 1000, leadInMs: 20, targetTrailMs: 60)
    XCTAssertEqual(trimmed, Array(silence.prefix(20)) + speech + Array(silence.prefix(60)))
    XCTAssertEqual(
      CoreAIKokoroBackend.trimAndPadClause(
        silence, sampleRate: 1000, leadInMs: 20, targetTrailMs: 60), silence)
  }

  func testSilenceTrimPreservesWeakFinalFricativeWithoutFollowingIsolatedNoise() {
    let silence = [Float](repeating: 0, count: 200)
    let speech = [Float](repeating: 0.5, count: 100)
    let weak = (0..<90).map { $0.isMultiple(of: 2) ? Float(0.002) : -0.002 }
    let trimmed = CoreAIKokoroBackend.trimAndPadClause(
      silence + speech + weak + silence, sampleRate: 1000, leadInMs: 20, targetTrailMs: 60)
    XCTAssertEqual(trimmed, Array(silence.prefix(20)) + speech + weak + Array(silence.prefix(60)))

    var click = silence
    click[22] = 0.007
    let quiet = CoreAIKokoroBackend.trimAndPadClause(
      silence + speech + click, sampleRate: 1000, leadInMs: 20, targetTrailMs: 60)
    XCTAssertEqual(quiet, Array(silence.prefix(20)) + speech + Array(silence.prefix(60)))
  }
}
