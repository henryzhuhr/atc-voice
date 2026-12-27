import Foundation

/// Older benchmark runs used the token count as the row. Upstream Python
/// selects one row earlier. Never let an out-of-range index silently clamp.
public enum KokoroStyleRow: String, Sendable {
  case legacy, official

  public func index(for count: Int, rows: Int = 510) -> Int? {
    guard count > 0 else { return nil }
    let index = count - (self == .official ? 1 : 0)
    return index < rows ? index : nil
  }
}

/// The benchmark dictionaries include the project's existing "niner" supplement.
/// Each subsequent experiment adds just the next set of pronunciation rules.
public enum KokoroPronunciation: String, CaseIterable, Codable, Sendable {
  case original, atc, sandhi
}

public struct KokoroPhonetics: Codable, Sendable {
  public let text: String
  public let words: [String]
  public let phonemes: String
  public let unknownWords: [String]
  public let unknownPhonemes: [String]
}

public final class KokoroPhonemizer: Sendable {
  public static let defaultZhLexicon = ".local/cpu/models/kokoro-int8-multi-lang-v1_0/lexicon-zh.txt"
  public static let defaultEnLexicon = ".local/cpu/models/kokoro-int8-multi-lang-v1_0/lexicon-us-en.txt"
  public static let defaultSupplement = "tools/cpu/lexicon-supplement.txt"

  /// Supply file URLs from the host's bundle or downloaded resources.
  public struct Lexicons: Sendable {
    let zh: URL
    let en: URL
    let supplement: URL?

    public init(zh: URL, en: URL, supplement: URL? = nil) {
      self.zh = zh
      self.en = en
      self.supplement = supplement
    }

    public static var benchmark: Self {
      Self(
        zh: URL(fileURLWithPath: KokoroPhonemizer.defaultZhLexicon),
        en: URL(fileURLWithPath: KokoroPhonemizer.defaultEnLexicon),
        supplement: URL(fileURLWithPath: KokoroPhonemizer.defaultSupplement))
    }

    public static func local(_ directory: URL) -> Self {
      Self(
        zh: directory.appendingPathComponent("lexicon-zh.txt"),
        en: directory.appendingPathComponent("lexicon-us-en.txt"),
        supplement: directory.appendingPathComponent("lexicon-supplement.txt"))
    }
  }

  private let zhLexicon: [String: String]
  private let enLexicon: [String: String]
  private let maxZhLen: Int
  private let vocab: [String: Int32]
  private let pronunciation: KokoroPronunciation

  private static let punctuation: [Character: Character] = [
    "，": ",", "。": ".", "！": "!", "？": "?", "、": ",", "：": ":", "；": ";",
    "“": "\"", "”": "\"",
  ]
  private static let englishDigits = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "niner",
  ]
  private static let chineseDigits = Array("洞幺两三四五六拐八九")
  package static let numberCharacters = Set("〇零一二三四五六七八九洞幺两拐点")
  private static let tones = Set("→↗↓↘")

  public convenience init(
    vocabURL: URL, lexicons: Lexicons, pronunciation: KokoroPronunciation = .original
  ) throws {
    let data = try Data(contentsOf: vocabURL)
    try self.init(
      vocab: JSONDecoder().decode([String: Int32].self, from: data),
      lexicons: lexicons, pronunciation: pronunciation)
  }

  package init(
    vocab: [String: Int32], lexicons: Lexicons, pronunciation: KokoroPronunciation
  ) throws {
    self.vocab = vocab
    self.pronunciation = pronunciation

    func loadLexicon(_ url: URL, into dict: inout [String: String]) throws {
      let content = try String(contentsOf: url, encoding: .utf8)
      for line in content.split(whereSeparator: \.isNewline) {
        guard let space = line.firstIndex(where: \.isWhitespace) else { continue }
        let key = line[..<space].lowercased()
        let ipa = line[space...].filter { !$0.isWhitespace }
        if !key.isEmpty && !ipa.isEmpty { dict[key] = ipa }
      }
    }

    var zh: [String: String] = [:]
    var en: [String: String] = [:]
    try loadLexicon(lexicons.zh, into: &zh)
    try loadLexicon(lexicons.en, into: &en)
    if let supplement = lexicons.supplement { try loadLexicon(supplement, into: &en) }
    if pronunciation != .original {
      // Candidate word boundaries retain the source dictionary's individual readings.
      for phrase in [
        "国航", "东航", "南航", "海航", "川航", "起飞", "复飞", "进近", "海压",
        "保持", "爬升", "航向", "右转", "外等待", "地面风", "每秒",
      ] where zh[phrase] == nil {
        let readings = phrase.compactMap { zh[String($0)] }
        if readings.count == phrase.count { zh[phrase] = readings.joined() }
      }
      // Proposed US-English readings in Kokoro's phoneme alphabet, for listening tests.
      en["lufthansa"] = en["lufthansa"] ?? "lˌʊfthˈɑnzə"
      en["speedbird"] = en["speedbird"] ?? "spˈidbˌɜɹd"
    }
    self.zhLexicon = zh
    self.enLexicon = en
    self.maxZhLen = min(zh.keys.lazy.map(\.count).max() ?? 1, 8)
  }

  package static func isHan(_ ch: Character) -> Bool {
    guard let value = ch.unicodeScalars.first?.value else { return false }
    return (0x4E00...0x9FFF).contains(value) || (0x3400...0x4DBF).contains(value)
  }

  private func reading(_ ipa: String, for word: String) -> String {
    // The v1.1 lexicon already carries lexical tones (1–5) from Misaki.
    if vocab["ㄅ"] != nil { return ipa }
    guard pronunciation == .sandhi,
      !word.contains(where: Self.numberCharacters.contains)
    else { return ipa }
    // An unmarked vowel represents a neutral tone. Keep 地 in 落地 and 地面 stressed.
    if ["了", "吗", "呢", "吧", "啊", "的"].contains(word) {
      return ipa.filter { !Self.tones.contains($0) }
    }
    // Restrict third-tone changes to a lexical word. An unmarked syllable,
    // digit, space, punctuation mark or new word cannot start a tone chain.
    var phones = Array(ipa)
    let accents = phones.indices.filter { Self.tones.contains(phones[$0]) }
    guard accents.count == word.count, accents.count > 1 else { return ipa }
    for (a, b) in zip(accents, accents.dropFirst()) where phones[a] == "↓" && phones[b] == "↓" {
      phones[a] = "↗"
    }
    return String(phones)
  }

  public func analyze(_ text: String, language: String? = nil) -> KokoroPhonetics {
    let chars = Array(text)
    let chineseNumbers = language.map { $0 == "zh-CN" } ?? chars.contains(where: Self.isHan)
    var words: [String] = []
    var readings: [String] = []
    var unknown: [String] = []

    func add(_ source: String, _ ipa: String?) {
      words.append(source)
      if let ipa { readings.append(ipa) } else { unknown.append(source) }
    }

    var i = 0
    while i < chars.count {
      let ch = chars[i]
      if ch.isWhitespace {
        i += 1
        continue
      }
      if ch.isASCII, let digit = ch.wholeNumberValue {
        let ipa =
          chineseNumbers
          ? zhLexicon[String(Self.chineseDigits[digit])] : enLexicon[Self.englishDigits[digit]]
        add(String(ch), ipa)
      } else if ch == ".", i > 0, i + 1 < chars.count, chars[i - 1].isNumber,
        chars[i + 1].isNumber
      {
        add(".", chineseNumbers ? zhLexicon["点"] : enLexicon["decimal"])
      } else if let mapped = Self.punctuation[ch] {
        add(String(ch), String(mapped))
      } else if ",.!?:;\"()—…".contains(ch) {
        add(String(ch), String(ch))
      } else if Self.isHan(ch) {
        var end = i + 1
        if pronunciation == .original || !Self.numberCharacters.contains(ch) {
          while end < min(i + maxZhLen, chars.count), Self.isHan(chars[end]),
            pronunciation == .original || !Self.numberCharacters.contains(chars[end])
          {
            end += 1
          }
        }
        while end > i + 1 && zhLexicon[String(chars[i..<end])] == nil { end -= 1 }
        let word = String(chars[i..<end])
        add(word, zhLexicon[word].map { reading($0, for: word) })
        i = end
        continue
      } else if ch.isASCII && ch.isLetter {
        var end = i + 1
        while end < chars.count, chars[end].isASCII,
          chars[end].isLetter || chars[end] == "'" || chars[end] == "-"
        {
          end += 1
        }
        let word = String(chars[i..<end])
        add(word, enLexicon[word.lowercased()])
        i = end
        continue
      } else {
        add(String(ch), nil)
      }
      i += 1
    }
    var phonemes = readings.joined(separator: " ")
    if vocab["ㄅ"] != nil && chineseNumbers {
      // v1.1-zh uses slashes between lexical units and spaces after punctuation.
      var result = ""
      let punctuation = Set(",.!?:;\"()—…")
      for item in readings {
        if let previous = result.last, let first = item.first, !punctuation.contains(first) {
          result += punctuation.contains(previous) ? " " : "/"
        }
        result += item
      }
      phonemes = result
    }
    let missing = phonemes.unicodeScalars.map(String.init).filter { vocab[$0] == nil }
    return KokoroPhonetics(
      text: text, words: words, phonemes: phonemes, unknownWords: unknown,
      unknownPhonemes: missing)
  }

  /// Use analyze to inspect a failed lookup. Do not present partial IPA as a whole phrase.
  public func phonemize(_ text: String) -> String {
    let report = analyze(text)
    guard report.unknownWords.isEmpty, report.unknownPhonemes.isEmpty else { return "" }
    return report.phonemes
  }

  package func validatedTokens(
    _ report: KokoroPhonetics, invalid: (String) -> any Error
  ) throws -> [Int32] {
    guard report.unknownWords.isEmpty, report.unknownPhonemes.isEmpty else {
      throw invalid(
        "Kokoro unknown words \(report.unknownWords), unknown phonemes \(report.unknownPhonemes)")
    }
    guard report.words.contains(where: { $0.contains(where: { $0.isLetter || $0.isNumber }) })
    else {
      throw invalid("Kokoro input contains no speakable text")
    }
    return try report.phonemes.unicodeScalars.map { scalar in
      guard let id = vocab[String(scalar)] else {
        throw invalid("Unknown Kokoro phoneme '\(scalar)'")
      }
      return id
    }
  }
}
