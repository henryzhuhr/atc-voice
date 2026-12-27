import Foundation
import KokoroText

public typealias CoreAIKokoroPronunciation = KokoroPronunciation
public typealias CoreAIKokoroPhonetics = KokoroPhonetics
public typealias CoreAIKokoroPhonemizer = KokoroPhonemizer
public typealias CoreAIKokoroStyleRow = KokoroStyleRow

extension KokoroPhonemizer {
  public static let defaultVocabPath = ".local/coreai/kokoro_vocab.json"

  public convenience init(
    vocabPath: String = KokoroPhonemizer.defaultVocabPath,
    zhLexiconPath: String = KokoroPhonemizer.defaultZhLexicon,
    enLexiconPath: String = KokoroPhonemizer.defaultEnLexicon,
    supplementPath: String? = KokoroPhonemizer.defaultSupplement,
    pronunciation: CoreAIKokoroPronunciation = .original
  ) throws {
    try self.init(
      vocabURL: URL(fileURLWithPath: vocabPath),
      lexicons: .init(
        zh: URL(fileURLWithPath: zhLexiconPath), en: URL(fileURLWithPath: enLexiconPath),
        supplement: supplementPath.map { URL(fileURLWithPath: $0) }),
      pronunciation: pronunciation)
  }

  func validatedTokens(_ report: CoreAIKokoroPhonetics) throws -> [Int32] {
    try validatedTokens(report, invalid: CoreAIBackendError.invalidOutput)
  }

  /// Keep the original non-throwing API, but never return a partially encoded utterance.
  public func tokenize(_ text: String) -> [Int32] {
    (try? validatedTokens(analyze(text))) ?? []
  }
}
