import Foundation

/// Zero-dependency GPT-2 byte-level BPE tokenizer for Qwen3-TTS.
public final class CoreAIQwen3Tokenizer: @unchecked Sendable {
  private let vocab: [String: Int32]
  private let bpeRanks: [String: Int]
  private let byteEncoder: [UInt8: Character]
  private let specialTokens: [String: Int32]
  private let regex: NSRegularExpression

  /// CosyVoice reserves 151646 for endofprompt. In the Qwen3 checkpoint that ID
  /// belongs to object_ref_start and endofprompt must remain ordinary text.
  public init(
    tokenizerDir: String = ".local/coreai/qwen3_tokenizer", includeEndOfPrompt: Bool = true
  ) throws {
    var special: [String: Int32] = [
      "<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645,
    ]
    if includeEndOfPrompt { special["<|endofprompt|>"] = 151646 }
    self.specialTokens = special
    let digits = includeEndOfPrompt ? #"\p{N}"# : #"\p{N}{1,3}"#
    self.regex = try NSRegularExpression(
      pattern:
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\#(digits)| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    )
    let vocabURL = URL(fileURLWithPath: "\(tokenizerDir)/vocab.json")
    let mergesURL = URL(fileURLWithPath: "\(tokenizerDir)/merges.txt")

    let vocabData = try Data(contentsOf: vocabURL)
    self.vocab = try JSONDecoder().decode([String: Int32].self, from: vocabData)

    let mergesText = try String(contentsOf: mergesURL, encoding: .utf8)
    var ranks: [String: Int] = [:]
    var rank = 0
    for line in mergesText.split(separator: "\n", omittingEmptySubsequences: true) {
      if line.hasPrefix("#") { continue }
      ranks[String(line)] = rank
      rank += 1
    }
    self.bpeRanks = ranks

    // Standard GPT-2 bytes_to_unicode mapping
    var bs: [UInt8] = Array(33...126) + Array(161...172) + Array(174...255)
    var cs = bs.map { Int($0) }
    var n = 0
    for b in 0...255 {
      let byte = UInt8(b)
      if !bs.contains(byte) {
        bs.append(byte)
        cs.append(256 + n)
        n += 1
      }
    }
    var enc: [UInt8: Character] = [:]
    for (b, c) in zip(bs, cs) {
      if let scalar = UnicodeScalar(c) {
        enc[b] = Character(scalar)
      }
    }
    let vocabulary = self.vocab
    guard enc.values.allSatisfy({ vocabulary[String($0)] != nil }) else {
      throw CoreAIBackendError.invalidOutput("Incomplete byte alphabet in \(vocabURL.path)")
    }
    self.byteEncoder = enc
  }

  public func encode(_ text: String) -> [Int32] {
    var result: [Int32] = []
    var remaining = text[...]
    while !remaining.isEmpty {
      var earliestRange: Range<Substring.Index>? = nil
      var earliestId: Int32 = 0
      for (tok, tid) in specialTokens {
        if let r = remaining.range(of: tok) {
          if earliestRange == nil || r.lowerBound < earliestRange!.lowerBound {
            earliestRange = r
            earliestId = tid
          }
        }
      }
      if let r = earliestRange {
        if r.lowerBound > remaining.startIndex {
          encodePlain(String(remaining[..<r.lowerBound]), into: &result)
        }
        result.append(earliestId)
        remaining = remaining[r.upperBound...]
      } else {
        encodePlain(String(remaining), into: &result)
        break
      }
    }
    return result
  }

  private func encodePlain(_ text: String, into out: inout [Int32]) {
    let ns = text as NSString
    let matches = regex.matches(in: text, range: NSRange(location: 0, length: ns.length))
    for m in matches {
      let piece = ns.substring(with: m.range)
      var encoded = ""
      encoded.reserveCapacity(piece.utf8.count)
      for b in piece.utf8 {
        if let ch = byteEncoder[b] { encoded.append(ch) }
      }
      for bpeTok in bpe(encoded) {
        if let id = vocab[bpeTok] {
          out.append(id)
        } else {
          // Preserve all source bytes even for a merge missing from the vocabulary.
          out.append(contentsOf: bpeTok.compactMap { vocab[String($0)] })
        }
      }
    }
  }

  private func bpe(_ token: String) -> [String] {
    var word = token.map { String($0) }
    if word.count <= 1 { return word }

    while true {
      var bestPair: (String, String)? = nil
      var bestRank = Int.max
      for i in 0..<(word.count - 1) {
        let key = "\(word[i]) \(word[i + 1])"
        if let r = bpeRanks[key], r < bestRank {
          bestRank = r
          bestPair = (word[i], word[i + 1])
        }
      }
      guard let (first, second) = bestPair else { break }

      var newWord: [String] = []
      var i = 0
      while i < word.count {
        if i < word.count - 1 && word[i] == first && word[i + 1] == second {
          newWord.append(first + second)
          i += 2
        } else {
          newWord.append(word[i])
          i += 1
        }
      }
      word = newWord
      if word.count == 1 { break }
    }
    return word
  }
}
