import Foundation

/// Zero-dependency GPT-2 byte-level BPE tokenizer for Qwen3-TTS.
public final class CoreAIQwen3Tokenizer: @unchecked Sendable {
  private let vocab: [String: Int32]
  private let bpeRanks: [String: Int]
  private let byteEncoder: [UInt8: Character]
  private let specialTokens: [String: Int32] = [
    "<|endoftext|>": 151643,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<|endofprompt|>": 151646,
  ]

  public init(tokenizerDir: String = ".local/coreai/qwen3_tokenizer") throws {
    let vocabURL = URL(fileURLWithPath: "\(tokenizerDir)/vocab.json")
    let mergesURL = URL(fileURLWithPath: "\(tokenizerDir)/merges.txt")

    let vocabData = try Data(contentsOf: vocabURL)
    let rawVocab = try JSONDecoder().decode([String: Int].self, from: vocabData)
    var v: [String: Int32] = [:]
    v.reserveCapacity(rawVocab.count)
    for (k, val) in rawVocab { v[k] = Int32(val) }
    self.vocab = v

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
    // Qwen2 / GPT-2 byte-level pre-tokenization regex
    let pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    guard let regex = try? NSRegularExpression(pattern: pattern) else {
      for b in text.utf8 {
        if let ch = byteEncoder[b], let id = vocab[String(ch)] { out.append(id) }
      }
      return
    }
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
