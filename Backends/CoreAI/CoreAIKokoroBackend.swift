import CoreAI
import Foundation
import VoiceBench

// MARK: - Standalone Kokoro G2P Phonemizer (Zero MLX Dependency)

public final class CoreAIKokoroPhonemizer: @unchecked Sendable {
  private let zhLexicon: [String: String]
  private let enLexicon: [String: String]
  private let maxZhLen: Int
  private let vocab: [String: Int32]

  public init(
    vocabPath: String = ".local/coreai/kokoro_vocab.json",
    zhLexiconPath: String = ".local/cpu/models/kokoro-int8-multi-lang-v1_0/lexicon-zh.txt",
    enLexiconPath: String = ".local/cpu/models/kokoro-int8-multi-lang-v1_0/lexicon-us-en.txt",
    supplementPath: String = "tools/cpu/lexicon-supplement.txt"
  ) throws {
    let vocabData = try Data(contentsOf: URL(fileURLWithPath: vocabPath))
    let rawVocab = try JSONDecoder().decode([String: Int].self, from: vocabData)
    var v: [String: Int32] = [:]
    v.reserveCapacity(rawVocab.count)
    for (k, val) in rawVocab { v[k] = Int32(val) }
    self.vocab = v

    var zh: [String: String] = [:]
    var en: [String: String] = [:]
    var maxLen = 1

    func loadLexicon(path: String, into dict: inout [String: String], trackMaxLen: Bool) {
      guard let content = try? String(contentsOfFile: path, encoding: .utf8) else { return }
      for rawLine in content.split(separator: "\n", omittingEmptySubsequences: true) {
        guard let spaceIdx = rawLine.firstIndex(of: " ") else { continue }
        let key = String(rawLine[..<spaceIdx]).lowercased()
        let rest = rawLine[rawLine.index(after: spaceIdx)...]
        let ipa = rest.filter { $0 != " " && $0 != "\r" }
        if !key.isEmpty && !ipa.isEmpty {
          dict[key] = ipa
          if trackMaxLen { maxLen = max(maxLen, key.count) }
        }
      }
    }

    loadLexicon(path: zhLexiconPath, into: &zh, trackMaxLen: true)
    loadLexicon(path: enLexiconPath, into: &en, trackMaxLen: false)
    loadLexicon(path: supplementPath, into: &en, trackMaxLen: false)
    self.zhLexicon = zh
    self.enLexicon = en
    self.maxZhLen = min(maxLen, 8)
  }

  public func phonemize(_ text: String) -> String {
    let punctMap: [Character: String] = [
      "，": ",", "。": ".", "！": "!", "？": "?",
      "、": ",", "：": ":", "；": ";", "“": "\"", "”": "\"",
    ]
    var normalized = ""
    normalized.reserveCapacity(text.count)
    for ch in text {
      if let mapped = punctMap[ch] {
        normalized.append(mapped)
      } else {
        normalized.append(ch)
      }
    }

    let chars = Array(normalized)
    var tokens: [String] = []
    var i = 0
    while i < chars.count {
      let ch = chars[i]
      if ch.isWhitespace {
        i += 1
        continue
      }
      if ",.!?:;\"".contains(ch) {
        tokens.append(String(ch))
        i += 1
        continue
      }
      if let scalar = ch.unicodeScalars.first,
        (0x4E00...0x9FFF).contains(scalar.value) || (0x3400...0x4DBF).contains(scalar.value)
      {
        var matched: String? = nil
        var matchedLen = 1
        let upper = min(maxZhLen, chars.count - i)
        if upper >= 1 {
          for len in stride(from: upper, through: 1, by: -1) {
            let sub = String(chars[i..<(i + len)])
            if let ipa = zhLexicon[sub] {
              matched = ipa
              matchedLen = len
              break
            }
          }
        }
        if let matched {
          tokens.append(matched)
        }
        i += matchedLen
        continue
      }
      if ch.isLetter || ch.isNumber || ch == "'" || ch == "-" {
        var j = i
        while j < chars.count
          && (chars[j].isLetter || chars[j].isNumber || chars[j] == "'" || chars[j] == "-")
        {
          j += 1
        }
        let word = String(chars[i..<j]).lowercased()
        if let ipa = enLexicon[word] {
          tokens.append(ipa)
        } else {
          tokens.append(word)
        }
        i = j
        continue
      }
      i += 1
    }
    return tokens.joined(separator: " ")
  }

  public func tokenize(_ text: String) -> [Int32] {
    let phonemes = phonemize(text)
    return phonemes.unicodeScalars.compactMap { vocab[String($0)] }
  }
}

// MARK: - Clause Splitter for Punctuation-Based Quasi-Streaming

public struct CoreAIKokoroClause: Equatable, Sendable {
  public let text: String
  public let pauseMs: Int

  public init(text: String, pauseMs: Int = 0) {
    self.text = text
    self.pauseMs = pauseMs
  }
}

public enum CoreAIKokoroClauseSplitter {
  private static let hardDelimiters: Set<Character> = ["。", "！", "？", "!", "?", "\n"]
  private static let softDelimiters: Set<Character> = ["，", "、", "；", "：", ",", ";", ":"]

  public static func split(
    _ text: String,
    maxUnits: Int = 40
  ) -> [CoreAIKokoroClause] {
    let chars = Array(text)
    var clauses: [CoreAIKokoroClause] = []
    var buf = ""
    var units = 0
    var inAsciiWord = false
    var hasContent = false
    var lastSoftOffset: Int? = nil

    func flush(pauseMs: Int) {
      let trimmed = buf.trimmingCharacters(in: .whitespacesAndNewlines)
      buf.removeAll(keepingCapacity: true)
      units = 0
      inAsciiWord = false
      lastSoftOffset = nil
      guard !trimmed.isEmpty else { return }
      if hasContent {
        clauses.append(CoreAIKokoroClause(text: trimmed, pauseMs: pauseMs))
      } else if let last = clauses.popLast() {
        clauses.append(CoreAIKokoroClause(text: last.text + trimmed, pauseMs: pauseMs))
      }
      hasContent = false
    }

    for i in 0..<chars.count {
      let ch = chars[i]
      buf.append(ch)

      let isHardPeriod =
        ch == "."
        && !(i > 0 && i + 1 < chars.count && chars[i - 1].isASCII && chars[i - 1].isNumber
          && chars[i + 1].isASCII && chars[i + 1].isNumber)

      if hardDelimiters.contains(ch) || isHardPeriod {
        inAsciiWord = false
        flush(pauseMs: 180)
        continue
      }

      if softDelimiters.contains(ch) {
        inAsciiWord = false
        lastSoftOffset = buf.count
        continue
      }

      if let scalar = ch.unicodeScalars.first,
        (0x4E00...0x9FFF).contains(scalar.value) || (0x3400...0x4DBF).contains(scalar.value)
      {
        inAsciiWord = false
        units += 1
        hasContent = true
      } else if ch.isLetter || ch.isNumber {
        if !inAsciiWord {
          units += 1
          inAsciiWord = true
        }
        hasContent = true
      } else {
        inAsciiWord = false
        if ch.isWhitespace && hasContent {
          lastSoftOffset = buf.count
        }
      }

      if units >= maxUnits && hasContent {
        if let splitAt = lastSoftOffset, splitAt > 0 && splitAt < buf.count {
          let splitIdx = buf.index(buf.startIndex, offsetBy: splitAt)
          let head = String(buf[..<splitIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
          let tail = String(buf[splitIdx...])
          if !head.isEmpty {
            clauses.append(CoreAIKokoroClause(text: head, pauseMs: 80))
          }
          buf = tail
          units = 0
          inAsciiWord = false
          lastSoftOffset = nil
          hasContent = !tail.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        } else {
          let nextIsSpace = i + 1 < chars.count && chars[i + 1].isWhitespace
          let isCJK =
            ch.unicodeScalars.first.map {
              (0x4E00...0x9FFF).contains($0.value) || (0x3400...0x4DBF).contains($0.value)
            } ?? false
          if isCJK || nextIsSpace {
            flush(pauseMs: 80)
          }
        }
      }
    }

    if !buf.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
      flush(pauseMs: 0)
    }

    if let last = clauses.popLast() {
      clauses.append(CoreAIKokoroClause(text: last.text, pauseMs: 0))
    }
    return clauses
  }
}

// MARK: - Timing & Metrics

public struct CoreAIKokoroStreamMetrics: Codable, Sendable {
  public let clauseCount: Int
  public let ttfaMs: Double
  public let totalMs: Double
  public let audioSec: Double
  public let rtf: Double
  public let peakAbs: Float
  public let allFinite: Bool
}

public struct CoreAIKokoroMetrics: Codable, Sendable {
  public let computePreference: String
  public let deviceArchitecture: String
  public let specializeEncMs: Double
  public let specializeDecMs: Double
  public let g2pMs: Double
  public let encMs: Double
  public let alignMs: Double
  public let decMs: Double
  public let totalMs: Double
  public let audioSec: Double
  public let rtf: Double
  public let encBucket: Int
  public let decBucket: Int
  public let sampleCount: Int
  public let peakAbs: Float
  public let allFinite: Bool
}

// MARK: - Native Core AI Kokoro Backend

public final class CoreAIKokoroBackend: SpeechBackend, @unchecked Sendable {
  public let metadata: [String: String]
  public let sampleRate: Int = 24000
  public let preference: CoreAIComputePreference
  public let specializeEncMs: Double
  public let specializeDecMs: Double

  private let encModel: AIModel
  private let decModel: AIModel
  private let phonemizer: CoreAIKokoroPhonemizer
  private let voicesDir: String
  private var voiceCache: [String: [Float]] = [:]
  private let lock = NSLock()

  private let encBuckets = [64, 128, 256]
  private let decBuckets = [128, 256, 384]

  public init(
    encoderPath: String = ".local/coreai/kokoro_encoder.aimodel",
    decoderPath: String = ".local/coreai/kokoro_decoder.aimodel",
    voicesDir: String = ".local/coreai/kokoro_voices",
    preference: CoreAIComputePreference = .auto
  ) async throws {
    self.preference = preference
    self.voicesDir = voicesDir
    self.phonemizer = try CoreAIKokoroPhonemizer()

    let encURL = URL(fileURLWithPath: encoderPath)
    let decURL = URL(fileURLWithPath: decoderPath)
    guard FileManager.default.fileExists(atPath: encURL.path) else {
      throw CoreAIBackendError.modelNotFound(encoderPath)
    }
    guard FileManager.default.fileExists(atPath: decURL.path) else {
      throw CoreAIBackendError.modelNotFound(decoderPath)
    }

    let opts = preference.specializationOptions
    let t0 = DispatchTime.now().uptimeNanoseconds
    self.encModel = try await AIModel.specialize(
      contentsOf: encURL, options: opts, cache: .default, cachePolicy: .default)
    let t1 = DispatchTime.now().uptimeNanoseconds
    self.decModel = try await AIModel.specialize(
      contentsOf: decURL, options: opts, cache: .default, cachePolicy: .default)
    let t2 = DispatchTime.now().uptimeNanoseconds

    self.specializeEncMs = Double(t1 &- t0) / 1_000_000.0
    self.specializeDecMs = Double(t2 &- t1) / 1_000_000.0

    let hw = CoreAIHardware.probe()
    self.metadata = [
      "backend": "apple-coreai-kokoro",
      "runtime": hw.runtime,
      "device_architecture": hw.deviceArchitecture,
      "compute_preference": preference.rawValue,
      "sample_rate": "24000",
    ]
  }

  private func loadVoiceRow(voice: String, tokenCount: Int) throws -> [Float] {
    let allFloats: [Float] = try lock.withLock {
      if let cached = voiceCache[voice] { return cached }
      let path = "\(voicesDir)/\(voice).bin"
      let url = URL(fileURLWithPath: path)
      guard FileManager.default.fileExists(atPath: url.path) else {
        throw CoreAIBackendError.modelNotFound(path)
      }
      let data = try Data(contentsOf: url)
      let arr = data.withUnsafeBytes { raw in
        Array(raw.bindMemory(to: Float.self))
      }
      voiceCache[voice] = arr
      return arr
    }
    let maxRows = allFloats.count / 256
    let row = min(max(0, tokenCount), max(0, maxRows - 1))
    let start = row * 256
    return Array(allFloats[start..<(start + 256)])
  }

  public func synthesize(
    text: String,
    voice: String = "zm_yunxi",
    speed: Float = 1.0
  ) async throws -> (samples: [Float], metrics: CoreAIKokoroMetrics) {
    let tStart = DispatchTime.now().uptimeNanoseconds

    let tokens = phonemizer.tokenize(text)
    let realLen = min(tokens.count + 2, 256)
    guard let encBucket = encBuckets.first(where: { $0 >= realLen }) else {
      throw CoreAIBackendError.invalidOutput("Token length \(realLen) exceeds max bucket 256")
    }

    var inputIds = [Int32](repeating: 0, count: encBucket)
    var validMask = [Float](repeating: 0, count: encBucket)
    let bodyCount = min(tokens.count, encBucket - 2)
    for i in 0..<bodyCount {
      inputIds[i + 1] = tokens[i]
    }
    for i in 0..<(bodyCount + 2) {
      validMask[i] = 1.0
    }
    let refS = try loadVoiceRow(voice: voice, tokenCount: bodyCount)
    let tG2P = DispatchTime.now().uptimeNanoseconds

    // 1. Encoder
    let encFn = try encModel.loadFunction(named: "enc_\(encBucket)")!
    var encOut = try await encFn.run(inputs: [
      "input_ids": NDArray(scalars: inputIds, shape: [1, encBucket]),
      "valid_mask": NDArray(scalars: validMask, shape: [1, encBucket]),
      "ref_s": NDArray(scalars: refS, shape: [1, 256]),
    ])
    let tEnc = DispatchTime.now().uptimeNanoseconds

    let dArr = extractFloats(encOut.remove("d")?.ndArray)
    let tEnArr = extractFloats(encOut.remove("t_en")?.ndArray)
    let predDurRaw = extractFloats(encOut.remove("pred_dur")?.ndArray)

    // 2. Duration alignment
    let validTokens = bodyCount + 2
    var durations = [Int](repeating: 1, count: validTokens)
    var totalFrames = 0
    for i in 0..<validTokens {
      let raw = predDurRaw[i] / max(speed, 0.1)
      let d = raw.isFinite ? min(100, max(1, Int(raw.rounded()))) : 1
      durations[i] = d
      totalFrames += d
    }

    let maxDecBucket = decBuckets.last!
    if totalFrames > maxDecBucket {
      totalFrames = maxDecBucket
    }
    let decBucket = decBuckets.first(where: { $0 >= totalFrames }) ?? maxDecBucket

    // d is [1, encBucket, 640] -> en is [1, 640, decBucket]
    // t_en is [1, 512, encBucket] -> asr is [1, 512, decBucket]
    var en = [Float](repeating: 0, count: 640 * decBucket)
    var asr = [Float](repeating: 0, count: 512 * decBucket)
    var frameMask = [Float](repeating: 0, count: decBucket)

    var fIdx = 0
    for tIdx in 0..<validTokens {
      let count = durations[tIdx]
      let dBase = tIdx * 640
      for _ in 0..<count {
        if fIdx >= decBucket { break }
        frameMask[fIdx] = 1.0
        for c in 0..<640 {
          en[c * decBucket + fIdx] = dArr[dBase + c]
        }
        for c in 0..<512 {
          asr[c * decBucket + fIdx] = tEnArr[c * encBucket + tIdx]
        }
        fIdx += 1
      }
      if fIdx >= decBucket { break }
    }
    let actualFrames = fIdx
    let tAlign = DispatchTime.now().uptimeNanoseconds

    // 3. Decoder
    let decFn = try decModel.loadFunction(named: "dec_\(decBucket)")!
    var decOut = try await decFn.run(inputs: [
      "en": NDArray(scalars: en, shape: [1, 640, decBucket]),
      "asr": NDArray(scalars: asr, shape: [1, 512, decBucket]),
      "frame_mask": NDArray(scalars: frameMask, shape: [1, decBucket]),
      "ref_s": NDArray(scalars: refS, shape: [1, 256]),
    ])
    let tDec = DispatchTime.now().uptimeNanoseconds

    let rawAudio = extractFloats(decOut.remove("audio")?.ndArray)
    let keepSamples = min(rawAudio.count, actualFrames * 600)
    let samples = Array(rawAudio.prefix(keepSamples))

    let g2pMs = Double(tG2P &- tStart) / 1_000_000.0
    let encMs = Double(tEnc &- tG2P) / 1_000_000.0
    let alignMs = Double(tAlign &- tEnc) / 1_000_000.0
    let decMs = Double(tDec &- tAlign) / 1_000_000.0
    let totalMs = Double(tDec &- tStart) / 1_000_000.0
    let audioSec = Double(samples.count) / Double(sampleRate)
    let rtf = audioSec > 0 ? (totalMs / 1000.0) / audioSec : 0

    let peak = samples.reduce(Float(0)) { max($0, abs($1)) }
    let allFinite = samples.allSatisfy(\.isFinite)

    let metrics = CoreAIKokoroMetrics(
      computePreference: preference.rawValue,
      deviceArchitecture: AIModel.deviceArchitectureName,
      specializeEncMs: specializeEncMs,
      specializeDecMs: specializeDecMs,
      g2pMs: g2pMs,
      encMs: encMs,
      alignMs: alignMs,
      decMs: decMs,
      totalMs: totalMs,
      audioSec: audioSec,
      rtf: rtf,
      encBucket: encBucket,
      decBucket: decBucket,
      sampleCount: samples.count,
      peakAbs: peak,
      allFinite: allFinite
    )
    return (samples, metrics)
  }

  private static func trimAndPadClause(
    _ samples: [Float],
    sampleRate: Int,
    leadInMs: Int,
    targetTrailMs: Int
  ) -> [Float] {
    let threshold: Float = 0.008
    guard let firstActive = samples.firstIndex(where: { abs($0) >= threshold }),
      let lastActive = samples.lastIndex(where: { abs($0) >= threshold })
    else {
      return samples
    }

    let leadSamples = Int(Double(sampleRate) * Double(leadInMs) / 1000.0)
    let tailKeepSamples = Int(Double(sampleRate) * 0.020)
    let startIdx = max(0, firstActive - leadSamples)
    let endIdx = min(samples.count, lastActive + 1 + tailKeepSamples)

    var out = Array(samples[startIdx..<endIdx])
    let fade = min(Int(Double(sampleRate) * 0.005), out.count / 2)
    if fade > 0 {
      for i in 0..<fade {
        out[i] *= Float(i) / Float(fade)
      }
      let base = out.count - fade
      for i in 0..<fade {
        out[base + i] *= Float(fade - i) / Float(fade)
      }
    }

    let extraTrailMs = max(0, targetTrailMs - 20)
    if extraTrailMs > 0 {
      let padCount = Int(Double(sampleRate) * Double(extraTrailMs) / 1000.0)
      if padCount > 0 {
        out.append(contentsOf: repeatElement(Float(0), count: padCount))
      }
    }
    return out
  }

  public func synthesizeStream(
    text: String,
    voice: String = "zm_yunxi",
    speed: Float = 1.0,
    onChunk: @escaping @Sendable ([Float], Int) -> Bool
  ) async throws -> CoreAIKokoroStreamMetrics {
    let tStart = DispatchTime.now().uptimeNanoseconds
    let clauses = CoreAIKokoroClauseSplitter.split(text)
    guard !clauses.isEmpty else {
      return CoreAIKokoroStreamMetrics(
        clauseCount: 0, ttfaMs: 0, totalMs: 0, audioSec: 0, rtf: 0, peakAbs: 0, allFinite: true)
    }

    var ttfaMs: Double? = nil
    var totalSamples = 0
    var peak: Float = 0
    var allFinite = true

    for (idx, clause) in clauses.enumerated() {
      try Task.checkCancellation()
      let (rawChunk, _) = try await synthesize(text: clause.text, voice: voice, speed: speed)
      guard !rawChunk.isEmpty else { continue }

      let targetTrailMs = (idx < clauses.count - 1) ? clause.pauseMs : 60
      let chunk = Self.trimAndPadClause(
        rawChunk, sampleRate: sampleRate, leadInMs: 20, targetTrailMs: targetTrailMs)

      for s in chunk {
        if !s.isFinite { allFinite = false }
        let a = abs(s)
        if a > peak { peak = a }
      }
      totalSamples += chunk.count

      if ttfaMs == nil {
        ttfaMs = Double(DispatchTime.now().uptimeNanoseconds &- tStart) / 1_000_000.0
      }
      let keepGoing = onChunk(chunk, sampleRate)
      if !keepGoing { break }
    }

    let totalMs = Double(DispatchTime.now().uptimeNanoseconds &- tStart) / 1_000_000.0
    let audioSec = Double(totalSamples) / Double(sampleRate)
    let rtf = audioSec > 0 ? (totalMs / 1000.0) / audioSec : 0
    return CoreAIKokoroStreamMetrics(
      clauseCount: clauses.count,
      ttfaMs: ttfaMs ?? totalMs,
      totalMs: totalMs,
      audioSec: audioSec,
      rtf: rtf,
      peakAbs: peak,
      allFinite: allFinite
    )
  }

  public func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void)
    async throws
  {
    let defaultVoice = request.lang == "en-US" ? "am_michael" : "zm_yunxi"
    if request.stream {
      _ = try await synthesizeStream(text: request.text, voice: defaultVoice) { chunk, sr in
        emit(chunk, sr)
        return true
      }
    } else {
      var stitched: [Float] = []
      _ = try await synthesizeStream(text: request.text, voice: defaultVoice) { chunk, _ in
        stitched.append(contentsOf: chunk)
        return true
      }
      if !stitched.isEmpty {
        emit(stitched, sampleRate)
      }
    }
  }

  private func extractFloats(_ nd: NDArray?) -> [Float] {
    guard let nd else { return [] }
    let view = nd.view(as: Float.self)
    var out: [Float] = []
    view.withUnsafePointer { ptr, shape, _ in
      var total = 1
      for i in 0..<shape.count { total *= shape[i] }
      out = Array(UnsafeBufferPointer(start: ptr, count: total))
    }
    return out
  }
}
