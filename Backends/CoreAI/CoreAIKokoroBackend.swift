import CoreAI
import CryptoKit
import Foundation
import KokoroText
import VoiceBench

// MARK: - Clause Splitter for Punctuation-Based Quasi-Streaming

public struct CoreAIKokoroClause: Equatable, Sendable {
  public let text: String
  public let pauseMs: Int

  public init(text: String, pauseMs: Int = 0) {
    self.text = text
    self.pauseMs = pauseMs
  }
}

public enum CoreAIKokoroSegmentation: String, CaseIterable, Codable, Sendable {
  case automatic, whole, clauses
}

public enum CoreAIKokoroClauseSplitter {
  private static let hardDelimiters: Set<Character> = ["。", "！", "？", "!", "?", "\n"]
  private static let softDelimiters: Set<Character> = ["，", "、", "；", "：", ",", ";", ":"]
  private static let spokenDigits: Set<String> = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "niner",
    "decimal", "point",
  ]

  public static func split(
    _ text: String,
    maxUnits: Int = 40,
    segmentation: CoreAIKokoroSegmentation = .automatic
  ) -> [CoreAIKokoroClause] {
    if segmentation == .whole { return [CoreAIKokoroClause(text: text)] }
    let chars = Array(text)
    var clauses: [CoreAIKokoroClause] = []
    var start = 0
    var units = 0
    var previousWasDigit = false
    var softBreak: (index: Int, units: Int)?

    func flush(at end: Int, pauseMs: Int) {
      let part = String(chars[start..<end]).trimmingCharacters(in: .whitespacesAndNewlines)
      start = end
      units = 0
      softBreak = nil
      previousWasDigit = false
      guard !part.isEmpty else { return }
      if !part.contains(where: { $0.isLetter || $0.isNumber }),
        let last = clauses.popLast()
      {
        clauses.append(CoreAIKokoroClause(text: last.text + part, pauseMs: pauseMs))
      } else {
        clauses.append(CoreAIKokoroClause(text: part, pauseMs: pauseMs))
      }
    }

    var i = 0
    while i < chars.count {
      let ch = chars[i]
      if hardDelimiters.contains(ch) || ch == "." {
        flush(at: i + 1, pauseMs: 180)
      } else if softDelimiters.contains(ch) {
        previousWasDigit = false
        if segmentation == .clauses {
          flush(at: i + 1, pauseMs: 80)
        } else {
          softBreak = (i + 1, units)
        }
      } else if !ch.isWhitespace {
        // Never bisect a word, a frequency (118.1 / One One Eight Decimal One)
        // or a runway identifier (洞九左).
        let wordStart = i
        var isDigit = CoreAIKokoroPhonemizer.numberCharacters.contains(ch)
        var isSide = ch == "左" || ch == "右"
        if ch.isASCII && ch.isLetter {
          while i + 1 < chars.count, chars[i + 1].isASCII,
            chars[i + 1].isLetter || chars[i + 1] == "'" || chars[i + 1] == "-"
          {
            i += 1
          }
          let word = String(chars[wordStart...i]).lowercased()
          isDigit = spokenDigits.contains(word)
          isSide = word == "left" || word == "right"
        } else if ch.isASCII && ch.isNumber {
          isDigit = true
          while i + 1 < chars.count {
            if chars[i + 1].isASCII && chars[i + 1].isNumber {
              i += 1
            } else if chars[i + 1] == ".", i + 2 < chars.count, chars[i + 2].isASCII,
              chars[i + 2].isNumber
            {
              i += 2
            } else {
              break
            }
          }
        }
        let joinsNumber = previousWasDigit && (isDigit || isSide)
        if units >= max(1, maxUnits) && !joinsNumber {
          if let cut = softBreak, cut.units > 0 {
            let remaining = units - cut.units
            flush(at: cut.index, pauseMs: 80)
            units = remaining
          } else {
            flush(at: wordStart, pauseMs: 80)
          }
        }
        if !joinsNumber { units += 1 }
        previousWasDigit = isDigit
      }
      i += 1
    }
    flush(at: chars.count, pauseMs: 0)
    if let last = clauses.popLast() {
      clauses.append(CoreAIKokoroClause(text: last.text))
    }
    return clauses
  }

  /// An encoder or decoder overflow may only be retried in a segmented mode.
  static func subdivide(_ clause: CoreAIKokoroClause) -> [CoreAIKokoroClause] {
    var limit = max(1, clause.text.count / 2)
    while true {
      var parts = split(clause.text, maxUnits: limit, segmentation: .clauses)
      if parts.count > 1, let last = parts.popLast() {
        parts.append(CoreAIKokoroClause(text: last.text, pauseMs: clause.pauseMs))
        return parts
      }
      if limit == 1 { return [] }
      limit /= 2
    }
  }
}

enum KokoroBucketError: Error, CustomStringConvertible {
  case encoder(Int)
  case decoder(Int)

  var description: String {
    switch self {
    case .encoder(let n): return "Kokoro encoder needs \(n) tokens plus two boundaries, maximum 256"
    case .decoder(let n): return "Kokoro decoder needs \(n) frames, maximum 384"
    }
  }

  static func encoderBucket(for tokens: Int) throws -> Int {
    guard let size = [64, 128, 256].first(where: { tokens <= $0 - 2 }) else {
      throw Self.encoder(tokens)
    }
    return size
  }

  static let originalDecoderBuckets = [128, 256, 384]

  /// Read the actual entrypoints, independent of the path chosen for the export.
  static func decoderBuckets(in functions: [String]) throws -> [Int] {
    for size in originalDecoderBuckets where !functions.contains("dec_\(size)") {
      throw CoreAIBackendError.functionNotFound("dec_\(size)", available: functions)
    }
    return functions.compactMap { name -> Int? in
      guard name.hasPrefix("dec_"), let size = Int(name.dropFirst(4)),
        (128...384).contains(size), name == "dec_\(size)"
      else { return nil }
      return size
    }.sorted()
  }

  static func decoderBucket(
    for frames: Int, available: [Int] = originalDecoderBuckets, padding: Int = 0
  ) throws -> Int {
    guard frames > 0, padding >= 0, frames <= Int.max - padding else {
      throw Self.decoder(frames)
    }
    // Changing an exported decoder's sequence length can affect the release of
    // a consonant. Reserve masked context without lengthening the returned PCM.
    let required = frames + padding
    guard let size = available.first(where: { required <= $0 }) else {
      throw Self.decoder(required)
    }
    return size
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

/// Per successful graph invocation, through copying raw PCM. The outer benchmark
/// also times any split retries, postprocessing and delivery to the consumer.
public struct CoreAIKokoroMetrics: Codable, Sendable {
  public let voice: String
  public let styleRow: Int
  public let styleSHA256: String
  public let tokenIDs: [Int32]
  public let tokenDurations: [Int]
  public let phonetics: CoreAIKokoroPhonetics
  public let computePreference: String
  public let decoderPreference: String
  public let deviceArchitecture: String
  public let specializeEncMs: Double
  public let specializeDecMs: Double
  public let g2pMs: Double
  public let prepareMs: Double
  public let encMs: Double
  public let alignMs: Double
  public let decMs: Double
  public let pcmMs: Double
  public let totalMs: Double
  public let audioSec: Double
  public let rtf: Double
  public let encBucket: Int
  public let decBucket: Int
  public let tokenCount: Int
  public let frameCount: Int
  public let sampleCount: Int
  public internal(set) var emittedSampleCount: Int
  public let peakAbs: Float
  public let allFinite: Bool
}

// MARK: - Native Core AI Kokoro Backend

public final class CoreAIKokoroBackend: SpeechBackend, @unchecked Sendable {
  public let metadata: [String: String]
  public let sampleRate: Int = 24000
  public let preference: CoreAIComputePreference
  public let decoderPreference: CoreAIComputePreference
  public let specializeEncMs: Double
  public let specializeDecMs: Double

  private let encModel: AIModel
  private let decModel: AIModel
  private let decoderBuckets: [Int]
  private let decoderPadding: Int
  private let requestSpeed: Float
  private let phonemizer: CoreAIKokoroPhonemizer
  private let voicesDir: String
  private let styleRow: KokoroStyleRow
  private let fixedVoice: String?
  private let segmentation: CoreAIKokoroSegmentation
  private let trimSilence: Bool
  private var voiceCache: [String: [Float]] = [:]
  private var metrics: [CoreAIKokoroMetrics] = []
  private let lock = NSLock()

  /// One entry per completed clause in the most recent sequential benchmark request.
  public var lastMetrics: [CoreAIKokoroMetrics] { lock.withLock { metrics } }

  public init(
    encoderPath: String = ".local/coreai/kokoro_encoder.aimodel",
    decoderPath: String = ".local/coreai/kokoro_decoder.aimodel",
    voicesDir: String = ".local/coreai/kokoro_voices",
    vocabURL: URL = URL(fileURLWithPath: CoreAIKokoroPhonemizer.defaultVocabPath),
    lexicons: CoreAIKokoroPhonemizer.Lexicons = .benchmark,
    styleRow: KokoroStyleRow = .legacy,
    preference: CoreAIComputePreference = .auto,
    decoderPreference: CoreAIComputePreference? = nil,
    voice: String? = nil,
    pronunciation: CoreAIKokoroPronunciation = .original,
    segmentation: CoreAIKokoroSegmentation = .automatic,
    trimSilence: Bool = true,
    decoderPadding: Int = 0,
    requestSpeed: Float = 1
  ) async throws {
    guard (0..<384).contains(decoderPadding), requestSpeed.isFinite, requestSpeed > 0 else {
      throw CoreAIBackendError.invalidOutput("Invalid Kokoro decoder padding or speed")
    }
    self.decoderPadding = decoderPadding
    self.requestSpeed = requestSpeed
    self.preference = preference
    self.decoderPreference = decoderPreference ?? preference
    self.fixedVoice = voice
    self.segmentation = segmentation
    self.trimSilence = trimSilence
    self.voicesDir = voicesDir
    self.styleRow = styleRow
    self.phonemizer = try CoreAIKokoroPhonemizer(
      vocabURL: vocabURL, lexicons: lexicons, pronunciation: pronunciation)

    let encURL = URL(fileURLWithPath: encoderPath)
    let decURL = URL(fileURLWithPath: decoderPath)
    guard FileManager.default.fileExists(atPath: encURL.path) else {
      throw CoreAIBackendError.modelNotFound(encoderPath)
    }
    guard FileManager.default.fileExists(atPath: decURL.path) else {
      throw CoreAIBackendError.modelNotFound(decoderPath)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    self.encModel = try await AIModel.specialize(
      contentsOf: encURL, options: preference.specializationOptions,
      cache: .default, cachePolicy: .default)
    let t1 = DispatchTime.now().uptimeNanoseconds
    self.decModel = try await AIModel.specialize(
      contentsOf: decURL, options: self.decoderPreference.specializationOptions,
      cache: .default, cachePolicy: .default)
    let t2 = DispatchTime.now().uptimeNanoseconds
    self.decoderBuckets = try KokoroBucketError.decoderBuckets(in: self.decModel.functionNames)

    self.specializeEncMs = Double(t1 &- t0) / 1_000_000.0
    self.specializeDecMs = Double(t2 &- t1) / 1_000_000.0

    let hw = CoreAIHardware.probe()
    self.metadata = [
      "backend": "apple-coreai-kokoro",
      "runtime": hw.runtime,
      "device_architecture": hw.deviceArchitecture,
      "compute_preference": preference.rawValue,
      "encoder_preference": preference.rawValue,
      "decoder_preference": self.decoderPreference.rawValue,
      "encoder_path": encoderPath,
      "decoder_path": decoderPath,
      "voices_dir": voicesDir,
      "vocab_path": vocabURL.path,
      "style_row": styleRow.rawValue,
      "decoder_buckets": self.decoderBuckets.map(String.init).joined(separator: ","),
      "decoder_padding_frames": String(decoderPadding),
      "request_speed": String(requestSpeed),
      "voice": voice ?? "zh-CN=zm_yunxi,en-US=am_michael",
      "pronunciation": pronunciation.rawValue,
      "segmentation": segmentation.rawValue,
      "trim_silence": String(trimSilence),
      "trim_tail_rms_dbfs": trimSilence ? "-60" : "off",
      "native_streaming": "false",
      "delivery_mode": "segments",
      "sample_rate": "24000",
    ]
  }

  private func loadVoiceRow(voice: String, index: Int) throws -> [Float] {
    let allFloats: [Float] = try lock.withLock {
      if let cached = voiceCache[voice] { return cached }
      guard !voice.isEmpty, voice.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" }) else {
        throw CoreAIBackendError.invalidOutput("Invalid Kokoro voice name '\(voice)'")
      }
      let path = "\(voicesDir)/\(voice).bin"
      let url = URL(fileURLWithPath: path)
      guard FileManager.default.fileExists(atPath: url.path) else {
        throw CoreAIBackendError.modelNotFound(path)
      }
      let data = try Data(contentsOf: url)
      guard data.count == 510 * 256 * MemoryLayout<Float>.size else {
        throw CoreAIBackendError.invalidOutput("Invalid Kokoro voice table '\(voice)'")
      }
      let arr = data.withUnsafeBytes { raw in
        Array(raw.bindMemory(to: Float.self))
      }
      guard arr.allSatisfy(\.isFinite) else {
        throw CoreAIBackendError.invalidOutput("Non-finite Kokoro voice table '\(voice)'")
      }
      voiceCache[voice] = arr
      return arr
    }
    let start = index * 256
    return Array(allFloats[start..<(start + 256)])
  }

  public func synthesize(
    text: String,
    voice: String = "zm_yunxi",
    speed: Float = 1.0,
    language: String? = nil
  ) async throws -> (samples: [Float], metrics: CoreAIKokoroMetrics) {
    let tStart = DispatchTime.now().uptimeNanoseconds

    guard speed.isFinite, speed > 0 else {
      throw CoreAIBackendError.invalidOutput("Kokoro speed must be finite and positive")
    }
    let voice = fixedVoice ?? voice
    let phonetics = phonemizer.analyze(text, language: language)
    let tokens = try phonemizer.validatedTokens(phonetics)
    let tG2P = DispatchTime.now().uptimeNanoseconds
    let encBucket = try KokoroBucketError.encoderBucket(for: tokens.count)

    var inputIds = [Int32](repeating: 0, count: encBucket)
    var validMask = [Float](repeating: 0, count: encBucket)
    let bodyCount = tokens.count
    for i in 0..<bodyCount {
      inputIds[i + 1] = tokens[i]
    }
    for i in 0..<(bodyCount + 2) {
      validMask[i] = 1.0
    }
    guard let row = styleRow.index(for: bodyCount) else {
      throw CoreAIBackendError.invalidOutput("Missing Kokoro style row for \(bodyCount) tokens")
    }
    let refS = try loadVoiceRow(voice: voice, index: row)
    let tPrepared = DispatchTime.now().uptimeNanoseconds

    // 1. Encoder
    let encName = "enc_\(encBucket)"
    guard let encFn = try encModel.loadFunction(named: encName) else {
      throw CoreAIBackendError.functionNotFound(encName, available: encModel.functionNames)
    }
    var encOut = try await encFn.run(inputs: [
      "input_ids": NDArray(scalars: inputIds, shape: [1, encBucket]),
      "valid_mask": NDArray(scalars: validMask, shape: [1, encBucket]),
      "ref_s": NDArray(scalars: refS, shape: [1, 256]),
    ])
    let tEnc = DispatchTime.now().uptimeNanoseconds

    let dArr = extractFloats(encOut.remove("d")?.ndArray)
    let tEnArr = extractFloats(encOut.remove("t_en")?.ndArray)
    let predDurRaw = extractFloats(encOut.remove("pred_dur")?.ndArray)
    guard dArr.count == encBucket * 640, tEnArr.count == encBucket * 512,
      predDurRaw.count == encBucket
    else {
      throw CoreAIBackendError.invalidOutput("Unexpected Kokoro encoder outputs for \(encName)")
    }

    // 2. Duration alignment
    let validTokens = bodyCount + 2
    var durations = [Int](repeating: 1, count: validTokens)
    var totalFrames = 0
    for i in 0..<validTokens {
      let raw = predDurRaw[i] / speed
      guard raw.isFinite, raw >= 0, let d = Int(exactly: max(1, raw.rounded())),
        d <= Int.max - totalFrames
      else {
        throw CoreAIBackendError.invalidOutput("Invalid duration for Kokoro token \(i)")
      }
      durations[i] = d
      totalFrames += d
    }

    let decBucket = try KokoroBucketError.decoderBucket(
      for: totalFrames, available: decoderBuckets, padding: decoderPadding)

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
        frameMask[fIdx] = 1.0
        for c in 0..<640 {
          en[c * decBucket + fIdx] = dArr[dBase + c]
        }
        for c in 0..<512 {
          asr[c * decBucket + fIdx] = tEnArr[c * encBucket + tIdx]
        }
        fIdx += 1
      }
    }
    guard fIdx == totalFrames else {
      throw CoreAIBackendError.invalidOutput("Aligned \(fIdx) of \(totalFrames) Kokoro frames")
    }
    let tAlign = DispatchTime.now().uptimeNanoseconds

    // 3. Decoder
    let decName = "dec_\(decBucket)"
    guard let decFn = try decModel.loadFunction(named: decName) else {
      throw CoreAIBackendError.functionNotFound(decName, available: decModel.functionNames)
    }
    var decOut = try await decFn.run(inputs: [
      "en": NDArray(scalars: en, shape: [1, 640, decBucket]),
      "asr": NDArray(scalars: asr, shape: [1, 512, decBucket]),
      "frame_mask": NDArray(scalars: frameMask, shape: [1, decBucket]),
      "ref_s": NDArray(scalars: refS, shape: [1, 256]),
    ])
    let tDec = DispatchTime.now().uptimeNanoseconds

    // 2x decoder upsampling, generator strides 10 and 6, iSTFT hop 5.
    // Never derive the audible length from the selected graph's padded size.
    let keepSamples = totalFrames * 600
    let samples = extractFloats(decOut.remove("audio")?.ndArray, limit: keepSamples)
    let tPCM = DispatchTime.now().uptimeNanoseconds
    guard samples.count == keepSamples, samples.allSatisfy(\.isFinite) else {
      throw CoreAIBackendError.invalidOutput("Short or non-finite Kokoro PCM from \(decName)")
    }

    let g2pMs = Double(tG2P &- tStart) / 1_000_000.0
    let prepareMs = Double(tPrepared &- tG2P) / 1_000_000.0
    let encMs = Double(tEnc &- tPrepared) / 1_000_000.0
    let alignMs = Double(tAlign &- tEnc) / 1_000_000.0
    let decMs = Double(tDec &- tAlign) / 1_000_000.0
    let pcmMs = Double(tPCM &- tDec) / 1_000_000.0
    let totalMs = Double(tPCM &- tStart) / 1_000_000.0
    let audioSec = Double(samples.count) / Double(sampleRate)
    let rtf = audioSec > 0 ? (totalMs / 1000.0) / audioSec : 0

    let peak = samples.reduce(Float(0)) { max($0, abs($1)) }

    let metrics = CoreAIKokoroMetrics(
      voice: voice,
      styleRow: row,
      styleSHA256: refS.withUnsafeBytes {
        SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined()
      },
      tokenIDs: tokens,
      tokenDurations: Array(durations.prefix(bodyCount + 2)),
      phonetics: phonetics,
      computePreference: preference.rawValue,
      decoderPreference: decoderPreference.rawValue,
      deviceArchitecture: AIModel.deviceArchitectureName,
      specializeEncMs: specializeEncMs,
      specializeDecMs: specializeDecMs,
      g2pMs: g2pMs,
      prepareMs: prepareMs,
      encMs: encMs,
      alignMs: alignMs,
      decMs: decMs,
      pcmMs: pcmMs,
      totalMs: totalMs,
      audioSec: audioSec,
      rtf: rtf,
      encBucket: encBucket,
      decBucket: decBucket,
      tokenCount: bodyCount,
      frameCount: totalFrames,
      sampleCount: samples.count,
      emittedSampleCount: samples.count,
      peakAbs: peak,
      allFinite: true
    )
    return (samples, metrics)
  }

  static func trimAndPadClause(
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
    var endIdx = min(samples.count, lastActive + 1 + tailKeepSamples)

    // A final /f/ in "takeoff" can fall below the peak threshold. Check only
    // the next 120 ms for contiguous 10 ms windows above -60 dBFS RMS.
    // Two windows distinguish a sustained weak release from an isolated click.
    let window = max(1, sampleRate / 100)
    let limit = min(samples.count, endIdx + 12 * window)
    var cursor = endIdx
    while cursor + window <= limit {
      let energy = samples[cursor..<(cursor + window)].reduce(Float(0)) { $0 + $1 * $1 }
      guard energy >= 1e-6 * Float(window) else { break }
      cursor += window
    }
    if cursor >= endIdx + 2 * window {
      endIdx = min(samples.count, cursor + tailKeepSamples)
    }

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
    language: String? = nil,
    onChunk: ([Float], Int) -> Bool
  ) async throws -> CoreAIKokoroStreamMetrics {
    let tStart = DispatchTime.now().uptimeNanoseconds
    var completed: [CoreAIKokoroMetrics] = []
    defer { lock.withLock { metrics = completed } }
    // A numeric-only clause must inherit the utterance's pronunciation, even
    // when the speaker preset belongs to the other language.
    let language =
      language ?? (text.contains(where: CoreAIKokoroPhonemizer.isHan) ? "zh-CN" : "en-US")
    var pending = Array(
      CoreAIKokoroClauseSplitter.split(text, segmentation: segmentation).reversed())
    guard !pending.isEmpty else {
      throw CoreAIBackendError.invalidOutput("Kokoro input contains no speakable text")
    }

    var ttfaMs: Double? = nil
    var totalSamples = 0
    var peak: Float = 0
    var allFinite = true

    while let clause = pending.popLast() {
      try Task.checkCancellation()
      let rawChunk: [Float]
      var entry: CoreAIKokoroMetrics
      do {
        (rawChunk, entry) = try await synthesize(
          text: clause.text, voice: voice, speed: speed, language: language)
      } catch let error as KokoroBucketError where segmentation != .whole {
        let parts = CoreAIKokoroClauseSplitter.subdivide(clause)
        guard !parts.isEmpty else { throw error }
        pending.append(contentsOf: parts.reversed())
        continue
      }

      let targetTrailMs = pending.isEmpty ? 60 : clause.pauseMs
      let chunk =
        trimSilence
        ? Self.trimAndPadClause(
          rawChunk, sampleRate: sampleRate, leadInMs: 20, targetTrailMs: targetTrailMs)
        : rawChunk
      entry.emittedSampleCount = chunk.count
      completed.append(entry)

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
      clauseCount: completed.count,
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
    let voice = Self.selectVoice(fixedVoice, language: request.lang)
    var stitched: [Float] = []
    _ = try await synthesizeStream(
      text: request.text, voice: voice, speed: requestSpeed, language: request.lang
    ) {
      chunk, sr in
      if request.stream || self.segmentation == .whole {
        emit(chunk, sr)
      } else {
        stitched.append(contentsOf: chunk)
      }
      return true
    }
    if !stitched.isEmpty { emit(stitched, sampleRate) }
  }

  static func selectVoice(_ fixedVoice: String?, language: String) -> String {
    fixedVoice ?? (language == "en-US" ? "am_michael" : "zm_yunxi")
  }

  private func extractFloats(_ nd: NDArray?, limit: Int = .max) -> [Float] {
    guard let nd else { return [] }
    let view = nd.view(as: Float.self)
    var out: [Float] = []
    view.withUnsafePointer { ptr, shape, _ in
      var total = 1
      for i in 0..<shape.count { total *= shape[i] }
      out = Array(UnsafeBufferPointer(start: ptr, count: min(total, limit)))
    }
    return out
  }
}
