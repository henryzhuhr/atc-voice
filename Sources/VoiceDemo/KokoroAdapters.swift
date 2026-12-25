import Foundation
import MLXAudioTTS

// MARK: - Kokoro Native Lexicon TextProcessor (Fixes Chinese Tones!)

final class KokoroLexiconTextProcessor: TextProcessor, @unchecked Sendable {
  static let shared = KokoroLexiconTextProcessor()

  private let zhLexicon: [String: String]
  private let enLexicon: [String: String]
  private let maxZhLen: Int

  private init() {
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

    let base = ".local/cpu/models/kokoro-int8-multi-lang-v1_0"
    loadLexicon(path: "\(base)/lexicon-zh.txt", into: &zh, trackMaxLen: true)
    loadLexicon(path: "\(base)/lexicon-us-en.txt", into: &en, trackMaxLen: false)
    loadLexicon(path: "tools/cpu/lexicon-supplement.txt", into: &en, trackMaxLen: false)
    self.zhLexicon = zh
    self.enLexicon = en
    self.maxZhLen = min(maxLen, 8)
    log(
      "KokoroLexiconTextProcessor loaded: zh=\(zh.count) en=\(en.count) maxZhLen=\(self.maxZhLen)")
  }

  func process(text: String, language: String?) throws -> String {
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
      // CJK greedy longest-match against zhLexicon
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
      // ASCII / English word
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
}

// MARK: - Persistent Kokoro ONNX Worker

let kokoroSpeakerIDs: [String: Int] = [
  "af_bella": 2, "af_heart": 3,
  "am_adam": 11, "am_michael": 16, "am_onyx": 17, "am_puck": 18,
  "bf_emma": 21, "bm_george": 26,
  "zf_xiaobei": 45, "zf_xiaoni": 46, "zf_xiaoxiao": 47, "zf_xiaoyi": 48,
  "zm_yunjian": 49, "zm_yunxi": 50, "zm_yunxia": 51, "zm_yunyang": 52,
]

final class KokoroONNXWorker: @unchecked Sendable {
  private let process: Process
  private let stdinHandle: FileHandle
  private let stdoutHandle: FileHandle
  private let lock = NSLock()
  let sampleRate: Int

  init() throws {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: ".local/cpu/.venv/bin/python")
    proc.arguments = ["-u", "tools/web-demo/kokoro_onnx_worker.py"]
    let inPipe = Pipe()
    let outPipe = Pipe()
    proc.standardInput = inPipe
    proc.standardOutput = outPipe
    proc.standardError = FileHandle.standardError
    try proc.run()

    self.process = proc
    self.stdinHandle = inPipe.fileHandleForWriting
    self.stdoutHandle = outPipe.fileHandleForReading

    var lineData = Data()
    while true {
      let chunk = self.stdoutHandle.readData(ofLength: 1)
      if chunk.isEmpty {
        throw NSError(
          domain: "VoiceDemo", code: 500,
          userInfo: [NSLocalizedDescriptionKey: "kokoro_onnx_worker exited before READY"])
      }
      if chunk[0] == 0x0A { break }
      lineData.append(chunk)
    }
    let line = String(data: lineData, encoding: .utf8) ?? ""
    let parts = line.split(separator: " ")
    guard parts.count == 2, parts[0] == "READY", let sr = Int(parts[1]) else {
      throw NSError(
        domain: "VoiceDemo", code: 500,
        userInfo: [NSLocalizedDescriptionKey: "Unexpected worker handshake: \(line)"])
    }
    self.sampleRate = sr
  }

  deinit {
    if process.isRunning {
      process.terminate()
    }
  }

  func synthesize(text: String, voice: String) throws -> [Float] {
    let sid = kokoroSpeakerIDs[voice] ?? 50
    let payload = try JSONSerialization.data(withJSONObject: [
      "text": text, "sid": sid, "speed": 1.0,
    ])
    var line = payload
    line.append(0x0A)

    return try lock.withLock {
      try stdinHandle.write(contentsOf: line)
      let lenData = try stdoutHandle.read(upToCount: 4) ?? Data()
      guard lenData.count == 4 else {
        throw NSError(
          domain: "VoiceDemo", code: 500,
          userInfo: [NSLocalizedDescriptionKey: "kokoro_onnx_worker EOF"])
      }
      let byteCount = Int(lenData.withUnsafeBytes { $0.load(as: UInt32.self).littleEndian })
      guard byteCount > 0, byteCount % 4 == 0 else { return [] }
      var pcmData = Data()
      pcmData.reserveCapacity(byteCount)
      while pcmData.count < byteCount {
        let part = try stdoutHandle.read(upToCount: byteCount - pcmData.count) ?? Data()
        if part.isEmpty { break }
        pcmData.append(part)
      }
      guard pcmData.count == byteCount else { return [] }
      return pcmData.withUnsafeBytes { raw in
        Array(raw.bindMemory(to: Float.self))
      }
    }
  }
}
