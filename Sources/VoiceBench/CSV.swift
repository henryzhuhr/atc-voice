import Foundation

public enum CSV {
  public static let runHeader: [String] = [
    "run_id", "config_id", "backend", "model_id", "model_revision", "voice", "lang", "group",
    "phase", "load_condition", "round", "attempt", "seed_group", "seed", "sample_id", "status",
    "streaming", "first_chunk_ms", "first_speech_block_ms", "speech_onset_ms", "leading_silence_ms",
    "buffer_ready_ms", "total_ms", "samples", "sample_rate", "channels", "rtf", "underruns",
    "chunk_count", "rss_mb", "peak_rss_mb", "error", "audio_path", "chunks_path",
    "start_uptime_ns", "end_uptime_ns", "footprint_mb", "thermal_state", "delivery_mode",
  ]

  public static func escape(_ field: String) -> String {
    if field.contains(",") || field.contains("\"") || field.contains("\n") || field.contains("\r") {
      return "\"" + field.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
    return field
  }

  private static func number(_ v: Double?, _ digits: Int) -> String {
    guard let v = v else { return "" }
    return String(format: "%.\(digits)f", v)
  }

  public static func rowValues(_ r: RunRecord) -> [String] {
    [
      r.runID, r.configID, r.backend, r.modelID, r.modelRevision, r.voice, r.lang, r.group,
      r.phase, r.loadCondition, String(r.round), String(r.attempt), r.seedGroup, String(r.seed),
      r.sampleID, r.status, r.streaming ? "true" : "false",
      number(r.firstChunkMs, 3), number(r.firstSpeechBlockMs, 3), number(r.speechOnsetMs, 3),
      number(r.leadingSilenceMs, 3), number(r.bufferReadyMs, 3), number(r.totalMs, 3),
      String(r.samples), String(r.sampleRate), String(r.channels), number(r.rtf, 6),
      r.underruns.map(String.init) ?? "", String(r.chunkCount),
      number(r.rssMB, 3), number(r.peakRSSMB, 3), r.error ?? "", r.audioPath, r.chunksPath,
      r.startUptimeNs.map(String.init) ?? "", r.endUptimeNs.map(String.init) ?? "",
      number(r.footprintMB, 3), r.thermalState ?? "", r.deliveryMode ?? "",
    ]
  }

  public static func line(_ r: RunRecord) -> String {
    rowValues(r).map(escape).joined(separator: ",")
  }

  public static func ensureHeader(at url: URL) throws {
    let fm = FileManager.default
    if fm.fileExists(atPath: url.path) {
      let file = try FileHandle(forReadingFrom: url)
      defer { try? file.close() }
      let expected = Data((runHeader.joined(separator: ",") + "\n").utf8)
      guard try file.read(upToCount: expected.count) == expected else {
        throw CorpusError.message("CSV header differs, use a new output directory: \(url.path)")
      }
    } else {
      try FileManager.default.createDirectory(
        at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
      try (runHeader.map(escape).joined(separator: ",") + "\n").write(
        to: url, atomically: true, encoding: .utf8)
    }
  }

  public static func append(_ record: RunRecord, to url: URL) throws {
    try ensureHeader(at: url)
    let handle = try FileHandle(forWritingTo: url)
    defer { try? handle.close() }
    try handle.seekToEnd()
    if let data = (line(record) + "\n").data(using: .utf8) {
      try handle.write(contentsOf: data)
    }
  }

  /// RFC-4180-ish parser sufficient for our own CSV (quoted commas, quotes and newlines).
  public static func parse(_ text: String) -> [[String]] {
    var rows: [[String]] = []
    var row: [String] = []
    var field = ""
    var inQuotes = false
    var iterator = text.unicodeScalars.makeIterator()
    var pending: Unicode.Scalar? = nil
    func nextScalar() -> Unicode.Scalar? {
      if let p = pending {
        pending = nil
        return p
      }
      return iterator.next()
    }
    while let c = nextScalar() {
      if inQuotes {
        if c == "\"" {
          if let peek = nextScalar() {
            if peek == "\"" {
              field.append("\"")
            } else {
              inQuotes = false
              pending = peek
            }
          } else {
            inQuotes = false
          }
        } else {
          field.unicodeScalars.append(c)
        }
      } else {
        if c == "\"" {
          inQuotes = true
        } else if c == "," {
          row.append(field)
          field = ""
        } else if c == "\n" {
          row.append(field)
          field = ""
          if !(row.count == 1 && row[0].isEmpty) { rows.append(row) }
          row = []
        } else if c == "\r" {
          continue
        } else {
          field.unicodeScalars.append(c)
        }
      }
    }
    if !field.isEmpty || !row.isEmpty {
      row.append(field)
      if !(row.count == 1 && row[0].isEmpty) { rows.append(row) }
    }
    return rows
  }

  public static func read(_ url: URL) throws -> [[String]] {
    let text = try String(contentsOf: url, encoding: .utf8)
    return parse(text)
  }
}
