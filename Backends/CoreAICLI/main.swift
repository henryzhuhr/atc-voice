import BackendCoreAI
import Foundation
import VoiceBench

@main
struct CoreAICLI {
  static func main() async {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.isEmpty || args.contains("--help") || args.contains("-h") {
      print(
        """
        voice-bench-coreai — Apple Core AI (macOS 27+ / iOS 27+) probe & runner

        USAGE
          voice-bench-coreai --config <BenchmarkConfig.json> [--warmup-ids Z1,E1,Z4] [--rounds 5]
            One local backend per process. See tools/bench/compare.py for configuration examples.
          voice-bench-coreai --probe
          voice-bench-coreai --kokoro-scan <assets-dir> <requests.json> <new-output-dir>
          voice-bench-coreai --inspect <model.aimodel> [--compute auto|cpu|gpu|neuralEngine]
          voice-bench-coreai --smoke <model.aimodel> [--compute auto|cpu|gpu|neuralEngine] [--runs 5]
          voice-bench-coreai --kokoro-bench [--compute auto|cpu|gpu|neuralEngine] [--runs 5] [--out-dir <dir>]
          voice-bench-coreai --kokoro-stream-bench [--compute auto|cpu|gpu|neuralEngine] [--runs 5] [--out-dir <dir>]
          voice-bench-coreai --qwen3-bench [--compute auto|cpu|gpu|neuralEngine] [--runs 3] [--out-dir <dir>]
          voice-bench-coreai --cosyvoice2-bench [--compute auto|cpu|gpu|neuralEngine] [--runs 3] [--out-dir <dir>]
          voice-bench-coreai --cosyvoice3-bench [--compute auto|cpu|gpu|neuralEngine] [--runs 3] [--out-dir <dir>]
        """)
      return
    }

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]

    if args.first == "--kokoro-scan" {
      do {
        guard args.count == 4 else { throw CorpusError.message("Expected assets, requests and output") }
        try await scanKokoro(args[1], args[2], args[3])
      } catch {
        fputs("scan failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }
    if args.contains("--config") {
      do {
        try await runCampaign(args)
      } catch {
        fputs("campaign failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }

    if args.contains("--probe") {
      let report = CoreAIHardware.probe()
      let data = try! encoder.encode(report)
      print(String(data: data, encoding: .utf8)!)
      return
    }

    var compute: CoreAIComputePreference = .auto
    if let idx = args.firstIndex(of: "--compute"), idx + 1 < args.count {
      guard let parsed = CoreAIComputePreference(rawValue: args[idx + 1]) else {
        fputs(
          "Invalid --compute '\(args[idx + 1])'; allowed: \(CoreAIComputePreference.allowedList)\n",
          stderr)
        exit(2)
      }
      compute = parsed
    }

    var runs = 5
    if let idx = args.firstIndex(of: "--runs"), idx + 1 < args.count, let r = Int(args[idx + 1]) {
      runs = max(1, r)
    }

    if let idx = args.firstIndex(of: "--inspect"), idx + 1 < args.count {
      let url = URL(fileURLWithPath: args[idx + 1])
      do {
        let session = try await CoreAIModelSession.load(at: url, preference: compute)
        let info = session.inspect()
        let data = try encoder.encode(info)
        print(String(data: data, encoding: .utf8)!)
      } catch {
        fputs("inspect failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }

    if let idx = args.firstIndex(of: "--smoke"), idx + 1 < args.count {
      let url = URL(fileURLWithPath: args[idx + 1])
      do {
        let session = try await CoreAIModelSession.load(at: url, preference: compute)
        // 2400-sample phase ramp (0.1s @ 24kHz)
        let inputValues = (0..<2400).map { Float($0) / 2400.0 }
        let result = try await session.runFloatSmoke(
          inputValues: inputValues,
          inputShape: [1, 2400],
          runs: runs
        )
        let data = try encoder.encode(result)
        print(String(data: data, encoding: .utf8)!)
      } catch {
        fputs("smoke failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }

    if args.contains("--kokoro-bench") {
      var outDir: String? = nil
      if let idx = args.firstIndex(of: "--out-dir"), idx + 1 < args.count {
        outDir = args[idx + 1]
      }
      do {
        let backend = try await CoreAIKokoroBackend(preference: compute)
        // Warmup
        _ = try await backend.synthesize(text: "收到。", voice: "zm_yunxi")

        let cases: [(id: String, text: String, voice: String)] = [
          ("zh", "国航幺两三四，跑道洞九左，可以起飞。", "zm_yunxi"),
          (
            "en", "Air China one two three four, runway zero niner left, cleared for takeoff.",
            "am_michael"
          ),
        ]

        struct BenchEntry: Codable {
          let id: String
          let voice: String
          let specializeEncMs: Double
          let specializeDecMs: Double
          let encMsMedian: Double
          let decMsMedian: Double
          let totalMsMedian: Double
          let audioSec: Double
          let rtfMedian: Double
          let encBucket: Int
          let decBucket: Int
          let peakAbs: Float
          let allFinite: Bool
        }

        var entries: [BenchEntry] = []
        for c in cases {
          var encs: [Double] = []
          var decs: [Double] = []
          var totals: [Double] = []
          var lastSamples: [Float] = []
          var lastMetrics: CoreAIKokoroMetrics? = nil

          for _ in 0..<runs {
            let (samples, m) = try await backend.synthesize(text: c.text, voice: c.voice)
            encs.append(m.encMs)
            decs.append(m.decMs)
            totals.append(m.totalMs)
            lastSamples = samples
            lastMetrics = m
          }

          if let outDir, !lastSamples.isEmpty {
            let dirURL = URL(fileURLWithPath: outDir)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let wavURL = dirURL.appendingPathComponent("kokoro_\(compute.rawValue)_\(c.id).wav")
            try writePCM16WAV(samples: lastSamples, sampleRate: 24000, to: wavURL)
          }

          let m = lastMetrics!
          let mid = runs / 2
          let totalMed = totals.sorted()[mid]
          let rtfMed = m.audioSec > 0 ? (totalMed / 1000.0) / m.audioSec : 0
          entries.append(
            BenchEntry(
              id: c.id,
              voice: c.voice,
              specializeEncMs: m.specializeEncMs,
              specializeDecMs: m.specializeDecMs,
              encMsMedian: encs.sorted()[mid],
              decMsMedian: decs.sorted()[mid],
              totalMsMedian: totalMed,
              audioSec: m.audioSec,
              rtfMedian: rtfMed,
              encBucket: m.encBucket,
              decBucket: m.decBucket,
              peakAbs: m.peakAbs,
              allFinite: m.allFinite
            ))
        }

        let data = try encoder.encode(entries)
        print(String(data: data, encoding: .utf8)!)
      } catch {
        fputs("kokoro-bench failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }

    if args.contains("--kokoro-stream-bench") {
      var outDir: String? = nil
      if let idx = args.firstIndex(of: "--out-dir"), idx + 1 < args.count {
        outDir = args[idx + 1]
      }
      do {
        let backend = try await CoreAIKokoroBackend(preference: compute)
        _ = try await backend.synthesize(text: "收到。", voice: "zm_yunxi")

        let cases: [(id: String, text: String, voice: String)] = [
          ("zh", "国航幺两三四，跑道洞九左，可以起飞。", "zm_yunxi"),
          (
            "en",
            "Air China one two three four, contact tower on 118.1, runway zero niner left, cleared for takeoff.",
            "am_michael"
          ),
          ("zh_long", "国航幺两三四，北京塔台，地面风两七零度五米每秒，修正海压幺零幺三，跑道洞九左，可以起飞。离地后联系进近幺幺九点七。", "zm_yunxi"),
        ]

        struct StreamBenchEntry: Codable {
          let id: String
          let voice: String
          let clauseCount: Int
          let ttfaMsMedian: Double
          let totalMsMedian: Double
          let audioSec: Double
          let rtfMedian: Double
          let peakAbs: Float
          let allFinite: Bool
        }

        var entries: [StreamBenchEntry] = []
        for c in cases {
          var ttfas: [Double] = []
          var totals: [Double] = []
          var lastSamples: [Float] = []
          var lastMetrics: CoreAIKokoroStreamMetrics? = nil

          for _ in 0..<runs {
            var stitched: [Float] = []
            let m = try await backend.synthesizeStream(text: c.text, voice: c.voice) { chunk, _ in
              stitched.append(contentsOf: chunk)
              return true
            }
            ttfas.append(m.ttfaMs)
            totals.append(m.totalMs)
            lastSamples = stitched
            lastMetrics = m
          }

          if let outDir, !lastSamples.isEmpty {
            let dirURL = URL(fileURLWithPath: outDir)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let wavURL = dirURL.appendingPathComponent(
              "kokoro_stream_\(compute.rawValue)_\(c.id).wav")
            try writePCM16WAV(samples: lastSamples, sampleRate: 24000, to: wavURL)
          }

          let m = lastMetrics!
          let mid = runs / 2
          let totMed = totals.sorted()[mid]
          let rtfMed = m.audioSec > 0 ? (totMed / 1000.0) / m.audioSec : 0
          entries.append(
            StreamBenchEntry(
              id: c.id,
              voice: c.voice,
              clauseCount: m.clauseCount,
              ttfaMsMedian: ttfas.sorted()[mid],
              totalMsMedian: totMed,
              audioSec: m.audioSec,
              rtfMedian: rtfMed,
              peakAbs: m.peakAbs,
              allFinite: m.allFinite
            ))
        }

        let data = try encoder.encode(entries)
        print(String(data: data, encoding: .utf8)!)
      } catch {
        fputs("kokoro-stream-bench failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }

    if args.contains("--qwen3-bench") {
      var outDir: String? = nil
      if let idx = args.firstIndex(of: "--out-dir"), idx + 1 < args.count {
        outDir = args[idx + 1]
      }
      do {
        let backend = try await CoreAIQwen3Backend(preference: compute)
        _ = try await backend.synthesize(text: "收到。", speaker: "Uncle_Fu", language: "zh-CN")

        let cases: [(id: String, text: String, speaker: String, lang: String)] = [
          ("zh", "国航幺两三四，跑道洞九左，可以起飞。", "Uncle_Fu", "zh-CN"),
          (
            "en", "Air China one two three four, runway zero niner left, cleared for takeoff.",
            "Ryan", "en-US"
          ),
        ]

        struct BenchEntry: Codable {
          let id: String
          let speaker: String
          let specializeTalkerMs: Double
          let specializeCPMs: Double
          let specializeDecMs: Double
          let arFrames: Int
          let msPerFrameMedian: Double
          let speechDecMsMedian: Double
          let totalMsMedian: Double
          let audioSec: Double
          let rtfMedian: Double
          let peakAbs: Float
          let allFinite: Bool
        }

        var entries: [BenchEntry] = []
        for c in cases {
          var mpfList: [Double] = []
          var decList: [Double] = []
          var totList: [Double] = []
          var lastSamples: [Float] = []
          var lastMetrics: CoreAIQwen3Metrics? = nil

          for _ in 0..<runs {
            let (samples, m) = try await backend.synthesize(
              text: c.text, speaker: c.speaker, language: c.lang)
            mpfList.append(m.msPerFrame)
            decList.append(m.speechDecMs)
            totList.append(m.totalMs)
            lastSamples = samples
            lastMetrics = m
          }

          if let outDir, !lastSamples.isEmpty {
            let dirURL = URL(fileURLWithPath: outDir)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let wavURL = dirURL.appendingPathComponent("qwen3_\(compute.rawValue)_\(c.id).wav")
            try writePCM16WAV(samples: lastSamples, sampleRate: 24000, to: wavURL)
          }

          let m = lastMetrics!
          let mid = runs / 2
          let totMed = totList.sorted()[mid]
          let rtfMed = m.audioSec > 0 ? (totMed / 1000.0) / m.audioSec : 0
          entries.append(
            BenchEntry(
              id: c.id,
              speaker: c.speaker,
              specializeTalkerMs: m.specializeTalkerMs,
              specializeCPMs: m.specializeCPMs,
              specializeDecMs: m.specializeDecMs,
              arFrames: m.arFrames,
              msPerFrameMedian: mpfList.sorted()[mid],
              speechDecMsMedian: decList.sorted()[mid],
              totalMsMedian: totMed,
              audioSec: m.audioSec,
              rtfMedian: rtfMed,
              peakAbs: m.peakAbs,
              allFinite: m.allFinite
            ))
        }

        let data = try encoder.encode(entries)
        print(String(data: data, encoding: .utf8)!)
      } catch {
        fputs("qwen3-bench failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }

    if args.contains("--cosyvoice2-bench") || args.contains("--cosyvoice3-bench") {
      let ver: CosyVoiceVersion = args.contains("--cosyvoice3-bench") ? .v3 : .v2
      var outDir: String? = nil
      if let idx = args.firstIndex(of: "--out-dir"), idx + 1 < args.count {
        outDir = args[idx + 1]
      }
      do {
        let backend = try await CoreAICosyVoiceBackend(version: ver, preference: compute)
        _ = try await backend.synthesize(text: "收到。", voice: "zh_male")

        let cases: [(id: String, text: String, voice: String)] = [
          ("zh", "国航幺两三四，跑道洞九左，可以起飞。", "zh_male"),
          (
            "en", "Air China one two three four, runway zero niner left, cleared for takeoff.",
            "en_male"
          ),
        ]

        struct BenchEntry: Codable {
          let id: String
          let version: Int
          let voice: String
          let specializeLlmMs: Double
          let specializeFlowEncMs: Double
          let specializeFlowEstMs: Double
          let specializeHiftMs: Double
          let llmPrefillMsMedian: Double
          let llmArMsMedian: Double
          let arTokens: Int
          let msPerTokenMedian: Double
          let flowMsMedian: Double
          let hiftMsMedian: Double
          let totalMsMedian: Double
          let audioSec: Double
          let rtfMedian: Double
          let peakAbs: Float
          let allFinite: Bool
        }

        var entries: [BenchEntry] = []
        for c in cases {
          var prefillList: [Double] = []
          var arList: [Double] = []
          var mptList: [Double] = []
          var flowList: [Double] = []
          var hiftList: [Double] = []
          var totList: [Double] = []
          var lastSamples: [Float] = []
          var lastMetrics: CoreAICosyVoiceMetrics? = nil

          for _ in 0..<runs {
            let (samples, m) = try await backend.synthesize(text: c.text, voice: c.voice)
            prefillList.append(m.llmPrefillMs)
            arList.append(m.llmArMs)
            mptList.append(m.msPerToken)
            flowList.append(m.flowMs)
            hiftList.append(m.hiftMs)
            totList.append(m.totalMs)
            lastSamples = samples
            lastMetrics = m
          }

          if let outDir, !lastSamples.isEmpty {
            let dirURL = URL(fileURLWithPath: outDir)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let wavURL = dirURL.appendingPathComponent(
              "cosyvoice\(ver.rawValue)_\(compute.rawValue)_\(c.id).wav")
            try writePCM16WAV(samples: lastSamples, sampleRate: 24000, to: wavURL)
          }

          let m = lastMetrics!
          let mid = runs / 2
          let totMed = totList.sorted()[mid]
          let rtfMed = m.audioSec > 0 ? (totMed / 1000.0) / m.audioSec : 0
          entries.append(
            BenchEntry(
              id: c.id,
              version: ver.rawValue,
              voice: c.voice,
              specializeLlmMs: m.specializeLlmMs,
              specializeFlowEncMs: m.specializeFlowEncMs,
              specializeFlowEstMs: m.specializeFlowEstMs,
              specializeHiftMs: m.specializeHiftMs,
              llmPrefillMsMedian: prefillList.sorted()[mid],
              llmArMsMedian: arList.sorted()[mid],
              arTokens: m.arTokens,
              msPerTokenMedian: mptList.sorted()[mid],
              flowMsMedian: flowList.sorted()[mid],
              hiftMsMedian: hiftList.sorted()[mid],
              totalMsMedian: totMed,
              audioSec: m.audioSec,
              rtfMedian: rtfMed,
              peakAbs: m.peakAbs,
              allFinite: m.allFinite
            ))
        }

        let data = try encoder.encode(entries)
        print(String(data: data, encoding: .utf8)!)
      } catch {
        fputs("cosyvoice\(ver.rawValue)-bench failed: \(error)\n", stderr)
        exit(1)
      }
      return
    }

    fputs("Unknown arguments. Pass --help for usage.\n", stderr)
    exit(2)
  }
}

/// For input inspection, screening and A/B/A reload checks. The ordinary
/// benchmark remains the only source of end-to-end performance numbers.
private func scanKokoro(_ assets: String, _ requests: String, _ output: String) async throws {
  struct Item: Decodable {
    let id: String
    let text: String
    let lang: String
    let voice: String?
    let speed: Float?
  }
  let inputs = try JSONDecoder().decode(
    [Item].self, from: Data(contentsOf: URL(fileURLWithPath: requests)))
  guard !inputs.isEmpty, Set(inputs.map(\.id)).count == inputs.count,
    inputs.allSatisfy({ item in
      !item.id.isEmpty && item.id.allSatisfy { $0.isLetter || $0.isNumber || "_-".contains($0) }
        && ["zh-CN", "en-US"].contains(item.lang)
    })
  else { throw CorpusError.message("Invalid scan items") }
  let root = URL(fileURLWithPath: assets, isDirectory: true)
  let dir = URL(fileURLWithPath: output, isDirectory: true)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
  let vocab = root.appendingPathComponent("kokoro_vocab.json")
  let g2p = try CoreAIKokoroPhonemizer(
    vocabURL: vocab, lexicons: .local(root), pronunciation: .sandhi)
  var backend: CoreAIKokoroBackend?
  if inputs.contains(where: { $0.voice != nil }) {
    backend = try await CoreAIKokoroBackend(
      encoderPath: root.appendingPathComponent("kokoro_encoder.aimodel").path,
      decoderPath: root.appendingPathComponent("kokoro_decoder.aimodel").path,
      voicesDir: root.appendingPathComponent("kokoro_voices").path, vocabURL: vocab,
      lexicons: .local(root), styleRow: .official, preference: .cpu, pronunciation: .sandhi,
      segmentation: .whole, trimSilence: false)
  }
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.sortedKeys]
  var failures = 0
  for item in inputs {
    let base = dir.appendingPathComponent(item.id)
    do {
      if let voice = item.voice, let backend {
        let (pcm, metrics) = try await backend.synthesize(
          text: item.text, voice: voice, speed: item.speed ?? 1, language: item.lang)
        try writePCM16WAV(samples: pcm, sampleRate: 24000, to: base.appendingPathExtension("wav"))
        try encoder.encode(metrics).write(to: base.appendingPathExtension("json"), options: .atomic)
      } else {
        let report = g2p.analyze(item.text, language: item.lang)
        try encoder.encode(report).write(to: base.appendingPathExtension("json"), options: .atomic)
        if !report.unknownWords.isEmpty || !report.unknownPhonemes.isEmpty {
          throw CorpusError.message("Unknown words or phones for \(item.id)")
        }
      }
    } catch {
      failures += 1
      try String(describing: error).write(
        to: base.appendingPathExtension("error"), atomically: true, encoding: .utf8)
    }
  }
  print("Scanned \(inputs.count) items with \(failures) failures")
  if failures > 0 { throw CorpusError.message("Inspect .error files") }
}

private func writePCM16WAV(samples: [Float], sampleRate: Int, to url: URL) throws {
  var data = Data()
  let numChannels: UInt16 = 1
  let bitsPerSample: UInt16 = 16
  let dataSize = UInt32(samples.count * 2)
  let chunkSize = 36 + dataSize
  let byteRate = UInt32(sampleRate) * UInt32(numChannels) * UInt32(bitsPerSample / 8)
  let blockAlign = numChannels * (bitsPerSample / 8)

  data.append(contentsOf: "RIFF".utf8)
  withUnsafeBytes(of: chunkSize.littleEndian) { data.append(contentsOf: $0) }
  data.append(contentsOf: "WAVEfmt ".utf8)
  withUnsafeBytes(of: UInt32(16).littleEndian) { data.append(contentsOf: $0) }
  withUnsafeBytes(of: UInt16(1).littleEndian) { data.append(contentsOf: $0) }
  withUnsafeBytes(of: numChannels.littleEndian) { data.append(contentsOf: $0) }
  withUnsafeBytes(of: UInt32(sampleRate).littleEndian) { data.append(contentsOf: $0) }
  withUnsafeBytes(of: byteRate.littleEndian) { data.append(contentsOf: $0) }
  withUnsafeBytes(of: blockAlign.littleEndian) { data.append(contentsOf: $0) }
  withUnsafeBytes(of: bitsPerSample.littleEndian) { data.append(contentsOf: $0) }
  data.append(contentsOf: "data".utf8)
  withUnsafeBytes(of: dataSize.littleEndian) { data.append(contentsOf: $0) }
  for s in samples {
    let clamped = max(-1.0, min(1.0, s))
    let q = Int16((clamped * 32767.0).rounded())
    withUnsafeBytes(of: q.littleEndian) { data.append(contentsOf: $0) }
  }
  try data.write(to: url, options: .atomic)
}

// Keep command parsing and per-utterance diagnostic files outside the inference graph.
private struct MeasuredBackend: SpeechBackend, BenchmarkDiagnostics {
  let engine: any SpeechBackend
  let metadata: [String: String]

  func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void) async throws {
    try await engine.generate(request, emit: emit)
  }

  func encodeLastMeasurement() throws -> Data? {
    let encoder = JSONEncoder()
    encoder.nonConformingFloatEncodingStrategy = .convertToString(
      positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
    if let k = engine as? CoreAIKokoroBackend { return try encoder.encode(k.lastMetrics) }
    if let c = engine as? CoreAICosyVoiceBackend { return try encoder.encode(c.lastMetrics) }
    if let q = engine as? CoreAIQwen3Backend { return try encoder.encode(q.lastMetrics) }
    return nil
  }
}

private func makeCoreAI(_ p: [String: String], stream: Bool) async throws -> MeasuredBackend {
  func read<T: LosslessStringConvertible>(_ key: String, _ fallback: T) throws -> T {
    guard let string = p[key] else { return fallback }
    guard let value = T(string) else { throw CorpusError.message("Invalid value for \(key)") }
    return value
  }
  func preference(_ key: String) throws -> CoreAIComputePreference? {
    guard let string = p[key] else { return nil }
    guard let value = CoreAIComputePreference(rawValue: string) else {
      throw CorpusError.message("Invalid compute preference for \(key)")
    }
    return value
  }
  func check(_ extra: Set<String>) throws {
    let unknown = Set(p.keys).subtracting(["model", "voice", "compute", "revision"]).subtracting(
      extra)
    if !unknown.isEmpty { throw CorpusError.message("Unknown backend keys: \(unknown.sorted())") }
  }
  guard let voice = p["voice"], !voice.isEmpty else {
    throw CorpusError.message("Choose one voice for the entire run")
  }
  let device = try preference("compute") ?? .auto
  let engine: any SpeechBackend
  let model = p["model"] ?? ""
  switch model {
  case "kokoro":
    try check([
      "decoder", "encoder_path", "decoder_path", "segmentation", "pronunciation",
      "trim", "padding", "speed", "assets_dir", "style_row",
    ])
    guard let segmentation = CoreAIKokoroSegmentation(rawValue: p["segmentation"] ?? "automatic"),
      let phonetics = CoreAIKokoroPronunciation(rawValue: p["pronunciation"] ?? "atc"),
      !stream || segmentation != .whole
    else { throw CorpusError.message("Invalid Kokoro pronunciation or segmentation for mode") }
    let root = p["assets_dir"].map { URL(fileURLWithPath: $0, isDirectory: true) }
    guard root == nil || (p["encoder_path"] == nil && p["decoder_path"] == nil),
      let row = CoreAIKokoroStyleRow(rawValue: p["style_row"] ?? "legacy")
    else { throw CorpusError.message("Use a single Kokoro asset directory and legacy|official style_row") }
    let base = root ?? URL(fileURLWithPath: ".local/coreai")
    engine = try await CoreAIKokoroBackend(
      encoderPath: p["encoder_path"] ?? base.appendingPathComponent("kokoro_encoder.aimodel").path,
      decoderPath: p["decoder_path"] ?? base.appendingPathComponent("kokoro_decoder.aimodel").path,
      voicesDir: base.appendingPathComponent("kokoro_voices").path,
      vocabURL: base.appendingPathComponent("kokoro_vocab.json"),
      lexicons: root.map { .local($0) } ?? .benchmark, styleRow: row,
      preference: device, decoderPreference: preference("decoder"), voice: voice,
      pronunciation: phonetics, segmentation: segmentation, trimSilence: read("trim", true),
      decoderPadding: read("padding", 0), requestSpeed: read("speed", 1))
  case "qwen3":
    try check([
      "base_dir", "temperature", "top_k", "penalty", "max_tokens", "talker", "predictor", "decoder",
      "trace_codes",
    ])
    guard !stream else { throw CorpusError.message("Use MLX for native Qwen3 streaming") }
    engine = try await CoreAIQwen3Backend(
      baseDir: p["base_dir"] ?? ".local/coreai/qwen3-v3-mixed", preference: device, speaker: voice,
      temperature: read("temperature", 0), topK: read("top_k", 50),
      repetitionPenalty: read("penalty", 1.05), maxTokens: read("max_tokens", 128),
      talkerPreference: preference("talker"), predictorPreference: preference("predictor"),
      decoderPreference: preference("decoder"), traceCodes: read("trace_codes", false))
  case "cosyvoice2", "cosyvoice3":
    try check([
      "base_dir", "refs_dir", "steps", "llm", "flow_enc", "flow_est", "hift", "chunk_tokens", "chunk_policy", "prefill_block", "sampler",
    ])
    guard let refs = p["refs_dir"], !refs.isEmpty else {
      throw CorpusError.message("Select an independent reference directory")
    }
    engine = try await CoreAICosyVoiceBackend(
      version: model == "cosyvoice2" ? .v2 : .v3, baseDir: p["base_dir"], refsDir: refs,
      preference: device, voice: voice, flowSteps: read("steps", 10),
      llmPreference: preference("llm"), flowEncPreference: preference("flow_enc"),
      flowEstPreference: preference("flow_est"), hiftPreference: preference("hift"),
      chunkTokens: read("chunk_tokens", 25), chunkPolicy: p["chunk_policy"] ?? "fixed",
      prefillBlock: read("prefill_block", 1),
      sampler: p["sampler"] ?? "sort")
  default:
    throw CorpusError.message("Unknown Core AI model: \(model)")
  }
  var meta = engine.metadata
  meta["model_id"] = meta["model"] ?? model
  meta["model_revision"] = p["revision"] ?? "local"
  meta["voice"] = voice
  return MeasuredBackend(engine: engine, metadata: meta)
}

private func runCampaign(_ args: [String]) async throws {
  guard args.count.isMultiple(of: 2) else {
    throw CorpusError.message("Expected option/value pairs")
  }
  var opts: [String: String] = [:]
  for i in stride(from: 0, to: args.count, by: 2) {
    guard ["--config", "--warmup-ids", "--rounds"].contains(args[i]), opts[args[i]] == nil else {
      throw CorpusError.message("Unexpected campaign option: \(args[i])")
    }
    opts[args[i]] = args[i + 1]
  }
  guard let file = opts["--config"], let rounds = Int(opts["--rounds"] ?? "1"), rounds > 0 else {
    throw CorpusError.message("Expected --config and positive --rounds")
  }
  let cfg = try JSONDecoder().decode(
    BenchmarkConfig.self, from: Data(contentsOf: URL(fileURLWithPath: file)))
  guard cfg.backendName == "coreai", !cfg.simulated, cfg.attempt > 0, cfg.timeoutSeconds.isFinite,
    cfg.timeoutSeconds > 0, cfg.timeoutSeconds <= 3600,
    !FileManager.default.fileExists(atPath: cfg.outputDir + "/sentences.csv")
  else { throw CorpusError.message("Invalid Core AI config or output directory already used") }
  let backend = try await makeCoreAI(cfg.backendConfig, stream: cfg.stream)
  let factory: BackendFactory = { _ in backend }
  if let warm = opts["--warmup-ids"] {
    var w = cfg
    w.phase = "warmup"
    w.attempt = 0
    w.sampleIDs = warm.split(separator: ",").map(String.init)
    guard !(w.sampleIDs ?? []).isEmpty else { throw CorpusError.message("Empty warmup") }
    let summary = try await Benchmark.execute(factory, config: w)
    guard summary.failed == 0 else { throw CorpusError.message("Warmup failed") }
  }
  for i in 0..<rounds {
    var c = cfg
    c.round += i
    let summary = try await Benchmark.execute(factory, config: c)
    print(String(decoding: try JSONEncoder().encode(summary), as: UTF8.self))
    guard summary.failed == 0 else { throw CorpusError.message("Run contains failed utterances") }
  }
}
