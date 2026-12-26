import BackendCoreAI
import Foundation

@main
struct CoreAICLI {
  static func main() async {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.isEmpty || args.contains("--help") || args.contains("-h") {
      print(
        """
        voice-bench-coreai — Apple Core AI (macOS 27+ / iOS 27+) probe & runner

        USAGE
          voice-bench-coreai --probe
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
          ("en", "Air China one two three four, runway zero niner left, cleared for takeoff.", "am_michael"),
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
          ("en", "Air China one two three four, contact tower on 118.1, runway zero niner left, cleared for takeoff.", "am_michael"),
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
            let wavURL = dirURL.appendingPathComponent("kokoro_stream_\(compute.rawValue)_\(c.id).wav")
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
          ("en", "Air China one two three four, runway zero niner left, cleared for takeoff.", "Ryan", "en-US"),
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
            let (samples, m) = try await backend.synthesize(text: c.text, speaker: c.speaker, language: c.lang)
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
          ("en", "Air China one two three four, runway zero niner left, cleared for takeoff.", "en_male"),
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
            let wavURL = dirURL.appendingPathComponent("cosyvoice\(ver.rawValue)_\(compute.rawValue)_\(c.id).wav")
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
