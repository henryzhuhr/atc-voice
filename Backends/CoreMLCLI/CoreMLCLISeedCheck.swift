import BackendCoreML
import CryptoKit
import Foundation
import VoiceBench

extension VoiceBenchCoreMLCLI {
  static func runSeedCheck(_ args: [String], enteredUptime: UInt64, enteredAt: Date) async {
    let parsed = parse(args, multiKeys: ["backend-config"])
    if parsed.options["help"] != nil {
      printUsage()
      return
    }
    let allowed: Set<String> = [
      "corpus", "ids", "seeds", "out", "timeout", "lang-override", "backend-config",
    ]
    let unknown = Set(parsed.options.keys).subtracting(allowed)
    if !unknown.isEmpty {
      fail(
        "seedcheck: unknown option(s): \(unknown.sorted().map { "--\($0)" }.joined(separator: ", "))"
      )
    }
    let corpusPath = parsed.options["corpus"] ?? "Resources/corpus.v1.json"
    let ids = (parsed.options["ids"] ?? "Z1").split(separator: ",").map { String($0) }
    let seedsRaw = (parsed.options["seeds"] ?? "42,42,7").split(separator: ",").map { String($0) }
    let seeds: [UInt64] = seedsRaw.compactMap { UInt64($0) }
    guard seeds.count == seedsRaw.count, !seeds.isEmpty else {
      fail(
        "seedcheck: --seeds expects comma-separated unsigned integers, got '\(parsed.options["seeds"] ?? "")'"
      )
    }
    let timeout = Double(parsed.options["timeout"] ?? "120") ?? 120
    let langOverride = parsed.options["lang-override"]
    let outDir = parsed.options["out"]
    let backendConfigDict = backendConfig(from: parsed.multi["backend-config"] ?? [])

    let corpus: Corpus
    do { corpus = try Corpus.load(path: corpusPath) } catch { fail("seedcheck: \(error)", code: 1) }
    let entries: [CorpusEntry]
    do { entries = try corpus.select(ids: ids) } catch { fail("seedcheck: \(error)", code: 1) }

    let startedAt = iso8601(Date())
    let backend: any SpeechBackend
    do {
      backend = try await CoreMLBackendFactory.make(backendConfigDict)
    } catch {
      fail("seedcheck: backend load failed: \(error)", code: 1)
    }
    let cliToReady = Double(DispatchTime.now().uptimeNanoseconds &- enteredUptime) / 1_000_000_000.0

    var outEntries: [SeedCheckEntry] = []
    if let outDir {
      try? FileManager.default.createDirectory(
        at: URL(fileURLWithPath: outDir, isDirectory: true)
          .appendingPathComponent("audio", isDirectory: true), withIntermediateDirectories: true)
    }
    for entry in entries {
      let lang = langOverride ?? entry.lang
      for (index, seed) in seeds.enumerated() {
        let request = Request(id: entry.id, lang: lang, text: entry.text, seed: seed, stream: false)
        let collector = SampleCollector()
        let start = DispatchTime.now().uptimeNanoseconds
        var status = "ok"
        var errorMessage: String?
        do {
          try await withTimeout(seconds: timeout) {
            try await backend.generate(request) { chunk, sampleRate in
              collector.append(
                chunk, sampleRate: sampleRate,
                arrivalMs: Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0)
            }
          }
        } catch is SeedCheckTimeout {
          status = "timeout"
          errorMessage = "timeout after \(timeout)s"
        } catch {
          status = "error"
          errorMessage = String(describing: error)
        }
        let totalMs = Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
        let snapshot = collector.snapshot()
        var wavPath: String?
        var digest: String?
        var notes: [String] = []
        if !snapshot.samples.isEmpty {
          guard snapshot.sampleRates.count == 1, let sr = snapshot.sampleRates.first, sr > 0 else {
            status = "invalid_sample_rate"
            notes.append("sample rates changed or invalid: \(snapshot.sampleRates.sorted())")
            outEntries.append(
              SeedCheckEntry(
                sample_id: entry.id, lang: lang, text: entry.text, seed: seed, run_index: index,
                status: status, error: errorMessage, samples: snapshot.samples.count,
                sample_rate: snapshot.sampleRates.first ?? 0, chunk_count: snapshot.chunkCount,
                total_ms: totalMs, first_emit_ms: snapshot.firstEmitMs, audio_sha256: nil,
                wav: nil, notes: notes))
            continue
          }
          digest = floatSampleSHA256(snapshot.samples)
          if let outDir {
            let rel = "audio/\(entry.id)-seed\(seed)-run\(index).wav"
            let url = URL(fileURLWithPath: outDir, isDirectory: true).appendingPathComponent(rel)
            do {
              try WAVWriter.write(samples: snapshot.samples, sampleRate: sr, to: url)
              wavPath = rel
            } catch {
              notes.append("wav write failed: \(error)")
            }
          }
        } else if status == "ok" {
          status = "empty"
          notes.append("no samples emitted")
        }
        outEntries.append(
          SeedCheckEntry(
            sample_id: entry.id, lang: lang, text: entry.text, seed: seed, run_index: index,
            status: status, error: errorMessage, samples: snapshot.samples.count,
            sample_rate: snapshot.sampleRates.first ?? 0, chunk_count: snapshot.chunkCount,
            total_ms: totalMs, first_emit_ms: snapshot.firstEmitMs, audio_sha256: digest,
            wav: wavPath, notes: notes))
      }
    }

    // Reproducibility checks for each sample:
    //  - same seed, repeated runs -> identical sample count + SHA-256;
    //  - different seeds -> at least one differing SHA-256.
    var sameSeedOK = true
    var sameSeedDetails: [String] = []
    var differentSeedOK = true
    var differentSeedDetails: [String] = []
    var sawRepeated = false
    var sawDifferent = false
    for id in ids {
      let rows = outEntries.filter {
        $0.sample_id == id && $0.status == "ok" && $0.audio_sha256 != nil
      }
      let grouped = Dictionary(grouping: rows, by: { $0.seed })
      for (seed, group) in grouped.sorted(by: { $0.key < $1.key }) where group.count > 1 {
        sawRepeated = true
        let unique = Set(group.map { "\($0.samples):\($0.audio_sha256 ?? "")" })
        let ok = unique.count == 1
        if !ok { sameSeedOK = false }
        sameSeedDetails.append("\(id) seed=\(seed) runs=\(group.count) identical=\(ok)")
      }
      let distinct = grouped.sorted(by: { $0.key < $1.key }).compactMap { $0.value.first }
      if distinct.count > 1 {
        sawDifferent = true
        let hashes = Set(distinct.map { $0.audio_sha256 ?? "" })
        let ok = hashes.count == distinct.count
        if !ok { differentSeedOK = false }
        differentSeedDetails.append(
          "\(id) seeds=\(distinct.map { String($0.seed) }.joined(separator: ",")) distinctHashes=\(hashes.count)/\(distinct.count)"
        )
      }
    }
    let errorRows = outEntries.filter { $0.status != "ok" }
    var checks: [String: String] = [
      "same_seed_identical": sawRepeated ? String(sameSeedOK) : "not_tested",
      "same_seed_details": sameSeedDetails.joined(separator: "; "),
      "different_seed_changes_audio": sawDifferent ? String(differentSeedOK) : "not_tested",
      "different_seed_details": differentSeedDetails.joined(separator: "; "),
      "error_entries": String(errorRows.count),
      "all_ok": String(errorRows.isEmpty),
    ]
    if let firstError = errorRows.first?.error { checks["first_error"] = firstError }
    let report = SeedCheckReport(
      started_at: startedAt,
      finished_at: iso8601(Date()),
      command: CommandLine.arguments,
      corpus: corpusPath,
      ids: ids,
      seeds: seeds,
      lang_override: langOverride,
      backend_metadata: backend.metadata,
      cli_to_backend_ready_seconds: cliToReady,
      entries: outEntries,
      checks: checks
    )
    if let outDir {
      do {
        try writeJSON(
          report,
          to: URL(fileURLWithPath: outDir, isDirectory: true).appendingPathComponent(
            "seedcheck.json"))
        let startup = makeStartupRecord(
          enteredUptime: enteredUptime, enteredAt: enteredAt,
          metadata: backend.metadata, outcome: "seedcheck", error: nil,
          config: nil, outDir: outDir)
        try writeJSON(
          startup,
          to: URL(fileURLWithPath: outDir, isDirectory: true).appendingPathComponent("startup.json")
        )
      } catch {
        logErr("[coreml] warning: could not write seedcheck output: \(error)")
      }
    }
    printJSON(report)
    exit(0)
  }
}
