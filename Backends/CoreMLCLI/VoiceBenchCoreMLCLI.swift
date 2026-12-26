import BackendCoreML
import CryptoKit
import Foundation
import VoiceBench

// MARK: - Entry point

@main
struct VoiceBenchCoreMLCLI {
  static func main() async {
    let enteredUptime = DispatchTime.now().uptimeNanoseconds
    let enteredAt = Date()
    var args = Array(CommandLine.arguments.dropFirst())

    if args.first == "replay-decoder" {
      await runDecoderReplay(Array(args.dropFirst()))
      return
    }
    if args.first == "seedcheck" {
      await runSeedCheck(
        Array(args.dropFirst()), enteredUptime: enteredUptime, enteredAt: enteredAt)
      return
    }
    if args.first == "summarize" {
      await runSummarize(Array(args.dropFirst()))
      return
    }
    if args.first == "run" {
      args.removeFirst()
    }
    if args.contains("--help") || args.contains("-h") || args.first == "help" {
      printUsage()
      return
    }
    if args.isEmpty {
      printUsage()
      exit(2)
    }
    if let first = args.first, !first.hasPrefix("--"), first != "help" {
      fail("unknown command: \(first). Run --help.")
    }
    await runBenchmark(args, enteredUptime: enteredUptime, enteredAt: enteredAt)
  }

  static func runDecoderReplay(_ args: [String]) async {
    if args.contains("--help") || args.contains("-h") {
      printUsage()
      return
    }
    let keys: Set<String> = ["startup", "compute", "mode", "rounds", "out"]
    let parsed = parse(args, multiKeys: keys)
    let options = parsed.multi.compactMapValues { $0.first }
    guard parsed.options.isEmpty, parsed.multi.values.allSatisfy({ $0.count == 1 }),
      let path = options["startup"], !path.isEmpty, path != "true",
      let compute = CoreMLComputeSetting(rawValue: options["compute"] ?? ""),
      let mode = CoreMLSpeechDecoderModeSetting(rawValue: options["mode"] ?? ""),
      let rounds = Int(options["rounds"] ?? ""), rounds > 0,
      let dir = options["out"], !dir.isEmpty, dir != "true", !parsed.positionals.isEmpty
    else {
      fail("replay-decoder requires --startup, --compute, --mode, --rounds, --out and metrics files. Run --help.")
    }
    let out = URL(fileURLWithPath: dir, isDirectory: true)
    do {
      let report = try await DecoderReplay.run(
        startup: URL(fileURLWithPath: path), compute: compute, mode: mode, rounds: rounds, out: out,
        sources: parsed.positionals.map { URL(fileURLWithPath: $0) })
      try writeJSON(report, to: out.appending(path: "replay.json"))
      printJSON(report)
    } catch {
      fail("replay-decoder failed: \(error)", code: 1)
    }
  }

  static func runSummarize(_ args: [String]) async {
    let parsed = parse(args, multiKeys: [])
    guard let csv = parsed.options["csv"] else {
      fail("summarize requires --csv <sentences.csv>")
    }
    do {
      let records = try Summary.records(fromCSV: URL(fileURLWithPath: csv))
      let groups = Summary.summarize(records)
      if let out = parsed.options["out"] {
        try writeJSON(groups, to: URL(fileURLWithPath: out))
      }
      printJSON(groups)
      exit(0)
    } catch {
      fail("summarize failed: \(error)", code: 1)
    }
  }

  static func printUsage() {
    print(
      """
      voice-bench-coreml — Core ML / TTSKit backend for the ATC voice benchmark

      USAGE
        voice-bench-coreml run [options]          Run one frozen configuration (calls Benchmark.execute)
        voice-bench-coreml --download-only [...]  Download/validate weights + tokenizer and write a SHA-256 receipt
        voice-bench-coreml --preload-only [...]   Load the backend only (load/prewarm timing, no generation)
        voice-bench-coreml seedcheck [options]    Re-run one sample with several Request.seed values in one process
        voice-bench-coreml summarize --csv <file> [--out summary.json]
        voice-bench-coreml replay-decoder --startup <startup.json> --compute <\(CoreMLComputeSetting.allowedList)>
          --mode <latency|throughput> --rounds <n> --out <fresh-dir> <sample.metrics.json> [...]
          Replay the first 60 complete frames of each EOS-confirmed trace after one discarded pass.
          Decoder only. Timing excludes cache construction. Writes replay.json and round-0 mono Float32 LE PCM.

      RUN OPTIONS (same names/semantics as voice-bench)
        --config <config.json>           Start from a full BenchmarkConfig JSON file
        --run-id <id>                    Run identifier (default: run-<timestamp>)
        --config-id <id>                 Configuration identifier
        --out <dir>                      Output directory (default: results/runs/<run-id>; prescreen uses results/screen/coreml/<run-id>)
        --corpus <path>                  Corpus JSON (default: Resources/corpus.v1.json)
        --phase <cold|warmup|prescreen|formal|alternating|sustained>   Phase (default: formal)
        --round <n>                      Round index (default: 0)
        --attempt <n>                    Attempt index (default: 1)
        --seed-group <fixed|variable|explicit>   Seed derivation (default: fixed)
        --seed <n>                       Explicit seed when seed-group=explicit
        --stream / --no-stream           Request native streaming measurement (default: whole-sentence)
        --timeout <seconds>              Per-sentence timeout (default: 60)
        --backend <coreml|coreml-ttskit> Backend name (default: coreml)
        --backend-config <key=value>     Backend option, repeatable (see Backends/CoreML/README.md)
        --load-condition <none|render>   Load condition tag
        --ids <Z1,E1,...>                Ordered sample list (default: whole corpus)
        --warmup-ids <Z1,E1,...>         Optional phase=warmup pass in the same process on the same loaded backend,
                                         written to the same output dir (same stream/seed-group/timeout; round/attempt
                                         = first formal round); excluded from formal counts, kept in sentences.csv
        --rounds <n>                     Run n rounds (round = --round + 0..n-1) in one process on the same backend
                                         (default: 1; stdout is a single RunSummary unless warmup/rounds are used)
        --inter-round-sleep-ms <ms>      Sleep between warmup→round0 and between rounds (default: 0)

      MODEL PREPARATION
        --download-only                  Download model + tokenizer via TTSKit, hash files, write revision markers; exits after receipt
        --manifest <path>                With --download-only: also write the JSON receipt to this path
        --preload-only                   Build the backend (verify cache, load, prewarm, prompt caches) and print timing JSON; no generation

      SEEDCHECK OPTIONS
        --corpus <path> --ids <Z1> --seeds <42,42,7> --out <dir> [--lang-override ja-JP] [--timeout 120] [--backend-config k=v]

      ENVIRONMENT
        The backend never downloads during `run`: run --download-only first. stdout carries only JSON;
        progress/load logs go to stderr. `startup.json` is written into the output directory with
        load/prewarm/prompt-cache timings and the process age at backend-ready.
      """)
  }

  // MARK: Argument parsing (VoiceCLI-compatible)

  struct Parsed {
    var options: [String: String] = [:]
    var multi: [String: [String]] = [:]
    var positionals: [String] = []
  }

  static func parse(_ args: [String], multiKeys: Set<String>) -> Parsed {
    var result = Parsed()
    var i = 0
    while i < args.count {
      let arg = args[i]
      if arg.hasPrefix("--") {
        let key = String(arg.dropFirst(2))
        var value = "true"
        if i + 1 < args.count && !args[i + 1].hasPrefix("--") {
          value = args[i + 1]
          i += 1
        }
        if multiKeys.contains(key) {
          result.multi[key, default: []].append(value)
        } else {
          result.options[key] = value
        }
      } else {
        result.positionals.append(arg)
      }
      i += 1
    }
    return result
  }

  static let runOptionKeys: Set<String> = [
    "config", "run-id", "config-id", "out", "corpus", "phase", "round", "attempt",
    "seed-group", "seed", "stream", "no-stream", "timeout", "backend", "load-condition",
    "ids", "download-only", "preload-only", "manifest",
    "warmup-ids", "rounds", "inter-round-sleep-ms",
  ]

  static func fail(_ message: String, code: Int32 = 2) -> Never {
    logErr("voice-bench-coreml: \(message)")
    exit(code)
  }

  static func logErr(_ message: String) {
    if let data = (message + "\n").data(using: .utf8) {
      FileHandle.standardError.write(data)
    }
  }

  static func printJSON<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    if let data = try? encoder.encode(value), let text = String(data: data, encoding: .utf8) {
      print(text)
    } else {
      print("{\"error\":\"failed to encode output\"}")
    }
  }

  static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    let data = try encoder.encode(value)
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: url, options: .atomic)
  }

  /// Parses repeated `--backend-config key=value` items; duplicates are rejected explicitly.
  static func backendConfig(from items: [String], base: [String: String] = [:]) -> [String: String]
  {
    var out = base
    for item in items {
      guard let eq = item.firstIndex(of: "=") else {
        fail("--backend-config expects key=value, got '\(item)'")
      }
      let key = String(item[..<eq]).trimmingCharacters(in: .whitespacesAndNewlines)
      let value = String(item[item.index(after: eq)...]).trimmingCharacters(
        in: .whitespacesAndNewlines)
      guard !key.isEmpty, !value.isEmpty else {
        fail("--backend-config expects non-empty key=value, got '\(item)'")
      }
      out[key] = value
    }
    return out
  }

  static func iso8601(_ date: Date) -> String {
    ISO8601DateFormatter().string(from: date)
  }

  static let startupMetadataKeys: [String] = [
    "backend", "model_id", "model_revision", "voice", "sample_rate", "streaming",
    "compute_units", "compute_units_effective", "speech_decoder_mode", "multi_code_decoder_mode",
    "prompt_cache_policy", "prompt_cache_prebuilt", "prewarm",
    "cache_resolve_seconds", "prewarm_seconds", "load_seconds",
    "model_load_seconds_ttskit", "tokenizer_load_seconds_ttskit", "prompt_cache_build_seconds",
    "backend_init_seconds", "backend_init_started_at", "backend_ready_at",
    "backend_ready_uptime_ns", "process_age_at_backend_ready_seconds",
  ]

  static func startupSubset(_ metadata: [String: String]?) -> [String: String]? {
    guard let metadata else { return nil }
    var out: [String: String] = [:]
    for key in startupMetadataKeys {
      if let value = metadata[key] { out[key] = value }
    }
    return out
  }

  static func makeStartupRecord(
    enteredUptime: UInt64, enteredAt: Date, metadata: [String: String]?, outcome: String,
    error: String?, config: BenchmarkConfig?, outDir: String?,
    finishedAt: Date = Date(), benchmarkCallSeconds: Double? = nil,
    warmupIDs: [String]? = nil, rounds: Int? = nil, interRoundSleepMs: Double? = nil
  ) -> StartupRecord {
    let readyUptime = metadata?["backend_ready_uptime_ns"].flatMap { UInt64($0) }
    let ageAtReady = metadata?["process_age_at_backend_ready_seconds"].flatMap { Double($0) }
    let cliToReadySeconds: Double? = readyUptime.map {
      Double($0 &- enteredUptime) / 1_000_000_000.0
    }
    let finishedUptime = DispatchTime.now().uptimeNanoseconds
    return StartupRecord(
      command: CommandLine.arguments,
      outcome: outcome,
      error: error,
      run_id: config?.runID,
      config_id: config?.configID,
      phase: config?.phase,
      round: config?.round,
      attempt: config?.attempt,
      stream: config?.stream,
      sample_ids: config?.sampleIDs,
      warmup_ids: warmupIDs,
      rounds: rounds,
      inter_round_sleep_ms: interRoundSleepMs,
      out_dir: outDir,
      cli_entered_at: iso8601(enteredAt),
      cli_entered_uptime_ns: enteredUptime,
      backend_ready_at: metadata?["backend_ready_at"],
      backend_ready_uptime_ns: readyUptime,
      cli_to_backend_ready_seconds: cliToReadySeconds,
      process_age_at_backend_ready_seconds: ageAtReady,
      finished_at: iso8601(finishedAt),
      total_cli_seconds: Double(finishedUptime &- enteredUptime) / 1_000_000_000.0,
      benchmark_call_seconds: benchmarkCallSeconds,
      startup: startupSubset(metadata),
      backend_metadata: metadata
    )
  }

  static func writeStartup(_ record: StartupRecord, outDir: String?) -> String? {
    guard let outDir, !outDir.isEmpty else { return nil }
    let url = URL(fileURLWithPath: outDir, isDirectory: true).appendingPathComponent("startup.json")
    do {
      try writeJSON(record, to: url)
      return url.path
    } catch {
      logErr("[coreml] warning: could not write \(url.path): \(error)")
      return nil
    }
  }

  /// Reads `backendMetadata` from the newest `config-*.json` written by `Benchmark.execute`.
  struct ConfigSnapshotLite: Decodable {
    let backendMetadata: [String: String]
  }

  static func newestConfigSnapshotMetadata(in outDir: String) -> [String: String]? {
    let dir = URL(fileURLWithPath: outDir, isDirectory: true)
    guard
      let urls = try? FileManager.default.contentsOfDirectory(
        at: dir, includingPropertiesForKeys: [.contentModificationDateKey],
        options: [.skipsHiddenFiles])
    else { return nil }
    let candidates = urls.filter {
      $0.lastPathComponent.hasPrefix("config-") && $0.pathExtension == "json"
    }
    let sorted = candidates.sorted { a, b in
      let da =
        (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate)
        ?? .distantPast
      let db =
        (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate)
        ?? .distantPast
      return da > db
    }
    for url in sorted {
      if let data = try? Data(contentsOf: url),
        let snapshot = try? JSONDecoder().decode(ConfigSnapshotLite.self, from: data)
      {
        return snapshot.backendMetadata
      }
    }
    return nil
  }

  // MARK: run / download / preload

  static func runBenchmark(_ args: [String], enteredUptime: UInt64, enteredAt: Date) async {
    let parsed = parse(args, multiKeys: ["backend-config"])
    let unknownOptions = Set(parsed.options.keys).subtracting(runOptionKeys)
    if !unknownOptions.isEmpty {
      fail(
        "unknown option(s): \(unknownOptions.sorted().map { "--\($0)" }.joined(separator: ", ")). Run --help."
      )
    }
    if !parsed.positionals.isEmpty {
      fail("unexpected positional argument(s): \(parsed.positionals.joined(separator: " "))")
    }
    let downloadOnly = parsed.options["download-only"] != nil
    let preloadOnly = parsed.options["preload-only"] != nil
    if downloadOnly && preloadOnly {
      fail("--download-only and --preload-only cannot be combined")
    }

    let now = ISO8601DateFormatter().string(from: Date())
      .replacingOccurrences(of: ":", with: "")
      .replacingOccurrences(of: "-", with: "")
    var config: BenchmarkConfig
    if let configPath = parsed.options["config"] {
      do {
        let data = try Data(contentsOf: URL(fileURLWithPath: configPath))
        config = try JSONDecoder().decode(BenchmarkConfig.self, from: data)
      } catch {
        fail("cannot load config '\(configPath)': \(error)")
      }
    } else {
      let runID = parsed.options["run-id"] ?? "run-\(now)"
      config = BenchmarkConfig(
        runID: runID,
        outputDir: parsed.options["out"] ?? "results/runs/\(runID)")
    }
    if let v = parsed.options["run-id"] { config.runID = v }
    if let v = parsed.options["config-id"] { config.configID = v }
    if let v = parsed.options["out"] { config.outputDir = v }
    if let v = parsed.options["corpus"] { config.corpusPath = v }
    if let v = parsed.options["phase"] { config.phase = v }
    if let v = parsed.options["round"], let n = Int(v) { config.round = n }
    if let v = parsed.options["attempt"], let n = Int(v) { config.attempt = n }
    if let v = parsed.options["seed-group"] { config.seedGroup = v }
    if let v = parsed.options["seed"], let n = UInt64(v) { config.seed = n }
    if let v = parsed.options["stream"] { config.stream = (v == "true" || v == "1") }
    if parsed.options["no-stream"] != nil { config.stream = false }
    if let v = parsed.options["timeout"], let n = Double(v) { config.timeoutSeconds = n }
    if let v = parsed.options["backend"] { config.backendName = v }
    if parsed.options["config"] == nil && parsed.options["backend"] == nil {
      // BenchmarkConfig's default backendName is "simulator"; this executable is the Core ML runner.
      config.backendName = CoreMLBackendFactory.backendName
    }
    if let v = parsed.options["load-condition"] { config.loadCondition = v }
    if let v = parsed.options["ids"] {
      config.sampleIDs = v.split(separator: ",").map { String($0) }
    }
    let cliBackendConfig = backendConfig(
      from: parsed.multi["backend-config"] ?? [], base: config.backendConfig)
    config.backendConfig = cliBackendConfig

    // This executable is the Core ML backend only; refuse to run anything else silently.
    // (download/preload do not run the benchmark, so a backendName in the file is irrelevant there.)
    if !downloadOnly && !preloadOnly {
      guard
        config.backendName == CoreMLBackendFactory.backendName
          || config.backendName == "coreml-ttskit"
      else {
        fail(
          "voice-bench-coreml runs backendName=coreml only; config says '\(config.backendName)'. Use --backend coreml or the matching backend executable."
        )
      }
      config.backendName = CoreMLBackendFactory.backendName
    }

    // --- download-only: TTSKit download + tokenizer + SHA-256 receipt; no inference, no timing run.
    if downloadOnly {
      let manifestPath = parsed.options["manifest"]
      do {
        let report = try await CoreMLBackendFactory.download(config.backendConfig) { message in
          logErr(message)
        }
        if let manifestPath {
          try writeJSON(report, to: URL(fileURLWithPath: manifestPath))
          logErr("[coreml] download receipt written to \(manifestPath)")
        }
        printJSON(report)
        exit(0)
      } catch {
        fail("download failed: \(error)", code: 1)
      }
    }

    // --- preload-only: verify cache + load (+ prewarm + prompt caches), no generation.
    if preloadOnly {
      do {
        let backend = try await CoreMLBackendFactory.make(config.backendConfig)
        let metadata = backend.metadata
        let record = makeStartupRecord(
          enteredUptime: enteredUptime, enteredAt: enteredAt,
          metadata: metadata, outcome: "preload-only", error: nil,
          config: config,
          outDir: parsed.options["out"]
            ?? (parsed.options["config"] != nil ? config.outputDir : nil))
        _ = writeStartup(
          record,
          outDir: parsed.options["out"]
            ?? (parsed.options["config"] != nil ? config.outputDir : nil))
        printJSON(record)
        exit(0)
      } catch {
        fail("preload failed: \(error)", code: 1)
      }
    }

    // --- optional multi-pass schedule: [warmup] + rounds, all on ONE loaded backend instance.
    let warmupIDs: [String]? = parsed.options["warmup-ids"]?.split(separator: ",").map {
      String($0)
    }
    if let warmupIDs, warmupIDs.isEmpty {
      fail("--warmup-ids is empty")
    }
    var roundsCount = 1
    if let rawRounds = parsed.options["rounds"] {
      guard let n = Int(rawRounds), n >= 1 else {
        fail("--rounds expects a positive integer, got '\(rawRounds)'")
      }
      roundsCount = n
    }
    var interRoundSleepMs = 0.0
    if let rawSleep = parsed.options["inter-round-sleep-ms"] {
      guard let ms = Double(rawSleep), ms >= 0 else {
        fail("--inter-round-sleep-ms expects a non-negative number, got '\(rawSleep)'")
      }
      interRoundSleepMs = ms
    }

    // The harness calls the factory once per Benchmark.execute; the holder caches the first
    // backend so warmup + every round reuse the same loaded TTSKit instance (model stays resident).
    let holder = BackendHolder()
    let holderFactory: BackendFactory = { cfg in try await holder.get(cfg) }
    var warmupSummaries: [RunSummary] = []
    var roundSummaries: [RunSummary] = []
    var benchmarkSeconds: Double?
    do {
      let benchStart = DispatchTime.now().uptimeNanoseconds
      if let warmupIDs {
        // Keep the same seed and use a separate attempt so warmup audio is never overwritten.
        var warmupConfig = config
        warmupConfig.phase = "warmup"
        warmupConfig.attempt = 0
        warmupConfig.sampleIDs = warmupIDs
        logErr(
          "[coreml] warmup pass: ids=\(warmupIDs.joined(separator: ",")) phase=warmup round=\(warmupConfig.round) attempt=\(warmupConfig.attempt) stream=\(warmupConfig.stream)"
        )
        warmupSummaries.append(try await Benchmark.execute(holderFactory, config: warmupConfig))
        if interRoundSleepMs > 0 {
          try await Task.sleep(nanoseconds: UInt64(interRoundSleepMs * 1_000_000))
        }
      }
      for i in 0..<roundsCount {
        var roundConfig = config
        roundConfig.round = config.round + i
        logErr(
          "[coreml] formal pass \(i + 1)/\(roundsCount): phase=\(roundConfig.phase) round=\(roundConfig.round) attempt=\(roundConfig.attempt) stream=\(roundConfig.stream)"
        )
        roundSummaries.append(try await Benchmark.execute(holderFactory, config: roundConfig))
        if i < roundsCount - 1, interRoundSleepMs > 0 {
          try await Task.sleep(nanoseconds: UInt64(interRoundSleepMs * 1_000_000))
        }
      }
      benchmarkSeconds = Double(DispatchTime.now().uptimeNanoseconds - benchStart) / 1_000_000_000.0
      let metadata = newestConfigSnapshotMetadata(in: config.outputDir)
      let record = makeStartupRecord(
        enteredUptime: enteredUptime, enteredAt: enteredAt,
        metadata: metadata, outcome: "completed", error: nil,
        config: config, outDir: config.outputDir, benchmarkCallSeconds: benchmarkSeconds,
        warmupIDs: warmupIDs, rounds: roundsCount, interRoundSleepMs: interRoundSleepMs)
      let path = writeStartup(record, outDir: config.outputDir)
      logErr("[coreml] startup.json: \(path ?? "(not written)")")
      if warmupSummaries.isEmpty && roundSummaries.count == 1 {
        printJSON(roundSummaries[0])
      } else {
        printJSON(
          CombinedRunOutput(runID: config.runID, warmup: warmupSummaries, runs: roundSummaries))
      }
      exit((warmupSummaries + roundSummaries).contains { $0.failed > 0 } ? 1 : 0)
    } catch {
      let metadata = newestConfigSnapshotMetadata(in: config.outputDir)
      let record = makeStartupRecord(
        enteredUptime: enteredUptime, enteredAt: enteredAt,
        metadata: metadata, outcome: "failed", error: String(describing: error),
        config: config, outDir: config.outputDir, benchmarkCallSeconds: benchmarkSeconds,
        warmupIDs: warmupIDs, rounds: roundsCount, interRoundSleepMs: interRoundSleepMs)
      _ = writeStartup(record, outDir: config.outputDir)
      fail("run failed: \(error)", code: 1)
    }
  }

}
