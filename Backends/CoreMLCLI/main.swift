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

        if args.first == "seedcheck" {
            await runSeedCheck(Array(args.dropFirst()), enteredUptime: enteredUptime, enteredAt: enteredAt)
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
        print("""
        voice-bench-coreml — Core ML / TTSKit backend for the ATC voice benchmark

        USAGE
          voice-bench-coreml run [options]          Run one frozen configuration (calls Benchmark.execute)
          voice-bench-coreml --download-only [...]  Download/validate weights + tokenizer and write a SHA-256 receipt
          voice-bench-coreml --preload-only [...]   Load the backend only (load/prewarm timing, no generation)
          voice-bench-coreml seedcheck [options]    Re-run one sample with several Request.seed values in one process
          voice-bench-coreml summarize --csv <file> [--out summary.json]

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
        "warmup-ids", "rounds", "inter-round-sleep-ms"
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
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    /// Parses repeated `--backend-config key=value` items; duplicates are rejected explicitly.
    static func backendConfig(from items: [String], base: [String: String] = [:]) -> [String: String] {
        var out = base
        for item in items {
            guard let eq = item.firstIndex(of: "=") else {
                fail("--backend-config expects key=value, got '\(item)'")
            }
            let key = String(item[..<eq]).trimmingCharacters(in: .whitespacesAndNewlines)
            let value = String(item[item.index(after: eq)...]).trimmingCharacters(in: .whitespacesAndNewlines)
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

    // MARK: Startup record

    struct StartupRecord: Codable {
        var schema: Int = 1
        var kind: String = "coreml-startup"
        var command: [String]
        var outcome: String
        var error: String?
        var run_id: String?
        var config_id: String?
        var phase: String?
        var round: Int?
        var attempt: Int?
        var stream: Bool?
        var sample_ids: [String]?
        var warmup_ids: [String]?
        var rounds: Int?
        var inter_round_sleep_ms: Double?
        var out_dir: String?
        var cli_entered_at: String
        var cli_entered_uptime_ns: UInt64
        var backend_ready_at: String?
        var backend_ready_uptime_ns: UInt64?
        var cli_to_backend_ready_seconds: Double?
        var process_age_at_backend_ready_seconds: Double?
        var finished_at: String
        var total_cli_seconds: Double
        var benchmark_call_seconds: Double?
        var startup: [String: String]?
        var backend_metadata: [String: String]?
    }

    static let startupMetadataKeys: [String] = [
        "backend", "model_id", "model_revision", "voice", "sample_rate", "streaming",
        "compute_units", "compute_units_effective", "speech_decoder_mode", "multi_code_decoder_mode",
        "prompt_cache_policy", "prompt_cache_prebuilt", "prewarm",
        "cache_resolve_seconds", "prewarm_seconds", "load_seconds",
        "model_load_seconds_ttskit", "tokenizer_load_seconds_ttskit", "prompt_cache_build_seconds",
        "backend_init_seconds", "backend_init_started_at", "backend_ready_at",
        "backend_ready_uptime_ns", "process_age_at_backend_ready_seconds"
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
        let cliToReadySeconds: Double? = readyUptime.map { Double($0 &- enteredUptime) / 1_000_000_000.0 }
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
        guard let urls = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]) else { return nil }
        let candidates = urls.filter { $0.lastPathComponent.hasPrefix("config-") && $0.pathExtension == "json" }
        let sorted = candidates.sorted { a, b in
            let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return da > db
        }
        for url in sorted {
            if let data = try? Data(contentsOf: url),
               let snapshot = try? JSONDecoder().decode(ConfigSnapshotLite.self, from: data) {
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
            fail("unknown option(s): \(unknownOptions.sorted().map { "--\($0)" }.joined(separator: ", ")). Run --help.")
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
            config = BenchmarkConfig(runID: runID,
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
        let cliBackendConfig = backendConfig(from: parsed.multi["backend-config"] ?? [], base: config.backendConfig)
        config.backendConfig = cliBackendConfig

        // This executable is the Core ML backend only; refuse to run anything else silently.
        // (download/preload do not run the benchmark, so a backendName in the file is irrelevant there.)
        if !downloadOnly && !preloadOnly {
            guard config.backendName == CoreMLBackendFactory.backendName || config.backendName == "coreml-ttskit" else {
                fail("voice-bench-coreml runs backendName=coreml only; config says '\(config.backendName)'. Use --backend coreml or the matching backend executable.")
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
                let record = makeStartupRecord(enteredUptime: enteredUptime, enteredAt: enteredAt,
                                               metadata: metadata, outcome: "preload-only", error: nil,
                                               config: config, outDir: parsed.options["out"] ?? (parsed.options["config"] != nil ? config.outputDir : nil))
                _ = writeStartup(record, outDir: parsed.options["out"] ?? (parsed.options["config"] != nil ? config.outputDir : nil))
                printJSON(record)
                exit(0)
            } catch {
                fail("preload failed: \(error)", code: 1)
            }
        }

        // --- optional multi-pass schedule: [warmup] + rounds, all on ONE loaded backend instance.
        let warmupIDs: [String]? = parsed.options["warmup-ids"]?.split(separator: ",").map { String($0) }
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
                // Warmup reuses the first formal round's round/attempt so derived seeds match round 0.
                var warmupConfig = config
                warmupConfig.phase = "warmup"
                warmupConfig.sampleIDs = warmupIDs
                logErr("[coreml] warmup pass: ids=\(warmupIDs.joined(separator: ",")) phase=warmup round=\(warmupConfig.round) attempt=\(warmupConfig.attempt) stream=\(warmupConfig.stream)")
                warmupSummaries.append(try await Benchmark.execute(holderFactory, config: warmupConfig))
                if interRoundSleepMs > 0 {
                    try await Task.sleep(nanoseconds: UInt64(interRoundSleepMs * 1_000_000))
                }
            }
            for i in 0..<roundsCount {
                var roundConfig = config
                roundConfig.round = config.round + i
                logErr("[coreml] formal pass \(i + 1)/\(roundsCount): phase=\(roundConfig.phase) round=\(roundConfig.round) attempt=\(roundConfig.attempt) stream=\(roundConfig.stream)")
                roundSummaries.append(try await Benchmark.execute(holderFactory, config: roundConfig))
                if i < roundsCount - 1, interRoundSleepMs > 0 {
                    try await Task.sleep(nanoseconds: UInt64(interRoundSleepMs * 1_000_000))
                }
            }
            benchmarkSeconds = Double(DispatchTime.now().uptimeNanoseconds - benchStart) / 1_000_000_000.0
            let metadata = newestConfigSnapshotMetadata(in: config.outputDir)
            let record = makeStartupRecord(enteredUptime: enteredUptime, enteredAt: enteredAt,
                                           metadata: metadata, outcome: "completed", error: nil,
                                           config: config, outDir: config.outputDir, benchmarkCallSeconds: benchmarkSeconds,
                                           warmupIDs: warmupIDs, rounds: roundsCount, interRoundSleepMs: interRoundSleepMs)
            let path = writeStartup(record, outDir: config.outputDir)
            logErr("[coreml] startup.json: \(path ?? "(not written)")")
            if warmupSummaries.isEmpty && roundSummaries.count == 1 {
                printJSON(roundSummaries[0])
            } else {
                printJSON(CombinedRunOutput(runID: config.runID, warmup: warmupSummaries, runs: roundSummaries))
            }
            exit(0)
        } catch {
            let metadata = newestConfigSnapshotMetadata(in: config.outputDir)
            let record = makeStartupRecord(enteredUptime: enteredUptime, enteredAt: enteredAt,
                                           metadata: metadata, outcome: "failed", error: String(describing: error),
                                           config: config, outDir: config.outputDir, benchmarkCallSeconds: benchmarkSeconds,
                                           warmupIDs: warmupIDs, rounds: roundsCount, interRoundSleepMs: interRoundSleepMs)
            _ = writeStartup(record, outDir: config.outputDir)
            fail("run failed: \(error)", code: 1)
        }
    }

    // MARK: seedcheck

    struct SeedCheckEntry: Codable {
        var sample_id: String
        var lang: String
        var text: String
        var seed: UInt64
        var run_index: Int
        var status: String
        var error: String?
        var samples: Int
        var sample_rate: Int
        var chunk_count: Int
        var total_ms: Double
        var first_emit_ms: Double?
        var audio_sha256: String?
        var wav: String?
        var notes: [String]
    }

    struct SeedCheckReport: Codable {
        var schema: Int = 1
        var kind: String = "coreml-seedcheck"
        var started_at: String
        var finished_at: String
        var command: [String]
        var corpus: String
        var ids: [String]
        var seeds: [UInt64]
        var lang_override: String?
        var backend_metadata: [String: String]
        var cli_to_backend_ready_seconds: Double?
        var entries: [SeedCheckEntry]
        var checks: [String: String]
    }

    static func runSeedCheck(_ args: [String], enteredUptime: UInt64, enteredAt: Date) async {
        let parsed = parse(args, multiKeys: ["backend-config"])
        if parsed.options["help"] != nil {
            printUsage()
            return
        }
        let allowed: Set<String> = ["corpus", "ids", "seeds", "out", "timeout", "lang-override", "backend-config"]
        let unknown = Set(parsed.options.keys).subtracting(allowed)
        if !unknown.isEmpty {
            fail("seedcheck: unknown option(s): \(unknown.sorted().map { "--\($0)" }.joined(separator: ", "))")
        }
        let corpusPath = parsed.options["corpus"] ?? "Resources/corpus.v1.json"
        let ids = (parsed.options["ids"] ?? "Z1").split(separator: ",").map { String($0) }
        let seedsRaw = (parsed.options["seeds"] ?? "42,42,7").split(separator: ",").map { String($0) }
        let seeds: [UInt64] = seedsRaw.compactMap { UInt64($0) }
        guard seeds.count == seedsRaw.count, !seeds.isEmpty else {
            fail("seedcheck: --seeds expects comma-separated unsigned integers, got '\(parsed.options["seeds"] ?? "")'")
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
            try? FileManager.default.createDirectory(at: URL(fileURLWithPath: outDir, isDirectory: true)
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
                            collector.append(chunk, sampleRate: sampleRate,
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
                        outEntries.append(SeedCheckEntry(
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
                outEntries.append(SeedCheckEntry(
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
            let rows = outEntries.filter { $0.sample_id == id && $0.status == "ok" && $0.audio_sha256 != nil }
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
                differentSeedDetails.append("\(id) seeds=\(distinct.map { String($0.seed) }.joined(separator: ",")) distinctHashes=\(hashes.count)/\(distinct.count)")
            }
        }
        let errorRows = outEntries.filter { $0.status != "ok" }
        var checks: [String: String] = [
            "same_seed_identical": sawRepeated ? String(sameSeedOK) : "not_tested",
            "same_seed_details": sameSeedDetails.joined(separator: "; "),
            "different_seed_changes_audio": sawDifferent ? String(differentSeedOK) : "not_tested",
            "different_seed_details": differentSeedDetails.joined(separator: "; "),
            "error_entries": String(errorRows.count),
            "all_ok": String(errorRows.isEmpty)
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
                try writeJSON(report, to: URL(fileURLWithPath: outDir, isDirectory: true).appendingPathComponent("seedcheck.json"))
                let startup = makeStartupRecord(enteredUptime: enteredUptime, enteredAt: enteredAt,
                                                metadata: backend.metadata, outcome: "seedcheck", error: nil,
                                                config: nil, outDir: outDir)
                try writeJSON(startup, to: URL(fileURLWithPath: outDir, isDirectory: true).appendingPathComponent("startup.json"))
            } catch {
                logErr("[coreml] warning: could not write seedcheck output: \(error)")
            }
        }
        printJSON(report)
        exit(0)
    }
}

// MARK: - Multi-pass helpers

/// Caches the first backend created by `CoreMLBackendFactory.make` so that the warmup pass and
/// every formal round reuse the same loaded model instance (no reload between rounds).
final class BackendHolder: @unchecked Sendable {
    private let lock = NSLock()
    private var backend: (any SpeechBackend)?

    func get(_ config: [String: String]) async throws -> any SpeechBackend {
        lock.lock()
        if let existing = backend {
            lock.unlock()
            return existing
        }
        lock.unlock()
        let created = try await CoreMLBackendFactory.make(config)
        lock.lock()
        let result = backend ?? created
        backend = result
        lock.unlock()
        return result
    }
}

/// stdout shape for `--warmup-ids` / `--rounds` runs (single-run stdout stays a plain RunSummary).
struct CombinedRunOutput: Codable {
    var runID: String
    var warmup: [RunSummary]
    var runs: [RunSummary]
}

// MARK: - seedcheck helpers

private final class SampleCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private var rates: Set<Int> = []
    private var chunks = 0
    private var firstEmit: Double?

    func append(_ chunk: [Float], sampleRate: Int, arrivalMs: Double) {
        lock.lock()
        defer { lock.unlock() }
        guard !chunk.isEmpty else { return }
        chunks += 1
        if firstEmit == nil { firstEmit = arrivalMs }
        rates.insert(sampleRate)
        samples.append(contentsOf: chunk)
    }

    func snapshot() -> (samples: [Float], sampleRates: Set<Int>, chunkCount: Int, firstEmitMs: Double?) {
        lock.lock()
        defer { lock.unlock() }
        return (samples, rates, chunks, firstEmit)
    }
}

private struct SeedCheckTimeout: Error {}

private func withTimeout(seconds: Double, operation: @escaping @Sendable () async throws -> Void) async throws {
    try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            let nanos = UInt64(max(0.001, seconds) * 1_000_000_000.0)
            try await Task.sleep(nanoseconds: nanos)
            throw SeedCheckTimeout()
        }
        do {
            try await group.next()
            group.cancelAll()
        } catch {
            group.cancelAll()
            throw error
        }
    }
}

/// SHA-256 over Float32 little-endian bit patterns, used to compare generated audio bit-for-bit.
private func floatSampleSHA256(_ samples: [Float]) -> String {
    var hasher = SHA256()
    for sample in samples {
        var bits = sample.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { hasher.update(bufferPointer: $0) }
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}
