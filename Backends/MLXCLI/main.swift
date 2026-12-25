import Foundation
import Darwin
import VoiceBench
import BackendMLX

/// `voice-bench-mlx` — Swift-native MLX backend executable for the ATC voice benchmark.
///
/// Accepts the same run-shaping options as `voice-bench run`, then always executes
/// `Benchmark.execute(MLXBackendFactory.make, config:)` so measurement, WAV/chunk writing,
/// CSV and summary stay in the shared `VoiceBench` layer. No Python is invoked.
///
/// Formal-campaign helpers (implemented entirely in this CLI, without touching VoiceBench):
///   --warmup-ids Z1,E1   warmup batch first, same process, same loaded backend instance,
///                        written to the same output dir as phase=warmup (not counted)
///   --rounds N           rounds 0..<N sequentially, same process + same backend instance
///   --preload-only       load the model, write a preload record, exit (cold-start timing)
@main
struct VoiceBenchMLXCLI {
    static let knownOptions: Set<String> = [
        "config", "run-id", "config-id", "out", "corpus", "phase", "round", "attempt",
        "seed-group", "seed", "stream", "timeout", "backend", "load-condition", "ids",
        "model-path", "model-id", "model-revision", "working-dir", "voice", "streaming-interval",
        "warmup-ids", "rounds", "preload-only",
    ]
    static let multiKeys: Set<String> = ["backend-config"]

    struct Parsed {
        var options: [String: String] = [:]
        var multi: [String: [String]] = [:]
        var unknowns: [String] = []
        var positionals: [String] = []
    }

    static func main() async {
        let cliStart = DispatchTime.now().uptimeNanoseconds
        let args = Array(CommandLine.arguments.dropFirst())
        if args.isEmpty || args.contains("--help") || args.contains("-h") {
            printUsage()
            exit(args.isEmpty ? 2 : 0)
        }
        if args.contains("--version") {
            printVersion()
            exit(0)
        }

        let parsed = parse(args)
        guard parsed.unknowns.isEmpty, parsed.positionals.isEmpty else {
            var message = ""
            if !parsed.unknowns.isEmpty { message += "unknown option(s): \(parsed.unknowns.joined(separator: ", "))\n" }
            if !parsed.positionals.isEmpty { message += "unexpected argument(s): \(parsed.positionals.joined(separator: " "))\n" }
            fail(message + "\nRun voice-bench-mlx --help for usage.", code: 2)
        }

        // ---- Start from --config JSON if given, else defaults like VoiceCLI ----------
        let runID = parsed.options["run-id"] ?? defaultRunID()
        var config: BenchmarkConfig
        if let configPath = parsed.options["config"] {
            do {
                let data = try Data(contentsOf: URL(fileURLWithPath: configPath))
                config = try JSONDecoder().decode(BenchmarkConfig.self, from: data)
            } catch {
                fail("cannot load config '\(configPath)': \(error)", code: 2)
            }
        } else {
            config = BenchmarkConfig(runID: runID, outputDir: "results/runs/\(runID)")
        }

        // ---- CLI overrides (same semantics as voice-bench run) -----------------------
        if let v = parsed.options["run-id"] { config.runID = v }
        if let v = parsed.options["config-id"] { config.configID = v }
        if let v = parsed.options["out"] { config.outputDir = v }
        if let v = parsed.options["corpus"] { config.corpusPath = v }
        if let v = parsed.options["phase"] { config.phase = v }
        if let v = parsed.options["round"] {
            guard let n = Int(v) else { fail("--round must be an integer, got '\(v)'", code: 2) }
            config.round = n
        }
        if let v = parsed.options["attempt"] {
            guard let n = Int(v) else { fail("--attempt must be an integer, got '\(v)'", code: 2) }
            config.attempt = n
        }
        if let v = parsed.options["seed-group"] { config.seedGroup = v }
        if let v = parsed.options["seed"] {
            guard let n = UInt64(v) else { fail("--seed must be an unsigned integer, got '\(v)'", code: 2) }
            config.seed = n
        }
        if let v = parsed.options["stream"] {
            switch v.lowercased() {
            case "true", "1", "yes": config.stream = true
            case "false", "0", "no": config.stream = false
            default: fail("--stream must be true or false, got '\(v)'", code: 2)
            }
        }
        if let v = parsed.options["timeout"] {
            guard let n = Double(v), n > 0 else { fail("--timeout must be a positive number, got '\(v)'", code: 2) }
            config.timeoutSeconds = n
        }
        if let v = parsed.options["load-condition"] { config.loadCondition = v }
        if let v = parsed.options["ids"] {
            let ids = v.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            config.sampleIDs = ids
        }

        // ---- Pipeline options: warmup / rounds / preload -----------------------------
        let preloadOnly = boolOption(parsed, "preload-only", default: false)
        var warmupIDs: [String]? = nil
        if let raw = parsed.options["warmup-ids"] {
            let ids = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
            guard !ids.isEmpty else { fail("--warmup-ids must list at least one sample id, got '\(raw)'", code: 2) }
            warmupIDs = ids
        }
        var roundsRequested: [Int] = [config.round]
        if let raw = parsed.options["rounds"] {
            guard let n = Int(raw), n >= 1 else { fail("--rounds must be an integer >= 1, got '\(raw)'", code: 2) }
            roundsRequested = Array(0..<n)
        }
        if warmupIDs != nil && config.attempt == 0 {
            fail("--warmup-ids uses attempt=0 for its archive files; --attempt 0 would collide. Use the default --attempt 1.", code: 2)
        }

        // This executable is MLX-only: default the label to "mlx-swift"; never silently run another backend.
        if let v = parsed.options["backend"] {
            config.backendName = v
        } else if config.backendName.isEmpty || config.backendName == "simulator" {
            config.backendName = MLXBackendInfo.backendName
        }
        // "mlx" is accepted as an alias in config files; run records always carry the
        // metadata value "mlx-swift". Never silently run a different backend.
        if config.backendName == "mlx" { config.backendName = MLXBackendInfo.backendName }
        if config.backendName != MLXBackendInfo.backendName {
            fail("voice-bench-mlx only runs the '\(MLXBackendInfo.backendName)' backend; got --backend/backendName '\(config.backendName)'. Use voice-bench for the simulator.", code: 2)
        }

        // ---- Backend config: file values, then convenience flags, then --backend-config -
        for item in parsed.multi["backend-config"] ?? [] {
            guard let eq = item.firstIndex(of: "=") else {
                fail("--backend-config expects key=value, got '\(item)'", code: 2)
            }
            let key = String(item[..<eq]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else { fail("--backend-config has an empty key: '\(item)'", code: 2) }
        }
        let convenience: [(flag: String, key: String)] = [
            ("model-path", "model_path"),
            ("model-id", "model_id"),
            ("model-revision", "model_revision"),
            ("working-dir", "working_dir"),
            ("voice", "voice"),
            ("streaming-interval", "streaming_interval"),
        ]
        for (flag, key) in convenience where parsed.options[flag] != nil {
            config.backendConfig[key] = parsed.options[flag]!
        }
        // Explicit --backend-config wins over convenience flags and any config file values.
        for item in parsed.multi["backend-config"] ?? [] {
            guard let eq = item.firstIndex(of: "=") else { continue }
            config.backendConfig[String(item[..<eq]).trimmingCharacters(in: .whitespacesAndNewlines)] = String(item[item.index(after: eq)...])
        }

        let fm = FileManager.default
        let outURL = URL(fileURLWithPath: config.outputDir, isDirectory: true)

        // ---- One holder per process: Benchmark.execute calls the factory for every run;
        //      only the first call loads the model, later phases reuse the same instance. ----
        let holder = BackendHolder()
        let factory: BackendFactory = { backendConfig in
            try await holder.backend(backendConfig)
        }
        let startedAt = ISO8601DateFormatter().string(from: Date())

        // ---- --preload-only: load + archive metadata/load timing, generate nothing -----
        if preloadOnly {
            do {
                let record = try await withStdoutRedirectedToStderr { () -> PreloadRecord in
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    let backend = try await holder.backend(config.backendConfig)
                    let done = DispatchTime.now().uptimeNanoseconds
                    let factoryElapsedMs = elapsedMs(since: t0)
                    let cliToDoneMs = elapsedMs(since: cliStart)
                    let meta = backend.metadata
                    let record = PreloadRecord(
                        schema: "atc-voice.mlx-swift.preload.v1",
                        runID: config.runID,
                        configID: config.configID,
                        backend: MLXBackendInfo.backendName,
                        outputDir: config.outputDir,
                        startedAt: startedAt,
                        finishedAt: ISO8601DateFormatter().string(from: Date()),
                        firstLoadMs: holder.firstLoadMs ?? factoryElapsedMs,
                        factoryElapsedMs: factoryElapsedMs,
                        cliStartToLoadDoneMs: cliToDoneMs,
                        loadSecondsFromMetadata: meta["load_seconds"],
                        backendMetadata: meta,
                        commandLine: CommandLine.arguments
                    )
                    _ = done
                    return record
                }
                try fm.createDirectory(at: outURL, withIntermediateDirectories: true)
                let name = "preload-\(config.phase)-r\(config.round)-a\(config.attempt).json"
                let url = outURL.appendingPathComponent(name)
                let data = try JSONEncoder().encode(record)
                try data.write(to: url, options: .atomic)
                printJSON(record)
                exit(0)
            } catch {
                fail("preload failed: \(error.localizedDescription)", code: 1)
            }
        }

        // ---- Warmup first (same process, same backend instance, phase=warmup) ----------
        let warmupConfig: BenchmarkConfig? = warmupIDs.map { ids in
            var wc = config
            wc.phase = "warmup"
            wc.sampleIDs = ids
            wc.round = 0
            wc.attempt = 0          // distinct from formal attempt (default 1) -> no file collision
            return wc
        }

        // ---- Execute warmup + all requested rounds in one process --------------------
        let (warmupSummary, roundSummaries): (RunSummary?, [RunSummary])
        do {
            (warmupSummary, roundSummaries) = try await withStdoutRedirectedToStderr {
                var warmup: RunSummary?
                if let wc = warmupConfig {
                    warmup = try await Benchmark.execute(factory, config: wc)
                }
                var rounds: [RunSummary] = []
                for r in roundsRequested {
                    var rc = config
                    rc.round = r
                    rounds.append(try await Benchmark.execute(factory, config: rc))
                }
                return (warmup, rounds)
            }
        } catch {
            FileHandle.standardError.write(Data("run failed: \(error.localizedDescription)\n".utf8))
            exit(1)
        }

        // ---- Manifest: aggregate formal rounds only (warmup is archived separately) ---
        let allAttempted = roundSummaries.reduce(0) { $0 + $1.attempted }
        let allOK = roundSummaries.reduce(0) { $0 + $1.ok }
        let allFailed = roundSummaries.reduce(0) { $0 + $1.failed }
        let manifest = PipelineManifest(
            schema: "atc-voice.mlx-swift.manifest.v1",
            runID: config.runID,
            configID: config.configID,
            backend: MLXBackendInfo.backendName,
            outputDir: config.outputDir,
            stream: config.stream,
            seedGroup: config.seedGroup,
            roundsRequested: roundsRequested,
            warmupRequestedIDs: warmupIDs,
            warmup: warmupSummary,
            rounds: roundSummaries,
            attempted: allAttempted,
            ok: allOK,
            failed: allFailed,
            firstLoadMs: holder.firstLoadMs,
            loadSecondsFromMetadata: holder.firstMetadataLoadSeconds,
            factoryCalls: holder.factoryCalls,
            backendLoads: holder.backendLoads,
            backendInstanceReused: holder.factoryCalls > 1 && holder.backendLoads == 1,
            startedAt: startedAt,
            finishedAt: ISO8601DateFormatter().string(from: Date()),
            totalWallMs: elapsedMs(since: cliStart),
            commandLine: CommandLine.arguments
        )
        do {
            try fm.createDirectory(at: outURL, withIntermediateDirectories: true)
            let data = try JSONEncoder().encode(manifest)
            try data.write(to: outURL.appendingPathComponent("pipeline-manifest.json"), options: .atomic)
        } catch {
            FileHandle.standardError.write(Data("warning: could not write pipeline-manifest.json: \(error)\n".utf8))
        }
        printJSON(manifest)
        exit(allFailed > 0 ? 1 : 0)
    }

    // MARK: - Argument parsing

    static func parse(_ args: [String]) -> Parsed {
        var result = Parsed()
        var i = 0
        while i < args.count {
            let arg = args[i]
            if arg.hasPrefix("--") {
                let body = String(arg.dropFirst(2))
                var key = body
                var value = "true"
                if let eq = body.firstIndex(of: "=") {
                    key = String(body[..<eq])
                    value = String(body[body.index(after: eq)...])
                } else if i + 1 < args.count && !args[i + 1].hasPrefix("--") {
                    value = args[i + 1]
                    i += 1
                }
                if multiKeys.contains(key) {
                    result.multi[key, default: []].append(value)
                } else if knownOptions.contains(key) {
                    result.options[key] = value
                } else {
                    result.unknowns.append("--\(key)")
                }
            } else {
                result.positionals.append(arg)
            }
            i += 1
        }
        return result
    }

    static func boolOption(_ parsed: Parsed, _ key: String, default defaultValue: Bool) -> Bool {
        guard let raw = parsed.options[key] else { return defaultValue }
        switch raw.lowercased() {
        case "true", "1", "yes": return true
        case "false", "0", "no": return false
        default: fail("--\(key) must be true or false, got '\(raw)'", code: 2)
        }
    }

    static func defaultRunID() -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(identifier: "UTC")
        formatter.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        return "mlx-swift-\(formatter.string(from: Date()))"
    }

    static func printVersion() {
        print("""
        voice-bench-mlx (\(MLXBackendInfo.backendName))
          backend:        BackendMLX (native Swift MLX; no Python)
          package:        mlx-audio-swift @ \(MLXBackendInfo.mlxAudioSwiftRevision)
          mlx-swift:      \(MLXBackendInfo.mlxSwiftVersion) @ \(MLXBackendInfo.mlxSwiftRevision)
          default model:  \(MLXBackendInfo.defaultModelID) @ \(MLXBackendInfo.defaultModelRevision)
          toolchain:      \(MLXBackendInfo.toolchain)
        """)
    }

    static func printUsage() {
        print("""
        voice-bench-mlx — ATC voice benchmark, native Swift MLX backend (Qwen3-TTS CustomVoice)

        USAGE
          voice-bench-mlx [options]

        Runs Benchmark.execute(MLXBackendFactory.make, config:). Model loading happens once in
        the factory before the first sentence (or before warmup); no warmup generation is done
        by the backend itself. Diagnostics, library prints and load time go to stderr; machine
        readable JSON goes to stdout.

        RUN OPTIONS
          --config <config.json>           Start from a full BenchmarkConfig JSON file
          --run-id <id>                    Run identifier (default: mlx-swift-<UTC timestamp>)
          --config-id <id>                 Configuration identifier
          --out <dir>                      Output directory (default: results/runs/<run-id>)
          --corpus <path>                  Corpus JSON (default: Resources/corpus.v1.json)
          --phase <cold|warmup|formal|alternating|sustained|screen>   Phase (default: formal)
          --round <n>                      Round index when --rounds is not given (default: 0)
          --attempt <n>                    Attempt index (default: 1)
          --seed-group <fixed|variable|explicit>   Seed derivation (default: fixed)
          --seed <n>                       Explicit seed when seed-group=explicit
          --stream                         Request native streaming (default: whole-sentence)
          --timeout <seconds>              Per-sentence timeout (default: 60)
          --load-condition <tag>           Load condition tag (default: none)
          --ids <Z1,E1,...>                Ordered sample list (default: whole corpus)
          --backend-config <key=value>     Backend option, repeatable (key=value also accepted)

        FORMAL-CAMPAIGN PIPELINE (one process, one loaded backend instance)
          --warmup-ids <Z1,E1,...>         Before the formal rounds, run these ids once with
                                           phase=warmup in the SAME output dir. Warmup rows are
                                           archived as attempt=0 (audio/chunks/CSV/summary) and
                                           are NOT counted in the manifest totals. Warmup uses
                                           the same stream/seed/timeout/backend settings.
          --rounds <N>                     Run formal rounds 0..<N-1 sequentially, reusing the
                                           same backend instance; each round gets its own
                                           summary-<phase>-r<round>-a<attempt>.json and audio
                                           names <id>-r<round>-a<attempt>.wav. Overrides --round.
          --preload-only                   Load the model only, write preload-<phase>-r<round>-
                                           a<attempt>.json (metadata + load timing) into --out,
                                           print it to stdout and exit 0. Use with an external
                                           timer (e.g. `/usr/bin/time -l`) for cold-start timing.
          Pipeline manifest is written to <out>/pipeline-manifest.json and printed to stdout.

        MLX BACKEND SHORTCUTS (equivalent to --backend-config key=value)
          --model-path <dir>               Local model directory/snapshot (default: pinned HF cache snapshot)
          --model-id <repo>                Model repo id (default: mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit)
          --model-revision <rev>           Model snapshot revision (default: pinned 049ef77fe8816b536193c0c25f9a214d17921282)
          --working-dir <dir>              Writable dir for generated tokenizer.json (default: symlink overlay under .local/mlxswift/models/)
          --voice <name[, instruction]>    CustomVoice speaker (default: Vivian); unsupported voices fail explicitly
          --streaming-interval <seconds>   Native stream decode interval (default: 0.16)

        OTHER BACKEND-CONFIG KEYS
          temperature (0.9), top_p (1.0), top_k (50), repetition_penalty (1.05), min_p (0.0), max_tokens (8192)

        EXAMPLES
          # Six-sentence whole-sentence screen (Vivian)
          voice-bench-mlx --run-id 20261224T170000Z-vivian-whole \\
            --out results/screen/mlx-swift/20261224T170000Z-vivian-whole \\
            --phase screen --round 0 --attempt 1 --seed-group fixed \\
            --ids Z1,E1,Z4,E4,C1,A3 --timeout 180 --voice Vivian

          # Formal-style batch: warmup + 5 rounds, same process/backend, one output dir
          voice-bench-mlx --run-id <id> --out results/runs/<id> --phase formal \\
            --warmup-ids Z1,E1 --rounds 5 --voice Vivian --ids Z1,E1,Z4,E4,C1,A3 --timeout 180

          # Cold-start load measurement only (external timing)
          /usr/bin/time -l out/voice-bench-mlx --preload-only --out results/runs/<id>-preload
          # -> preload-formal-r0-a1.json + stdout PreloadRecord (first_load_ms, cliStartToLoadDoneMs)

          # Unsupported voice fails explicitly before loading
          out/voice-bench-mlx --voice Nobody --ids Z1 --out /tmp/mlx-voice-check
        """)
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

    static func fail(_ message: String, code: Int32) -> Never {
        FileHandle.standardError.write(Data((message.hasSuffix("\n") ? message : message + "\n").utf8))
        exit(code)
    }
}

// MARK: - Backend holder

/// Caches the first backend created by `MLXBackendFactory.make` so warmup and all rounds
/// share one loaded model instance. `Benchmark.execute` calls its factory once per call;
/// only the first call reaches the factory.
final class BackendHolder: @unchecked Sendable {
    private let lock = NSLock()
    private var cached: (any SpeechBackend)?
    private var _factoryCalls = 0
    private var _backendLoads = 0
    private var _firstLoadMs: Double?
    private var _firstMetadataLoadSeconds: Double?

    var factoryCalls: Int { lock.lock(); defer { lock.unlock() }; return _factoryCalls }
    var backendLoads: Int { lock.lock(); defer { lock.unlock() }; return _backendLoads }
    var firstLoadMs: Double? { lock.lock(); defer { lock.unlock() }; return _firstLoadMs }
    var firstMetadataLoadSeconds: Double? { lock.lock(); defer { lock.unlock() }; return _firstMetadataLoadSeconds }

    func backend(_ config: [String: String]) async throws -> any SpeechBackend {
        lock.lock()
        _factoryCalls += 1
        let callIndex = _factoryCalls
        if let cached {
            lock.unlock()
            logCLI("factory call #\(callIndex): reusing loaded backend instance (no reload)")
            return cached
        }
        lock.unlock()

        let t0 = DispatchTime.now().uptimeNanoseconds
        let backend = try await MLXBackendFactory.make(config)
        let loadMs = elapsedMs(since: t0)
        let metadataSeconds = backend.metadata["load_seconds"].flatMap(Double.init)

        lock.lock()
        if let cached {
            lock.unlock()
            return cached
        }
        cached = backend
        _backendLoads += 1
        _firstLoadMs = loadMs
        _firstMetadataLoadSeconds = metadataSeconds
        lock.unlock()
        logCLI(String(format: "factory call #%d: loaded model in %.1f ms (factory wall; metadata load_seconds=%@)",
                      callIndex, loadMs, backend.metadata["load_seconds"] ?? "n/a"))
        return backend
    }
}

// MARK: - Records

struct PreloadRecord: Encodable {
    let schema: String
    let runID: String
    let configID: String
    let backend: String
    let outputDir: String
    let startedAt: String
    let finishedAt: String
    let firstLoadMs: Double
    let factoryElapsedMs: Double
    let cliStartToLoadDoneMs: Double
    let loadSecondsFromMetadata: String?
    let backendMetadata: [String: String]
    let commandLine: [String]
}

struct PipelineManifest: Encodable {
    let schema: String
    let runID: String
    let configID: String
    let backend: String
    let outputDir: String
    let stream: Bool
    let seedGroup: String
    let roundsRequested: [Int]
    let warmupRequestedIDs: [String]?
    let warmup: RunSummary?
    let rounds: [RunSummary]
    let attempted: Int
    let ok: Int
    let failed: Int
    let firstLoadMs: Double?
    let loadSecondsFromMetadata: Double?
    let factoryCalls: Int
    let backendLoads: Int
    let backendInstanceReused: Bool
    let startedAt: String
    let finishedAt: String
    let totalWallMs: Double
    let commandLine: [String]
}

// MARK: - Helpers

func logCLI(_ message: String) {
    FileHandle.standardError.write(Data("[mlx-swift-cli] \(message)\n".utf8))
}

func elapsedMs(since start: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
}

/// Redirect file descriptor 1 to stderr for the duration of `body`, restoring the original
/// stdout afterwards. Used so noisy `print` diagnostics from MLXAudioTTS cannot corrupt the
/// machine-readable JSON written to stdout at the end.
func withStdoutRedirectedToStderr<T>(_ body: () async throws -> T) async rethrows -> T {
    fflush(stdout)
    let saved = dup(STDOUT_FILENO)
    if saved >= 0 {
        _ = dup2(STDERR_FILENO, STDOUT_FILENO)
    }
    defer {
        fflush(stdout)
        if saved >= 0 {
            _ = dup2(saved, STDOUT_FILENO)
            _ = close(saved)
        }
    }
    return try await body()
}
