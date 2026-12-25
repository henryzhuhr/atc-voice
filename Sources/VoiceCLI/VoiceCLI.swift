import Foundation
import VoiceBench

@main
struct VoiceBenchCLI {
    static func main() async {
        var args = Array(CommandLine.arguments.dropFirst())
        guard let command = args.first else {
            printUsage()
            exit(2)
        }
        args.removeFirst()
        switch command {
        case "run":
            await runCommand(args)
        case "summarize":
            await summarizeCommand(args)
        case "help", "--help", "-h":
            printUsage()
        default:
            FileHandle.standardError.write(Data("unknown command: \(command)\n".utf8))
            printUsage()
            exit(2)
        }
    }

    static func printUsage() {
        print("""
        voice-bench — ATC voice benchmark harness

        USAGE
          voice-bench run [options]        Run one frozen configuration against the corpus
          voice-bench summarize --csv <sentences.csv> [--out summary.json]

        RUN OPTIONS
          --config <config.json>           Start from a full BenchmarkConfig JSON file
          --run-id <id>                    Run identifier (default: run-<timestamp>)
          --config-id <id>                 Configuration identifier
          --out <dir>                      Output directory (default: results/runs/<run-id>)
          --corpus <path>                  Corpus JSON (default: Resources/corpus.v1.json)
          --phase <cold|warmup|formal|alternating|sustained>   Phase (default: formal)
          --round <n>                      Round index (default: 0)
          --attempt <n>                    Attempt index (default: 1)
          --seed-group <fixed|variable|explicit>   Seed derivation (default: fixed)
          --seed <n>                       Explicit seed when seed-group=explicit
          --stream                         Request streaming measurement (default: whole-sentence)
          --timeout <seconds>              Per-sentence timeout (default: 60)
          --backend <name>                 Backend (simulator; later backends use their own CLI)
          --backend-config <key=value>     Backend option, repeatable
          --load-condition <none|render>   Load condition tag
          --ids <Z1,E1,...>                Ordered sample list (default: whole corpus)
          --simulated                      Mark run as simulated data
        """)
    }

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

    static func printJSON<T: Encodable>(_ value: T) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        if let data = try? encoder.encode(value), let text = String(data: data, encoding: .utf8) {
            print(text)
        } else {
            print("{\"error\":\"failed to encode output\"}")
        }
    }

    static func runCommand(_ args: [String]) async {
        let parsed = parse(args, multiKeys: ["backend-config"])
        let now = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
            .replacingOccurrences(of: "-", with: "")
        var config: BenchmarkConfig
        if let configPath = parsed.options["config"] {
            do {
                let data = try Data(contentsOf: URL(fileURLWithPath: configPath))
                config = try JSONDecoder().decode(BenchmarkConfig.self, from: data)
            } catch {
                FileHandle.standardError.write(Data("cannot load config: \(error)\n".utf8))
                exit(2)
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
        if parsed.options["stream"] == "true" { config.stream = true }
        if let v = parsed.options["timeout"], let n = Double(v) { config.timeoutSeconds = n }
        if let v = parsed.options["backend"] { config.backendName = v }
        if let v = parsed.options["load-condition"] { config.loadCondition = v }
        if parsed.options["simulated"] == "true" { config.simulated = true }
        if let v = parsed.options["ids"] {
            let ids = v.split(separator: ",").map { String($0) }
            config.sampleIDs = ids
        }
        if let scenario = parsed.options["scenario"] {
            config.backendConfig["scenario"] = scenario
        }
        for item in parsed.multi["backend-config"] ?? [] {
            if let eq = item.firstIndex(of: "=") {
                config.backendConfig[String(item[..<eq])] = String(item[item.index(after: eq)...])
            }
        }
        if config.backendName == "simulator" { config.simulated = true }

        do {
            let summary: RunSummary
            if config.backendName == "simulator" {
                summary = try await Benchmark.execute(SimulatedBackendFactory.make, config: config)
            } else {
                FileHandle.standardError.write(Data("unknown backend '\(config.backendName)' in voice-bench; real backends ship their own executable\n".utf8))
                exit(2)
            }
            printJSON(summary)
        } catch {
            FileHandle.standardError.write(Data("run failed: \(error)\n".utf8))
            exit(1)
        }
    }

    static func summarizeCommand(_ args: [String]) async {
        let parsed = parse(args, multiKeys: [])
        guard let csv = parsed.options["csv"] else {
            FileHandle.standardError.write(Data("summarize requires --csv <sentences.csv>\n".utf8))
            exit(2)
        }
        do {
            let records = try Summary.records(fromCSV: URL(fileURLWithPath: csv))
            let groups = Summary.summarize(records)
            if let out = parsed.options["out"] {
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let data = try encoder.encode(groups)
                try data.write(to: URL(fileURLWithPath: out), options: .atomic)
            }
            printJSON(groups)
        } catch {
            FileHandle.standardError.write(Data("summarize failed: \(error)\n".utf8))
            exit(1)
        }
    }
}
