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

    fputs("Unknown arguments. Pass --help for usage.\n", stderr)
    exit(2)
  }
}
