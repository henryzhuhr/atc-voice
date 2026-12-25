import Foundation
import Metal

struct InfoOutput: Codable {
    var schemaVersion: Int
    var sceneVersion: String
    var shaderSourceSha256: String
    var calibrationTargets: CalibrationTargets
    var defaults: SceneParams
    var device: DeviceInfo
    var system: SystemInfo
    var build: BuildInfo
}

enum RenderProbeCLI {
    static let usageText: String = """
    render-probe \(RenderProbeVersion.version) — windowless Metal proxy render load probe
    scene version: \(RenderProbeVersion.sceneVersion)

    USAGE
      render-probe calibrate --out <dir> [--quick] [--shade-iterations <n>]
      render-probe run --config <calibrated-config.json> --out <dir>
                       [--warmup <seconds>] [--duration <seconds>] [--fps <fps>] [--label <label>]
      render-probe info
      render-probe --help | --version

    COMMANDS
      calibrate   Auto-tune shade_iterations (and size the offscreen target ring) so that the
                  median GPU frame time lands in 6–10 ms and MTLDevice.currentAllocatedSize in
                  1–2 GiB. Writes <out>/config.json (all scene parameters, device/system/build
                  info, chosen parameters) and <out>/calibration.json (every trial + verification).
                  --quick          shorter trials/verification for a coarse config.
                  --shade-iterations <n>  skip the search; verify and save this manual value.
      run         Fixed-load, 60 fps tick-paced sampling. Warmup first (not recorded), then sample
                  for --duration seconds. Writes <out>/frames.csv, <out>/summary.json and copies the
                  calibrated config to <out>/config.json.
                  --config <path>  calibrated config.json (required)
                  --out <dir>      output directory (required)
                  --warmup <s>     warmup seconds at target fps, default 10
                  --duration <s>   sampling seconds, default 60
                  --fps <fps>      pacing target, default 60
                  --label <text>   label stored in summary.json, default "baseline"
      info        Print device/system/build/default-parameter JSON (no rendering).

    METRICS
      gpu_ms      = MTLCommandBuffer.gpuEndTime - gpuStartTime, converted to ms, read only after
                    waitUntilCompleted() reports .completed. One command buffer per frame contains
                    the compute simulation pass, the full-screen sky pass and the instanced geometry.
      frame pacing absolute mach_absolute_time tick grid at --fps; mach_wait_until sleeps to each
                    deadline; warmup and sampling run on the grid (timebase is converted explicitly).
      drop        primary: a scheduled tick with no frame (missed tick); dropped_frames =
                    expected_frames - frames = missed_ticks. secondary: long_interval_frames counts
                    interval_ms > 1.5 × target interval. See summary.json.drop_definition.
      percentiles nearest-rank without interpolation: sorted[ceil(p*n)-1].
      memory      MTLDevice.currentAllocatedSize (device-tracked Metal allocations) after all
                    resources are created. recommendedMaxWorkingSetSize is recorded for context.
                    Process RSS / phys_footprint are reported separately and never added to it.

    All run artifacts are written under <out>; progress is printed to stdout. Exit status is 0 when
    a run/calibration finished and its files were written (check target_met in calibration.json and
    gpu_median_in_calibration_range in summary.json).
    """

    static func run(arguments: [String]) throws {
        let args = Array(arguments.dropFirst())
        guard let command = args.first else {
            print(usageText)
            return
        }
        if args.contains("--help") || args.contains("-h") || command == "help" {
            print(usageText)
            return
        }
        let rest = Array(args.dropFirst())
        switch command {
        case "--version", "version":
            print("render-probe \(RenderProbeVersion.version) (scene \(RenderProbeVersion.sceneVersion))")
        case "info":
            try runInfo(args: rest)
        case "calibrate":
            let options = try parseCalibrate(rest)
            try ProbeCalibrator.run(options: options)
        case "run":
            let options = try parseRun(rest)
            try ProbeRunner.run(options: options)
        default:
            throw RenderProbeError.invalidArguments("unknown command '\(command)' (try render-probe --help)")
        }
    }

    static func runInfo(args: [String]) throws {
        guard args.isEmpty else {
            throw RenderProbeError.invalidArguments("`info` takes no arguments (got \(args.joined(separator: " ")))")
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw RenderProbeError.metalUnavailable
        }
        let output = InfoOutput(
            schemaVersion: RenderProbeVersion.schemaVersion,
            sceneVersion: RenderProbeVersion.sceneVersion,
            shaderSourceSha256: RenderProbeShader.sha256,
            calibrationTargets: .standard,
            defaults: SceneParams.template(),
            device: SystemFacts.deviceInfo(device),
            system: SystemFacts.systemInfo(),
            build: SystemFacts.buildInfo(shaderSourceSha256: RenderProbeShader.sha256)
        )
        let data = try JSONCoding.encode(output)
        FileHandle.standardOutput.write(data)
    }

    // MARK: Argument parsing helpers

    private static func doubleValue(_ text: String, flag: String) throws -> Double {
        guard let value = Double(text), value.isFinite else {
            throw RenderProbeError.invalidArguments("\(flag) expects a finite number, got '\(text)'")
        }
        return value
    }

    private static func intValue(_ text: String, flag: String) throws -> Int {
        guard let value = Int(text) else {
            throw RenderProbeError.invalidArguments("\(flag) expects an integer, got '\(text)'")
        }
        return value
    }

    /// Iterates `--flag value` / `--flag=value` options. Returns (name, value, hasInlineValue).
    private static func nextOption(_ args: [String], index: inout Int) throws -> (name: String, inline: String?) {
        guard index < args.count else {
            throw RenderProbeError.invalidArguments("internal argument parser error")
        }
        let raw = args[index]
        index += 1
        guard raw.hasPrefix("--") else {
            throw RenderProbeError.invalidArguments("unexpected positional argument '\(raw)'")
        }
        if let equals = raw.firstIndex(of: "=") {
            let name = String(raw[..<equals])
            let value = String(raw[raw.index(after: equals)...])
            return (name, value)
        }
        return (raw, nil)
    }

    private static func consumeValue(_ args: [String], index: inout Int, inline: String?, flag: String) throws -> String {
        if let inline { return inline }
        guard index < args.count else {
            throw RenderProbeError.invalidArguments("missing value for \(flag)")
        }
        let value = args[index]
        index += 1
        return value
    }

    static func parseRun(_ args: [String]) throws -> RunOptions {
        var configPath: String?
        var outDir: String?
        var warmup = 10.0
        var duration = 60.0
        var fps = 60.0
        var label = "baseline"
        var index = 0
        while index < args.count {
            let (name, inline) = try nextOption(args, index: &index)
            switch name {
            case "--config":
                configPath = try consumeValue(args, index: &index, inline: inline, flag: name)
            case "--out":
                outDir = try consumeValue(args, index: &index, inline: inline, flag: name)
            case "--warmup":
                warmup = try doubleValue(try consumeValue(args, index: &index, inline: inline, flag: name), flag: name)
            case "--duration":
                duration = try doubleValue(try consumeValue(args, index: &index, inline: inline, flag: name), flag: name)
            case "--fps":
                fps = try doubleValue(try consumeValue(args, index: &index, inline: inline, flag: name), flag: name)
            case "--label":
                label = try consumeValue(args, index: &index, inline: inline, flag: name)
            default:
                throw RenderProbeError.invalidArguments("unknown option '\(name)' for `run`")
            }
        }
        guard let config = configPath, !config.isEmpty else {
            throw RenderProbeError.invalidArguments("`run` requires --config <calibrated-config.json>")
        }
        guard let out = outDir, !out.isEmpty else {
            throw RenderProbeError.invalidArguments("`run` requires --out <dir>")
        }
        guard !label.isEmpty else {
            throw RenderProbeError.invalidArguments("--label must not be empty")
        }
        return RunOptions(configPath: config, outDir: out, warmupSeconds: warmup, durationSeconds: duration, fps: fps, label: label)
    }

    static func parseCalibrate(_ args: [String]) throws -> CalibrateOptions {
        var outDir: String?
        var quick = false
        var manual: Int?
        var index = 0
        while index < args.count {
            let (name, inline) = try nextOption(args, index: &index)
            switch name {
            case "--out":
                outDir = try consumeValue(args, index: &index, inline: inline, flag: name)
            case "--quick":
                if let inline {
                    switch inline.lowercased() {
                    case "true", "1", "yes": quick = true
                    case "false", "0", "no": quick = false
                    default: throw RenderProbeError.invalidArguments("--quick expects no value or true/false, got '\(inline)'")
                    }
                } else {
                    quick = true
                }
            case "--shade-iterations":
                manual = try intValue(try consumeValue(args, index: &index, inline: inline, flag: name), flag: name)
            default:
                throw RenderProbeError.invalidArguments("unknown option '\(name)' for `calibrate`")
            }
        }
        guard let out = outDir, !out.isEmpty else {
            throw RenderProbeError.invalidArguments("`calibrate` requires --out <dir>")
        }
        return CalibrateOptions(outDir: out, quick: quick, manualShadeIterations: manual)
    }
}
