import Foundation

enum RenderProbeVersion {
    static let version = "1.0.0"
    static let schemaVersion = 1
    static let sceneVersion = "render-probe-proxy-scene-v1"
    static let frameCsvHeader = "frame_index,wall_ms_since_start,interval_ms,gpu_ms"
}

// MARK: - Scene parameters (the complete fixed load specification)

struct SceneParams: Codable, Equatable {
    var renderWidth: Int
    var renderHeight: Int
    var colorPixelFormat: String
    var depthPixelFormat: String
    var resourcePoolTextures: Int
    var shadeIterations: Int
    var computeIterations: Int
    var instanceCount: Int
    var instanceGridWidth: Int
    var cameraLoopFrames: Int
    var cameraRadius: Double
    var cameraHeight: Double
    var cameraHeightBob: Double
    var cameraFovDegrees: Double
    var cameraTargetX: Double
    var cameraTargetY: Double
    var cameraTargetZ: Double
    var cameraTargetBob: Double
    var seed: UInt32

    /// Default proxy scene. `shadeIterations` is a placeholder until calibrated.
    static func template(resourcePoolTextures: Int = 12) -> SceneParams {
        SceneParams(
            renderWidth: 4096,
            renderHeight: 4096,
            colorPixelFormat: "rgba16Float",
            depthPixelFormat: "depth32Float",
            resourcePoolTextures: resourcePoolTextures,
            shadeIterations: 16,
            computeIterations: 128,
            instanceCount: 1024,
            instanceGridWidth: 32,
            cameraLoopFrames: 300,
            cameraRadius: 58.0,
            cameraHeight: 20.0,
            cameraHeightBob: 4.0,
            cameraFovDegrees: 55.0,
            cameraTargetX: 0.0,
            cameraTargetY: 3.5,
            cameraTargetZ: 0.0,
            cameraTargetBob: 1.5,
            seed: 0x5EED_5EED
        )
    }

    func validated() throws -> SceneParams {
        func fail(_ message: String) -> RenderProbeError { RenderProbeError.invalidConfig(message) }
        guard renderWidth >= 64, renderHeight >= 64, renderWidth <= 16384, renderHeight <= 16384 else {
            throw fail("render size \(renderWidth)x\(renderHeight) is outside the supported 64..16384 range")
        }
        guard renderWidth == renderHeight else {
            throw fail("this scene requires a square render target (got \(renderWidth)x\(renderHeight))")
        }
        guard colorPixelFormat == "rgba16Float" else {
            throw fail("unsupported colorPixelFormat '\(colorPixelFormat)' (only rgba16Float is implemented)")
        }
        guard depthPixelFormat == "depth32Float" else {
            throw fail("unsupported depthPixelFormat '\(depthPixelFormat)' (only depth32Float is implemented)")
        }
        guard resourcePoolTextures >= 1, resourcePoolTextures <= 64 else {
            throw fail("resourcePoolTextures must be in 1..64")
        }
        guard shadeIterations >= 0, shadeIterations <= 4096 else {
            throw fail("shadeIterations must be in 0..4096")
        }
        guard computeIterations >= 0, computeIterations <= 1_000_000 else {
            throw fail("computeIterations must be in 0..1000000")
        }
        guard instanceCount >= 0, instanceCount <= 262_144 else {
            throw fail("instanceCount must be in 0..262144")
        }
        if instanceCount > 0 {
            guard instanceGridWidth >= 1, instanceGridWidth <= 4096 else {
                throw fail("instanceGridWidth must be in 1..4096 when instanceCount > 0")
            }
            guard instanceGridWidth <= instanceCount else {
                throw fail("instanceGridWidth must not exceed instanceCount")
            }
        }
        guard cameraLoopFrames >= 1, cameraLoopFrames <= 1_000_000 else {
            throw fail("cameraLoopFrames must be in 1..1000000")
        }
        guard cameraFovDegrees > 1.0, cameraFovDegrees < 170.0 else {
            throw fail("cameraFovDegrees must be in (1, 170)")
        }
        guard cameraRadius > 0.1, cameraHeight > -1000, cameraHeight < 1000 else {
            throw fail("cameraRadius/cameraHeight are invalid")
        }
        return self
    }
}

/// Human-readable description of the fixed scene, written into config/summary.
struct SceneSpec: Codable {
    var version: String
    var description: String
    var cameraLoopFormula: String
    var computeLoopFormula: String
    var shadingFormula: String
    var resourceUseFormula: String
    var frameIndexSemantics: String
    var shaderSourceSha256: String

    static func canonical(shaderSourceSha256: String) -> SceneSpec {
        SceneSpec(
            version: RenderProbeVersion.sceneVersion,
            description: "Windowless Metal proxy workload: (1) compute pass simulateInstances writes a deterministic per-frame instance buffer; (2) full-screen procedural sky fragment shader with a runtime shadeIterations loop; (3) instanced monolith cubes shaded with two cheap directional lights; (4) the frame renders into one of resourcePoolTextures 4096x4096 RGBA16Float offscreen targets in round-robin order with a shared depth32Float attachment. No window, no drawable, no display dependency.",
            cameraLoopFormula: "phase = 2*pi * ((frameIndex mod cameraLoopFrames) / cameraLoopFrames); eye = (cameraRadius*cos(phase), cameraHeight + cameraHeightBob*sin(2*phase + 0.6), cameraRadius*sin(phase)); target = (cameraTargetX + cameraTargetBob*sin(3*phase), cameraTargetY + 0.5*cameraTargetBob*sin(2*phase + 1.1), cameraTargetZ + cameraTargetBob*cos(2*phase)); view = lookAt(eye, target, +Y); projection = perspective(fovY = cameraFovDegrees, aspect = 1, near = 0.1, far = 500).",
            computeLoopFormula: "simulateInstances: grid of instanceCount threads (instanceGridWidth columns); each thread derives hashed position/height/tint from seed and frame phase, then runs computeIterations iterations of a sin/cos loop; the resulting CubeInstance buffer is consumed by the geometry vertex shader in the same command buffer.",
            shadingFormula: "Sky: full 4096x4096 procedural loop over shadeIterations iterations (rotation/contraction recurrence, reciprocal, 3-component accumulation, post-loop sin tinting). Geometry: 36-vertex cube x instanceCount, lit with two directional lights and a rim term. Both are deterministic functions of frameIndex and params.",
            resourceUseFormula: "colorTargetRingBytes = resourcePoolTextures * renderWidth * renderHeight * 8 (RGBA16Float); depthBytes = renderWidth * renderHeight * 4 (depth32Float); the color target ring is rotated every frame (target = frameIndex mod resourcePoolTextures), so every pooled target is actively rendered into during warmup and sampling.",
            frameIndexSemantics: "frameIndex is the rendered-frame ordinal. Warmup uses -warmupFrames ..< -1 and sampling uses 0 ..< frames; sampling always starts at camera phase 0. The phase is not tied to wall-clock ticks, so dropped ticks do not change the camera path.",
            shaderSourceSha256: shaderSourceSha256
        )
    }
}

// MARK: - Calibration metadata

struct CalibrationTargets: Codable {
    var gpuMsMedianMin: Double
    var gpuMsMedianMax: Double
    var gpuMsGoal: Double
    var memoryGibMin: Double
    var memoryGibMax: Double
    var targetFps: Double

    static let standard = CalibrationTargets(
        gpuMsMedianMin: 6.0,
        gpuMsMedianMax: 10.0,
        gpuMsGoal: 7.5,
        memoryGibMin: 1.0,
        memoryGibMax: 2.0,
        targetFps: 60.0
    )
}

struct ResourceAccounting: Codable {
    var metric: String
    var description: String
    var measurementPoint: String
    var colorTargetCount: Int
    var colorTargetWidth: Int
    var colorTargetHeight: Int
    var colorTargetPixelFormat: String
    var colorTargetBytesPerTexture: Int
    var depthBytes: Int
    var theoreticalColorTargetRingBytes: UInt64
    var measuredAllocatedBeforeBytes: UInt64
    var measuredAllocatedAfterAllocationBytes: UInt64
    var measuredAllocatedDeltaBytes: UInt64
    var measuredProcessPhysicalFootprintBytes: UInt64
    var recommendedMaxWorkingSetBytes: UInt64
    var targetRangeGibMin: Double
    var targetRangeGibMax: Double
    var measuredAllocatedGib: Double
}

struct CalibrationSummary: Codable {
    var quick: Bool
    var manualShadeIterations: Bool
    var targets: CalibrationTargets
    var shadeIterations: Int
    var verificationFrames: Int
    var verificationWarmupFrames: Int
    var verificationFps: Double
    var verificationWallSeconds: Double
    var verificationGpuMsP50: Double
    var verificationGpuMsP95: Double
    var verificationGpuMsP99: Double
    var verificationGpuMsMax: Double
    var verificationDroppedFrames: Int
    var verificationDropFree: Bool
    var targetMet: Bool
    var memoryTargetMet: Bool
    var allocatedBytes: UInt64
    var allocatedGib: Double
    var calibratedAt: String
    var calibrationReportFile: String
}

// MARK: - Config

struct ProbeConfig: Codable {
    var schemaVersion: Int
    var sceneVersion: String
    var params: SceneParams
    var scene: SceneSpec
    var targets: CalibrationTargets
    var resourceAccounting: ResourceAccounting
    var calibration: CalibrationSummary?
    var device: DeviceInfo
    var system: SystemInfo
    var build: BuildInfo
}

// MARK: - Summary

struct MetricStats: Codable {
    var count: Int
    var minMs: Double
    var meanMs: Double
    var p50Ms: Double
    var p95Ms: Double
    var p99Ms: Double
    var maxMs: Double
}

struct DropDetection: Codable {
    var definition: String
    var droppedFrames: Int
    var missedTicks: Int
    var longIntervalFrames: Int
    var droppedFrameDefinition: String
    var longIntervalDefinition: String
    var targetIntervalMs: Double
    var longIntervalThresholdMs: Double
    var expectedFrames: Int
    var renderedFrames: Int
    var framesWithGpuOverOneTick: Int
    var firstDroppedTickIndex: Int?
    var droppedTickIndicesPreview: [Int]
}

struct MemorySummary: Codable {
    var metric: String
    var measurementPoints: String
    var allocatedBytesBefore: UInt64
    var allocatedBytesAfterAllocation: UInt64
    var allocatedBytesAfterWarmup: UInt64
    var allocatedBytesEnd: UInt64
    var allocatedBytesPeakObserved: UInt64
    var recommendedMaxWorkingSetBytes: UInt64
    var processResidentBytesEnd: UInt64
    var processPhysicalFootprintBytesEnd: UInt64
    var processPhysicalFootprintPeakObservedBytes: UInt64
    var renderResourceBytesTheoretical: UInt64
}

struct Timestamps: Codable {
    var runStartedAt: String
    var warmupStartedAt: String
    var measurementStartedAt: String
    var measurementEndedAt: String
    var runFinishedAt: String
    var timeZone: String
    var unixEpochMeasurementStart: Double
    var unixEpochMeasurementEnd: Double
}

struct GpuTimingInfo: Codable {
    var metric: String
    var source: String
    var frameScope: String
    var measuredAfterCompletion: Bool
    var commandBuffersPerFrame: Int
}

struct ConfigRef: Codable {
    var path: String
    var sha256: String
    var copiedToOutput: Bool
}

struct RunSummary: Codable {
    var schemaVersion: Int
    var label: String
    var sceneVersion: String
    var targetFps: Double
    var requestedDurationS: Double
    var requestedWarmupS: Double
    var expectedFrames: Int
    var frames: Int
    var warmupFramesRendered: Int
    var warmupDroppedTicks: Int
    var durationS: Double
    var actualFps: Double
    var wallSpanMs: Double
    var gpuMs: MetricStats
    var gpuMsP50: Double
    var gpuMsP95: Double
    var gpuMsP99: Double
    var gpuMsMax: Double
    var intervalMs: MetricStats
    var droppedFrames: Int
    var dropDefinition: String
    var longIntervalFrames: Int
    var longIntervalThresholdMs: Double
    var dropDetection: DropDetection
    var allocatedBytes: UInt64
    var allocatedGib: Double
    var memoryTargetMet: Bool?
    var memory: MemorySummary
    var gpuTiming: GpuTimingInfo
    var percentileMethod: String
    var pacingMethod: String
    var pacingQuality: PacingQuality
    var device: DeviceInfo
    var deviceMatchesCalibration: Bool?
    var system: SystemInfo
    var build: BuildInfo
    var params: SceneParams
    var scene: SceneSpec
    var calibrationTargets: CalibrationTargets?
    var calibrationQuick: Bool?
    var gpuMedianInCalibrationRange: Bool?
    var config: ConfigRef
    var frameCsv: String
    var timestamps: Timestamps
}

// MARK: - Statistics

enum Stats {
    /// Nearest-rank percentile without interpolation: sorted[ceil(p*n)-1].
    /// This is a documented, deterministic convention so P50/P95/P99 can be
    /// recomputed exactly from frames.csv.
    static func percentile(_ sorted: [Double], _ fraction: Double) -> Double {
        guard !sorted.isEmpty else { return .nan }
        let rank = Int(ceil(fraction * Double(sorted.count))) - 1
        let index = max(0, min(sorted.count - 1, rank))
        return sorted[index]
    }

    static func metric(_ values: [Double]) -> MetricStats {
        guard !values.isEmpty else {
            return MetricStats(count: 0, minMs: .nan, meanMs: .nan, p50Ms: .nan, p95Ms: .nan, p99Ms: .nan, maxMs: .nan)
        }
        let sorted = values.sorted()
        let sum = values.reduce(0.0, +)
        return MetricStats(
            count: values.count,
            minMs: sorted.first!,
            meanMs: sum / Double(values.count),
            p50Ms: percentile(sorted, 0.50),
            p95Ms: percentile(sorted, 0.95),
            p99Ms: percentile(sorted, 0.99),
            maxMs: sorted.last!
        )
    }
}

// MARK: - CLI options

struct RunOptions {
    var configPath: String
    var outDir: String
    var warmupSeconds: Double
    var durationSeconds: Double
    var fps: Double
    var label: String
}

struct CalibrateOptions {
    var outDir: String
    var quick: Bool
    var manualShadeIterations: Int?
}

// MARK: - Errors

enum RenderProbeError: Error, CustomStringConvertible {
    case invalidArguments(String)
    case invalidConfig(String)
    case metalUnavailable
    case metalFailure(String)
    case ioFailure(String)

    var description: String {
        switch self {
        case .invalidArguments(let message): return "invalid arguments: \(message)"
        case .invalidConfig(let message): return "invalid config: \(message)"
        case .metalUnavailable: return "no Metal device is available (MTLCreateSystemDefaultDevice returned nil)"
        case .metalFailure(let message): return "Metal failure: \(message)"
        case .ioFailure(let message): return "I/O failure: \(message)"
        }
    }
}

// MARK: - JSON helpers

enum JSONCoding {
    static func encoder(pretty: Bool = true) -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes] : [.sortedKeys, .withoutEscapingSlashes]
        return encoder
    }

    static func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    static func encode<T: Encodable>(_ value: T, pretty: Bool = true) throws -> Data {
        var data = try encoder(pretty: pretty).encode(value)
        data.append(0x0A)
        return data
    }

    static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        try decoder().decode(type, from: data)
    }
}

/// Locale-independent decimal formatting for CSV and console output.
func formatFixed(_ value: Double, _ decimals: Int = 4) -> String {
    String(format: "%.\(decimals)f", locale: Locale(identifier: "en_US_POSIX"), value)
}
