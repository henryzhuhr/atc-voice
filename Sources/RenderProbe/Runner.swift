import Foundation
import Metal
import CryptoKit

// MARK: - Output helpers

func stdoutLine(_ message: String) {
    print(message)
    fflush(stdout)
}

func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private let gibibyte: Double = 1_073_741_824.0

// MARK: - Paced measurement kernel (shared by `run` and `calibrate`)

struct SampleRecord {
    var frameIndex: Int
    var tickIndex: Int
    var wallMs: Double
    var intervalMs: Double
    var gpuMs: Double
}

struct PacingQuality: Codable {
    var definition: String
    var spinMarginMs: Double
    var scheduledTickIntervalMs: Double
    var startLatenessMs: MetricStats
    var framesStartingBeforeTick: Int
    var maxAbsStartLatenessMs: Double
}

struct PacedProgress {
    var framesRendered: Int
    var expectedFrames: Int
    var elapsedSeconds: Double
    var droppedTicks: Int
    var gpuP50MsSoFar: Double?
}

struct PacedResult {
    var samples: [SampleRecord]
    var expectedFrames: Int
    var fps: Double
    var tickMs: Double
    var warmupFramesRequested: Int
    var warmupFramesRendered: Int
    var warmupDroppedTicks: Int
    var droppedTicks: Int
    var firstDroppedTickIndex: Int?
    var droppedTickIndicesPreview: [Int]
    var longIntervalFrames: Int
    var framesWithGpuOverOneTick: Int
    var measurementStartTicks: UInt64
    var measurementEndTicks: UInt64
    var windowEndTicks: UInt64
    var runStartTicks: UInt64
    var runEndTicks: UInt64
    var runStartedAt: Date
    var warmupStartedAt: Date
    var measurementStartedAt: Date
    var measurementEndedAt: Date
    var runEndedAt: Date
    var allocatedAfterWarmupBytes: UInt64
    var allocatedEndBytes: UInt64
    var allocatedPeakBytes: UInt64
    var footprintPeakBytes: UInt64
    var residentEndBytes: UInt64
    var footprintEndBytes: UInt64

    var frames: Int { samples.count }
    var durationS: Double { MachClock.ticksToSeconds(measurementEndTicks - measurementStartTicks) }
    var gpuStats: MetricStats { Stats.metric(samples.map(\.gpuMs)) }
    var intervalValues: [Double] { samples.dropFirst().map(\.intervalMs) }
    var intervalStats: MetricStats { Stats.metric(intervalValues) }
    var droppedFrames: Int { max(0, expectedFrames - samples.count) }
    var wallSpanMs: Double {
        guard let first = samples.first, let last = samples.last else { return 0.0 }
        return last.wallMs - first.wallMs
    }
}

/// Runs `warmupFrames` paced frames (camera indices -warmupFrames..-1), aligns
/// to the next 60 Hz tick, then renders `expectedFrames` scheduled ticks
/// (camera indices 0..<rendered). Every tick whose deadline has already passed
/// when the previous frame finishes is counted as a missed tick. The final
/// measurement window ends at t0 + expectedFrames * tick (or when the last
/// rendered frame completes if it overran the window).
func runPacedLoop(
    scene: MetalScene,
    fps: Double,
    warmupFrames: Int,
    expectedFrames: Int,
    shadeIterationsOverride: Int? = nil,
    sampleMemory: Bool = true,
    onSample: ((SampleRecord) throws -> Void)? = nil,
    onProgress: ((PacedProgress) -> Void)? = nil
) throws -> PacedResult {
    guard fps > 0, fps.isFinite, fps <= 1000 else {
        throw RenderProbeError.invalidArguments("--fps must be in (0, 1000]")
    }
    guard expectedFrames >= 1 else {
        throw RenderProbeError.invalidArguments("expected frame count must be >= 1")
    }
    guard warmupFrames >= 0 else {
        throw RenderProbeError.invalidArguments("warmup frame count must be >= 0")
    }
    let tickMs = 1000.0 / fps
    let tickTicks = max(UInt64(1), MachClock.millisecondsToTicks(tickMs))
    let longIntervalThresholdMs = 1.5 * tickMs
    let tickSpinMarginMs = 0.35

    let runStartTicks = MachClock.now()
    let runStartedAt = Date()
    let initialSnapshot = ProcessMemory.snapshot()
    var allocatedPeak = scene.allocatedBytes
    var footprintPeak = initialSnapshot.physicalFootprintBytes

    // ---- Warmup: same load and 60 fps pacing, not recorded ----
    let warmupStartTicks = MachClock.now()
    let warmupStartedAt = Date()
    var warmupRendered = 0
    var warmupDropped = 0
    var warmupTick = 0
    while warmupRendered < warmupFrames {
        let deadline = warmupStartTicks + UInt64(warmupTick) * tickTicks
        MachClock.sleepUntil(deadline, spinMarginMs: tickSpinMarginMs)
        let frameIndex = warmupRendered - warmupFrames
        _ = try scene.renderFrame(frameIndex: frameIndex, shadeIterationsOverride: shadeIterationsOverride)
        warmupRendered += 1
        let after = MachClock.now()
        let elapsedTicks = after > warmupStartTicks ? Int((after - warmupStartTicks) / tickTicks) : 0
        let nextTick = max(warmupTick + 1, elapsedTicks + 1)
        warmupDropped += max(0, nextTick - warmupTick - 1)
        warmupTick = nextTick
    }
    // Align the measurement start with the next 60 Hz tick after warmup.
    if warmupFrames > 0 {
        let alignment = warmupStartTicks + UInt64(warmupTick) * tickTicks
        if MachClock.now() < alignment { MachClock.sleepUntil(alignment, spinMarginMs: tickSpinMarginMs) }
    }
    let allocatedAfterWarmup = scene.allocatedBytes
    let snapshotAfterWarmup = ProcessMemory.snapshot()
    allocatedPeak = max(allocatedPeak, allocatedAfterWarmup)
    footprintPeak = max(footprintPeak, snapshotAfterWarmup.physicalFootprintBytes)

    // ---- Sampling: absolute tick grid; skip missed ticks and count them ----
    let t0 = MachClock.now()
    let measurementStartedAt = Date()
    let windowEndTicks = t0 + UInt64(expectedFrames) * tickTicks

    var samples: [SampleRecord] = []
    samples.reserveCapacity(expectedFrames)
    var tickIndex = 0
    var ordinal = 0
    var previousStart: UInt64?
    var lastFrameCompletedTicks = t0
    var droppedTicks = 0
    var firstDroppedTick: Int?
    var droppedPreview: [Int] = []
    var longIntervalFrames = 0
    var gpuOverOneTick = 0
    var lastProgressTicks = t0
    let progressIntervalTicks = MachClock.millisecondsToTicks(5000.0)

    while tickIndex < expectedFrames {
        let deadline = t0 + UInt64(tickIndex) * tickTicks
        MachClock.sleepUntil(deadline, spinMarginMs: tickSpinMarginMs)
        let frameStart = MachClock.now()
        let wallMs = MachClock.ticksToMilliseconds(frameStart - t0)

        let timing = try scene.renderFrame(frameIndex: ordinal, shadeIterationsOverride: shadeIterationsOverride)
        let afterFrame = MachClock.now()
        lastFrameCompletedTicks = afterFrame

        let intervalMs: Double
        if let previous = previousStart {
            intervalMs = MachClock.ticksToMilliseconds(frameStart - previous)
        } else {
            intervalMs = 0.0
        }
        if ordinal > 0 && intervalMs > longIntervalThresholdMs {
            longIntervalFrames += 1
        }
        if timing.gpuMs > tickMs {
            gpuOverOneTick += 1
        }
        let record = SampleRecord(frameIndex: ordinal, tickIndex: tickIndex, wallMs: wallMs, intervalMs: intervalMs, gpuMs: timing.gpuMs)
        samples.append(record)
        try onSample?(record)

        if sampleMemory && (ordinal % 30 == 0 || ordinal == expectedFrames - 1) {
            let allocated = scene.allocatedBytes
            let snapshot = ProcessMemory.snapshot()
            allocatedPeak = max(allocatedPeak, allocated)
            footprintPeak = max(footprintPeak, snapshot.physicalFootprintBytes)
        }

        // The next renderable tick is the first tick strictly after `afterFrame`.
        let elapsedTicks = afterFrame > t0 ? Int((afterFrame - t0) / tickTicks) : 0
        let nextTick = max(tickIndex + 1, elapsedTicks + 1)
        let dropStart = tickIndex + 1
        let dropEnd = min(nextTick, expectedFrames)
        if dropEnd > dropStart {
            if firstDroppedTick == nil { firstDroppedTick = dropStart }
            if droppedPreview.count < 64 {
                let room = 64 - droppedPreview.count
                let count = min(dropEnd - dropStart, room)
                droppedPreview.append(contentsOf: dropStart..<(dropStart + count))
            }
            droppedTicks += dropEnd - dropStart
        }

        previousStart = frameStart
        ordinal += 1
        tickIndex = nextTick

        let isLast = tickIndex >= expectedFrames
        if let onProgress, afterFrame - lastProgressTicks >= progressIntervalTicks || isLast {
            let gpuValues = samples.map(\.gpuMs).sorted()
            let p50 = gpuValues.isEmpty ? nil : Stats.percentile(gpuValues, 0.5)
            onProgress(PacedProgress(
                framesRendered: samples.count,
                expectedFrames: expectedFrames,
                elapsedSeconds: MachClock.ticksToSeconds(afterFrame - t0),
                droppedTicks: droppedTicks,
                gpuP50MsSoFar: p50
            ))
            lastProgressTicks = afterFrame
        }
    }

    // End the measurement window at t0 + expectedFrames * tick; if the last
    // rendered frame overran it, the window ends when that frame completed.
    // Using the completion timestamp (not the post-wake `now`) keeps duration_s
    // and actual_fps exact even when the final sleep wakes a little late.
    let endTicks = max(windowEndTicks, lastFrameCompletedTicks)
    if MachClock.now() < endTicks {
        MachClock.sleepUntil(endTicks)
    }
    let measurementEndTicks = endTicks
    let measurementEndedAt = measurementStartedAt.addingTimeInterval(MachClock.ticksToSeconds(measurementEndTicks - t0))
    let allocatedEnd = scene.allocatedBytes
    let endSnapshot = ProcessMemory.snapshot()
    allocatedPeak = max(allocatedPeak, allocatedEnd)
    footprintPeak = max(footprintPeak, endSnapshot.physicalFootprintBytes)
    let runEndTicks = MachClock.now()
    let runEndedAt = Date()

    let expectedDropped = max(0, expectedFrames - samples.count)
    if expectedDropped != droppedTicks {
        stdoutLine("[render-probe] warning: dropped tick accounting mismatch (tracked \(droppedTicks), expected_frames-frames \(expectedDropped))")
        droppedTicks = expectedDropped
    }

    return PacedResult(
        samples: samples,
        expectedFrames: expectedFrames,
        fps: fps,
        tickMs: tickMs,
        warmupFramesRequested: warmupFrames,
        warmupFramesRendered: warmupRendered,
        warmupDroppedTicks: warmupDropped,
        droppedTicks: droppedTicks,
        firstDroppedTickIndex: firstDroppedTick,
        droppedTickIndicesPreview: droppedPreview,
        longIntervalFrames: longIntervalFrames,
        framesWithGpuOverOneTick: gpuOverOneTick,
        measurementStartTicks: t0,
        measurementEndTicks: measurementEndTicks,
        windowEndTicks: windowEndTicks,
        runStartTicks: runStartTicks,
        runEndTicks: runEndTicks,
        runStartedAt: runStartedAt,
        warmupStartedAt: warmupStartedAt,
        measurementStartedAt: measurementStartedAt,
        measurementEndedAt: measurementEndedAt,
        runEndedAt: runEndedAt,
        allocatedAfterWarmupBytes: allocatedAfterWarmup,
        allocatedEndBytes: allocatedEnd,
        allocatedPeakBytes: allocatedPeak,
        footprintPeakBytes: footprintPeak,
        residentEndBytes: endSnapshot.residentBytes,
        footprintEndBytes: endSnapshot.physicalFootprintBytes
    )
}

// MARK: - `render-probe run`

enum ProbeRunner {
    static func run(options: RunOptions) throws {
        guard options.durationSeconds > 0, options.durationSeconds.isFinite, options.durationSeconds <= 86_400 else {
            throw RenderProbeError.invalidArguments("--duration must be in (0, 86400]")
        }
        guard options.warmupSeconds >= 0, options.warmupSeconds.isFinite, options.warmupSeconds <= 86_400 else {
            throw RenderProbeError.invalidArguments("--warmup must be in [0, 86400]")
        }
        guard options.fps > 0, options.fps.isFinite, options.fps <= 1000 else {
            throw RenderProbeError.invalidArguments("--fps must be in (0, 1000]")
        }

        let configURL = URL(fileURLWithPath: options.configPath)
        let configData: Data
        do {
            configData = try Data(contentsOf: configURL)
        } catch {
            throw RenderProbeError.ioFailure("cannot read config '\(options.configPath)': \(error.localizedDescription)")
        }
        let config: ProbeConfig
        do {
            config = try JSONCoding.decode(ProbeConfig.self, from: configData)
        } catch {
            throw RenderProbeError.invalidConfig("cannot decode \(options.configPath): \(error)")
        }
        guard config.sceneVersion == RenderProbeVersion.sceneVersion else {
            throw RenderProbeError.invalidConfig("config scene_version '\(config.sceneVersion)' does not match this binary's scene version '\(RenderProbeVersion.sceneVersion)'")
        }
        guard config.scene.version == config.sceneVersion else {
            throw RenderProbeError.invalidConfig("config scene.version '\(config.scene.version)' != scene_version '\(config.sceneVersion)'")
        }
        guard config.scene.shaderSourceSha256 == RenderProbeShader.sha256 else {
            throw RenderProbeError.invalidConfig("config shader_source_sha256 does not match this binary's MSL source; recalibrate with this build")
        }
        let params = try config.params.validated()
        let warmupFrames = max(0, Int((options.warmupSeconds * options.fps).rounded()))
        let expectedFrames = max(1, Int((options.durationSeconds * options.fps).rounded()))

        let outURL = URL(fileURLWithPath: options.outDir, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)
        } catch {
            throw RenderProbeError.ioFailure("cannot create output directory '\(options.outDir)': \(error.localizedDescription)")
        }

        // Copy the calibrated config next to the results (the baseline directory
        // is self-contained: config.json + frames.csv + summary.json).
        let configSha = sha256Hex(configData)
        let destinationConfigURL = outURL.appendingPathComponent("config.json")
        var copiedConfig = false
        if destinationConfigURL.standardizedFileURL.path != configURL.standardizedFileURL.path {
            do {
                try configData.write(to: destinationConfigURL, options: .atomic)
                copiedConfig = true
            } catch {
                throw RenderProbeError.ioFailure("cannot write '\(destinationConfigURL.path)': \(error.localizedDescription)")
            }
        }

        let systemInfo = SystemFacts.systemInfo()
        let buildInfo = SystemFacts.buildInfo(shaderSourceSha256: RenderProbeShader.sha256)

        let scene: MetalScene
        do {
            scene = try MetalScene(params: params)
        } catch let error as RenderProbeError {
            throw error
        } catch {
            throw RenderProbeError.metalFailure("scene setup failed: \(error.localizedDescription)")
        }
        let deviceInfo = SystemFacts.deviceInfo(scene.device)
        let deviceMatches = deviceInfo.name == config.device.name && deviceInfo.registryId == config.device.registryId

        stdoutLine("[render-probe] run label=\(options.label) scene=\(RenderProbeVersion.sceneVersion)")
        stdoutLine("[render-probe] device=\(deviceInfo.name) registry_id=\(deviceInfo.registryId) recommended_max_working_set=\(deviceInfo.recommendedMaxWorkingSetSizeBytes) bytes")
        stdoutLine("[render-probe] scene \(params.renderWidth)x\(params.renderHeight) \(params.colorPixelFormat); pool=\(params.resourcePoolTextures) targets; shade_iterations=\(params.shadeIterations); compute_iterations=\(params.computeIterations); instances=\(params.instanceCount); camera_loop_frames=\(params.cameraLoopFrames); seed=\(params.seed)")
        stdoutLine("[render-probe] allocated_size=\(scene.allocatedAfterAllocationBytes) bytes (\(formatFixed(scene.allocatedGiB, 3)) GiB, metric MTLDevice.currentAllocatedSize); recommended_max_working_set=\(scene.recommendedMaxWorkingSetBytes)")
        if !deviceMatches {
            stdoutLine("[render-probe] warning: current device (\(deviceInfo.name), registry \(deviceInfo.registryId)) differs from the calibrated device recorded in config (\(config.device.name), registry \(config.device.registryId))")
        }
        stdoutLine("[render-probe] warmup=\(formatFixed(options.warmupSeconds, 2))s (\(warmupFrames) frames); sampling=\(formatFixed(options.durationSeconds, 2))s (\(expectedFrames) expected ticks); target_fps=\(formatFixed(options.fps, 2)); pacing=mach_wait_until absolute tick grid")
        stdoutLine("[render-probe] writing \(outURL.appendingPathComponent("frames.csv").path) and summary.json ...")

        // ---- frames.csv (streamed every second; header written up front) ----
        let framesURL = outURL.appendingPathComponent("frames.csv")
        let csvHeader = Data((RenderProbeVersion.frameCsvHeader + "\n").utf8)
        do {
            try csvHeader.write(to: framesURL, options: .atomic)
        } catch {
            throw RenderProbeError.ioFailure("cannot write '\(framesURL.path)': \(error.localizedDescription)")
        }
        let csvHandle: FileHandle
        do {
            csvHandle = try FileHandle(forWritingTo: framesURL)
            try csvHandle.seekToEnd()
        } catch {
            throw RenderProbeError.ioFailure("cannot open '\(framesURL.path)' for writing: \(error.localizedDescription)")
        }
        var csvBuffer = ""
        var csvClosed = false
        func closeCSV() {
            guard !csvClosed else { return }
            csvClosed = true
            try? csvHandle.close()
        }
        defer { closeCSV() }

        var progressCount = 0
        let result: PacedResult
        do {
            result = try runPacedLoop(
                scene: scene,
                fps: options.fps,
                warmupFrames: warmupFrames,
                expectedFrames: expectedFrames,
                onSample: { record in
                    csvBuffer += "\(record.frameIndex),\(formatFixed(record.wallMs, 4)),\(formatFixed(record.intervalMs, 4)),\(formatFixed(record.gpuMs, 4))\n"
                    progressCount += 1
                    if progressCount % 30 == 0 {
                        if let data = csvBuffer.data(using: .utf8) {
                            try csvHandle.write(contentsOf: data)
                        }
                        csvBuffer.removeAll(keepingCapacity: true)
                    }
                },
                onProgress: { progress in
                    let p50 = progress.gpuP50MsSoFar.map { formatFixed($0, 3) + " ms" } ?? "n/a"
                    stdoutLine("[render-probe] t=\(formatFixed(progress.elapsedSeconds, 1))s/\(formatFixed(options.durationSeconds, 1))s frames=\(progress.framesRendered)/\(progress.expectedFrames) gpu_p50_so_far=\(p50) dropped_ticks=\(progress.droppedTicks)")
                }
            )
            if !csvBuffer.isEmpty {
                if let data = csvBuffer.data(using: .utf8) {
                    try csvHandle.write(contentsOf: data)
                }
                csvBuffer.removeAll(keepingCapacity: true)
            }
            try csvHandle.synchronize()
        } catch {
            closeCSV()
            throw error
        }
        closeCSV()

        // ---- summary.json ----
        let gpuStats = result.gpuStats
        let intervalStats = result.intervalStats
        let frames = result.frames
        let durationS = result.durationS
        let actualFps = durationS > 0 ? Double(frames) / durationS : 0.0
        let longThreshold = 1.5 * result.tickMs
        let targetInterval = result.tickMs
        let latenessValues = result.samples.map { $0.wallMs - Double($0.tickIndex) * result.tickMs }
        let latenessStats = Stats.metric(latenessValues)
        let pacingQuality = PacingQuality(
            definition: "start_lateness_ms = wall_ms_since_start - tick_index * target_interval_ms for each rendered frame; positive means the frame started after its scheduled tick deadline, negative means it started early. With drops, tick_index jumps by the number of skipped ticks + 1.",
            spinMarginMs: 0.35,
            scheduledTickIntervalMs: result.tickMs,
            startLatenessMs: latenessStats,
            framesStartingBeforeTick: latenessValues.filter { $0 < -0.05 }.count,
            maxAbsStartLatenessMs: latenessValues.map { abs($0) }.max() ?? 0.0
        )
        let dropDefinition = "A scheduled tick (target interval \(formatFixed(targetInterval, 4)) ms) counts as dropped when no frame is started for it: the previous frame's GPU work and CPU encode/commit did not finish before that tick's deadline, so the next frame attaches to the first later tick. dropped_frames = expected_frames - frames = missed_ticks. Long-interval indicator (secondary): a sample whose start-to-start interval_ms exceeds 1.5 x target interval (\(formatFixed(longThreshold, 4)) ms at \(formatFixed(options.fps, 2)) fps); frame 0 has interval_ms 0 and is excluded. A late start that still lands in its scheduled tick is not counted as dropped."
        let gpuP50 = gpuStats.p50Ms
        let memoryTargetMet: Bool? = {
            let gib = scene.allocatedGiB
            return gib >= config.targets.memoryGibMin && gib <= config.targets.memoryGibMax
        }()
        let medianInRange: Bool? = (gpuP50 >= config.targets.gpuMsMedianMin && gpuP50 <= config.targets.gpuMsMedianMax)

        let memory = MemorySummary(
            metric: "MTLDevice.currentAllocatedSize",
            measurementPoints: "before allocation (device baseline), after all Metal resources are created (scene setup), after warmup, every 30 sampled frames, and at measurement end; process RSS/phys_footprint read from task_info(TASK_VM_INFO)",
            allocatedBytesBefore: scene.allocatedBeforeBytes,
            allocatedBytesAfterAllocation: scene.allocatedAfterAllocationBytes,
            allocatedBytesAfterWarmup: result.allocatedAfterWarmupBytes,
            allocatedBytesEnd: result.allocatedEndBytes,
            allocatedBytesPeakObserved: max(result.allocatedPeakBytes, scene.allocatedAfterAllocationBytes),
            recommendedMaxWorkingSetBytes: scene.recommendedMaxWorkingSetBytes,
            processResidentBytesEnd: result.residentEndBytes,
            processPhysicalFootprintBytesEnd: result.footprintEndBytes,
            processPhysicalFootprintPeakObservedBytes: max(result.footprintPeakBytes, scene.processFootprintAfterAllocationBytes),
            renderResourceBytesTheoretical: scene.theoreticalColorTargetRingBytes + UInt64(params.renderWidth) * UInt64(params.renderHeight) * 4
        )

        let summary = RunSummary(
            schemaVersion: RenderProbeVersion.schemaVersion,
            label: options.label,
            sceneVersion: RenderProbeVersion.sceneVersion,
            targetFps: options.fps,
            requestedDurationS: options.durationSeconds,
            requestedWarmupS: options.warmupSeconds,
            expectedFrames: result.expectedFrames,
            frames: frames,
            warmupFramesRendered: result.warmupFramesRendered,
            warmupDroppedTicks: result.warmupDroppedTicks,
            durationS: durationS,
            actualFps: actualFps,
            wallSpanMs: result.wallSpanMs,
            gpuMs: gpuStats,
            gpuMsP50: gpuP50,
            gpuMsP95: gpuStats.p95Ms,
            gpuMsP99: gpuStats.p99Ms,
            gpuMsMax: gpuStats.maxMs,
            intervalMs: intervalStats,
            droppedFrames: result.droppedFrames,
            dropDefinition: dropDefinition,
            longIntervalFrames: result.longIntervalFrames,
            longIntervalThresholdMs: longThreshold,
            dropDetection: DropDetection(
                definition: "Primary: missed scheduled tick (expected_frames - frames = missed_ticks). Secondary indicator: interval_ms > 1.5 x target interval. See drop_definition for the full wording.",
                droppedFrames: result.droppedFrames,
                missedTicks: result.droppedTicks,
                longIntervalFrames: result.longIntervalFrames,
                droppedFrameDefinition: "A tick in [0, expected_frames) is dropped when no frame starts for it because the previous frame's GPU work + CPU encoding overran that tick's deadline; dropped_frames = expected_frames - frames.",
                longIntervalDefinition: "interval_ms > 1.5 * target_interval_ms (start-to-start wall interval; frame 0 excluded because its interval_ms is 0).",
                targetIntervalMs: targetInterval,
                longIntervalThresholdMs: longThreshold,
                expectedFrames: result.expectedFrames,
                renderedFrames: frames,
                framesWithGpuOverOneTick: result.framesWithGpuOverOneTick,
                firstDroppedTickIndex: result.firstDroppedTickIndex,
                droppedTickIndicesPreview: result.droppedTickIndicesPreview
            ),
            allocatedBytes: scene.allocatedAfterAllocationBytes,
            allocatedGib: scene.allocatedGiB,
            memoryTargetMet: memoryTargetMet,
            memory: memory,
            gpuTiming: GpuTimingInfo(
                metric: "gpu_ms = (gpuEndTime - gpuStartTime) * 1000",
                source: "MTLCommandBuffer.gpuStartTime / gpuEndTime, read after waitUntilCompleted() reports .completed",
                frameScope: "one command buffer per frame: compute simulation pass + full-screen sky render + instanced geometry render",
                measuredAfterCompletion: true,
                commandBuffersPerFrame: 1
            ),
            percentileMethod: "nearest-rank without interpolation: sorted[ceil(p*n)-1]; P50 uses the lower middle for even n. Computed over sampled frames only (warmup excluded). interval_ms stats exclude frame 0. Frame 0 interval_ms is written as 0.",
            pacingMethod: "Absolute mach_absolute_time tick grid at target fps anchored at the first sampled frame; each frame sleeps with mach_wait_until to 0.35 ms before its tick deadline (mach timebase \(MachClock.timebase.numer)/\(MachClock.timebase.denom)) and busy-spins the last 0.35 ms to reduce wake jitter; missed ticks are skipped and counted. Warmup also runs on a tick grid and is not recorded.",
            pacingQuality: pacingQuality,
            device: deviceInfo,
            deviceMatchesCalibration: deviceMatches,
            system: systemInfo,
            build: buildInfo,
            params: params,
            scene: config.scene,
            calibrationTargets: config.targets,
            calibrationQuick: config.calibration?.quick,
            gpuMedianInCalibrationRange: medianInRange,
            config: ConfigRef(path: configURL.standardizedFileURL.path, sha256: configSha, copiedToOutput: copiedConfig),
            frameCsv: "frames.csv",
            timestamps: Timestamps(
                runStartedAt: iso8601String(result.runStartedAt),
                warmupStartedAt: iso8601String(result.warmupStartedAt),
                measurementStartedAt: iso8601String(result.measurementStartedAt),
                measurementEndedAt: iso8601String(result.measurementEndedAt),
                runFinishedAt: iso8601String(Date()),
                timeZone: TimeZone.current.identifier,
                unixEpochMeasurementStart: result.measurementStartedAt.timeIntervalSince1970,
                unixEpochMeasurementEnd: result.measurementEndedAt.timeIntervalSince1970
            )
        )

        let summaryURL = outURL.appendingPathComponent("summary.json")
        do {
            let data = try JSONCoding.encode(summary)
            try data.write(to: summaryURL, options: .atomic)
        } catch {
            throw RenderProbeError.ioFailure("cannot write summary.json: \(error.localizedDescription)")
        }

        stdoutLine("[render-probe] done: frames=\(frames)/\(result.expectedFrames) duration=\(formatFixed(durationS, 3))s actual_fps=\(formatFixed(actualFps, 3))")
        stdoutLine("[render-probe] gpu_ms p50=\(formatFixed(gpuStats.p50Ms, 3)) p95=\(formatFixed(gpuStats.p95Ms, 3)) p99=\(formatFixed(gpuStats.p99Ms, 3)) max=\(formatFixed(gpuStats.maxMs, 3)) | dropped_frames=\(result.droppedFrames) long_interval_frames=\(result.longIntervalFrames) gpu_over_tick_frames=\(result.framesWithGpuOverOneTick)")
        stdoutLine("[render-probe] allocated_bytes=\(scene.allocatedAfterAllocationBytes) (\(formatFixed(scene.allocatedGiB, 3)) GiB) memory_target_met=\(memoryTargetMet.map { String($0) } ?? "n/a") gpu_median_in_range=\(medianInRange.map { String($0) } ?? "n/a")")
        stdoutLine("[render-probe] wrote \(outURL.appendingPathComponent("config.json").path), \(framesURL.path), \(summaryURL.path)")
    }
}
