import CryptoKit
import Foundation

// MARK: - Output helpers

func stdoutLine(_ message: String) {
  print(message)
  fflush(stdout)
}

func sha256Hex(_ data: Data) -> String {
  SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private let gibibyte: Double = 1_073_741_824.0

// MARK: - `render-probe run`

enum ProbeRunner {
  static func run(options: RunOptions) throws {
    guard options.durationSeconds > 0, options.durationSeconds.isFinite,
      options.durationSeconds <= 86_400
    else {
      throw RenderProbeError.invalidArguments("--duration must be in (0, 86400]")
    }
    guard options.warmupSeconds >= 0, options.warmupSeconds.isFinite,
      options.warmupSeconds <= 86_400
    else {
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
      throw RenderProbeError.ioFailure(
        "cannot read config '\(options.configPath)': \(error.localizedDescription)")
    }
    let config: ProbeConfig
    do {
      config = try JSONCoding.decode(ProbeConfig.self, from: configData)
    } catch {
      throw RenderProbeError.invalidConfig("cannot decode \(options.configPath): \(error)")
    }
    guard config.sceneVersion == RenderProbeVersion.sceneVersion else {
      throw RenderProbeError.invalidConfig(
        "config scene_version '\(config.sceneVersion)' does not match this binary's scene version '\(RenderProbeVersion.sceneVersion)'"
      )
    }
    guard config.scene.version == config.sceneVersion else {
      throw RenderProbeError.invalidConfig(
        "config scene.version '\(config.scene.version)' != scene_version '\(config.sceneVersion)'")
    }
    guard config.scene.shaderSourceSha256 == RenderProbeShader.sha256 else {
      throw RenderProbeError.invalidConfig(
        "config shader_source_sha256 does not match this binary's MSL source; recalibrate with this build"
      )
    }
    let params = try config.params.validated()
    let warmupFrames = max(0, Int((options.warmupSeconds * options.fps).rounded()))
    let expectedFrames = max(1, Int((options.durationSeconds * options.fps).rounded()))

    let outURL = URL(fileURLWithPath: options.outDir, isDirectory: true)
    do {
      try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)
    } catch {
      throw RenderProbeError.ioFailure(
        "cannot create output directory '\(options.outDir)': \(error.localizedDescription)")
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
        throw RenderProbeError.ioFailure(
          "cannot write '\(destinationConfigURL.path)': \(error.localizedDescription)")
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
    let deviceMatches =
      deviceInfo.name == config.device.name && deviceInfo.registryId == config.device.registryId

    stdoutLine("[render-probe] run label=\(options.label) scene=\(RenderProbeVersion.sceneVersion)")
    stdoutLine(
      "[render-probe] device=\(deviceInfo.name) registry_id=\(deviceInfo.registryId) recommended_max_working_set=\(deviceInfo.recommendedMaxWorkingSetSizeBytes) bytes"
    )
    stdoutLine(
      "[render-probe] scene \(params.renderWidth)x\(params.renderHeight) \(params.colorPixelFormat); pool=\(params.resourcePoolTextures) targets; shade_iterations=\(params.shadeIterations); compute_iterations=\(params.computeIterations); instances=\(params.instanceCount); camera_loop_frames=\(params.cameraLoopFrames); seed=\(params.seed)"
    )
    stdoutLine(
      "[render-probe] allocated_size=\(scene.allocatedAfterAllocationBytes) bytes (\(formatFixed(scene.allocatedGiB, 3)) GiB, metric MTLDevice.currentAllocatedSize); recommended_max_working_set=\(scene.recommendedMaxWorkingSetBytes)"
    )
    if !deviceMatches {
      stdoutLine(
        "[render-probe] warning: current device (\(deviceInfo.name), registry \(deviceInfo.registryId)) differs from the calibrated device recorded in config (\(config.device.name), registry \(config.device.registryId))"
      )
    }
    stdoutLine(
      "[render-probe] warmup=\(formatFixed(options.warmupSeconds, 2))s (\(warmupFrames) frames); sampling=\(formatFixed(options.durationSeconds, 2))s (\(expectedFrames) expected ticks); target_fps=\(formatFixed(options.fps, 2)); pacing=mach_wait_until absolute tick grid"
    )
    stdoutLine(
      "[render-probe] writing \(outURL.appendingPathComponent("frames.csv").path) and summary.json ..."
    )

    // ---- frames.csv (streamed every second; header written up front) ----
    let framesURL = outURL.appendingPathComponent("frames.csv")
    let timingHeader = options.stopFile == nil ? "" :
      ",tick_index,start_ticks,end_ticks,memory_ticks,allocated_bytes,rss_bytes,footprint_bytes"
    let csvHeader = Data((RenderProbeVersion.frameCsvHeader + timingHeader + "\n").utf8)
    do {
      try csvHeader.write(to: framesURL, options: .atomic)
    } catch {
      throw RenderProbeError.ioFailure(
        "cannot write '\(framesURL.path)': \(error.localizedDescription)")
    }
    let csvHandle: FileHandle
    do {
      csvHandle = try FileHandle(forWritingTo: framesURL)
      try csvHandle.seekToEnd()
    } catch {
      throw RenderProbeError.ioFailure(
        "cannot open '\(framesURL.path)' for writing: \(error.localizedDescription)")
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
        stopFile: options.stopFile,
        onSample: { record, timing in
          csvBuffer +=
            "\(record.frameIndex),\(formatFixed(record.wallMs, 4)),\(formatFixed(record.intervalMs, 4)),\(formatFixed(record.gpuMs, 4))"
          if let timing {
            csvBuffer +=
              ",\(record.tickIndex),\(timing.startTicks),\(timing.endTicks),\(timing.memoryTicks),\(timing.allocatedBytes),\(timing.memory.residentBytes),\(timing.memory.physicalFootprintBytes)"
          }
          csvBuffer += "\n"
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
          stdoutLine(
            "[render-probe] t=\(formatFixed(progress.elapsedSeconds, 1))s/\(formatFixed(options.durationSeconds, 1))s frames=\(progress.framesRendered)/\(progress.expectedFrames) gpu_p50_so_far=\(p50) dropped_ticks=\(progress.droppedTicks)"
          )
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
      definition:
        "start_lateness_ms = wall_ms_since_start - tick_index * target_interval_ms for each rendered frame; positive means the frame started after its scheduled tick deadline, negative means it started early. With drops, tick_index jumps by the number of skipped ticks + 1.",
      spinMarginMs: 0.35,
      scheduledTickIntervalMs: result.tickMs,
      startLatenessMs: latenessStats,
      framesStartingBeforeTick: latenessValues.filter { $0 < -0.05 }.count,
      maxAbsStartLatenessMs: latenessValues.map { abs($0) }.max() ?? 0.0
    )
    let dropDefinition =
      "A scheduled tick (target interval \(formatFixed(targetInterval, 4)) ms) counts as dropped when no frame is started for it: the previous frame's GPU work and CPU encode/commit did not finish before that tick's deadline, so the next frame attaches to the first later tick. dropped_frames = expected_frames - frames = missed_ticks. Long-interval indicator (secondary): a sample whose start-to-start interval_ms exceeds 1.5 x target interval (\(formatFixed(longThreshold, 4)) ms at \(formatFixed(options.fps, 2)) fps); frame 0 has interval_ms 0 and is excluded. A late start that still lands in its scheduled tick is not counted as dropped."
    let gpuP50 = gpuStats.p50Ms
    let memoryTargetMet: Bool? = {
      let gib = scene.allocatedGiB
      return gib >= config.targets.memoryGibMin && gib <= config.targets.memoryGibMax
    }()
    let medianInRange: Bool? =
      (gpuP50 >= config.targets.gpuMsMedianMin && gpuP50 <= config.targets.gpuMsMedianMax)

    let sampleFrequency = options.stopFile == nil ? "every 30 sampled frames" : "every sampled frame"
    let memory = MemorySummary(
      metric: "MTLDevice.currentAllocatedSize",
      measurementPoints:
        "before allocation (device baseline), after all Metal resources are created (scene setup), after warmup, \(sampleFrequency), and at measurement end; process RSS/phys_footprint read from task_info(TASK_VM_INFO)",
      allocatedBytesBefore: scene.allocatedBeforeBytes,
      allocatedBytesAfterAllocation: scene.allocatedAfterAllocationBytes,
      allocatedBytesAfterWarmup: result.allocatedAfterWarmupBytes,
      allocatedBytesEnd: result.allocatedEndBytes,
      allocatedBytesPeakObserved: max(
        result.allocatedPeakBytes, scene.allocatedAfterAllocationBytes),
      recommendedMaxWorkingSetBytes: scene.recommendedMaxWorkingSetBytes,
      processResidentBytesEnd: result.residentEndBytes,
      processPhysicalFootprintBytesEnd: result.footprintEndBytes,
      processPhysicalFootprintPeakObservedBytes: max(
        result.footprintPeakBytes, scene.processFootprintAfterAllocationBytes),
      renderResourceBytesTheoretical: scene.theoreticalColorTargetRingBytes + UInt64(
        params.renderWidth) * UInt64(params.renderHeight) * 4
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
        definition:
          "Primary: missed scheduled tick (expected_frames - frames = missed_ticks). Secondary indicator: interval_ms > 1.5 x target interval. See drop_definition for the full wording.",
        droppedFrames: result.droppedFrames,
        missedTicks: result.droppedTicks,
        longIntervalFrames: result.longIntervalFrames,
        droppedFrameDefinition:
          "A tick in [0, expected_frames) is dropped when no frame starts for it because the previous frame's GPU work + CPU encoding overran that tick's deadline; dropped_frames = expected_frames - frames.",
        longIntervalDefinition:
          "interval_ms > 1.5 * target_interval_ms (start-to-start wall interval; frame 0 excluded because its interval_ms is 0).",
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
        source:
          "MTLCommandBuffer.gpuStartTime / gpuEndTime, read after waitUntilCompleted() reports .completed",
        frameScope:
          "one command buffer per frame: compute simulation pass + full-screen sky render + instanced geometry render",
        measuredAfterCompletion: true,
        commandBuffersPerFrame: 1
      ),
      percentileMethod:
        "nearest-rank without interpolation: sorted[ceil(p*n)-1]; P50 uses the lower middle for even n. Computed over sampled frames only (warmup excluded). interval_ms stats exclude frame 0. Frame 0 interval_ms is written as 0.",
      pacingMethod:
        "Absolute mach_absolute_time tick grid at target fps anchored at the first sampled frame; each frame sleeps with mach_wait_until to 0.35 ms before its tick deadline (mach timebase \(MachClock.timebase.numer)/\(MachClock.timebase.denom)) and busy-spins the last 0.35 ms to reduce wake jitter; missed ticks are skipped and counted. Warmup also runs on a tick grid and is not recorded.",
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
      config: ConfigRef(
        path: configURL.standardizedFileURL.path, sha256: configSha, copiedToOutput: copiedConfig),
      frameCsv: "frames.csv",
      timestamps: Timestamps(
        runStartedAt: iso8601String(result.runStartedAt),
        warmupStartedAt: iso8601String(result.warmupStartedAt),
        measurementStartedAt: iso8601String(result.measurementStartedAt),
        measurementEndedAt: iso8601String(result.measurementEndedAt),
        runFinishedAt: iso8601String(Date()),
        timeZone: TimeZone.current.identifier,
        unixEpochMeasurementStart: result.measurementStartedAt.timeIntervalSince1970,
        unixEpochMeasurementEnd: result.measurementEndedAt.timeIntervalSince1970,
        measurementStartTicks: result.measurementStartTicks,
        measurementEndTicks: result.measurementEndTicks,
        tickPeriodTicks: result.tickPeriodTicks
      )
    )

    let summaryURL = outURL.appendingPathComponent("summary.json")
    do {
      let data = try JSONCoding.encode(summary)
      try data.write(to: summaryURL, options: .atomic)
    } catch {
      throw RenderProbeError.ioFailure("cannot write summary.json: \(error.localizedDescription)")
    }

    stdoutLine(
      "[render-probe] done: frames=\(frames)/\(result.expectedFrames) duration=\(formatFixed(durationS, 3))s actual_fps=\(formatFixed(actualFps, 3))"
    )
    stdoutLine(
      "[render-probe] gpu_ms p50=\(formatFixed(gpuStats.p50Ms, 3)) p95=\(formatFixed(gpuStats.p95Ms, 3)) p99=\(formatFixed(gpuStats.p99Ms, 3)) max=\(formatFixed(gpuStats.maxMs, 3)) | dropped_frames=\(result.droppedFrames) long_interval_frames=\(result.longIntervalFrames) gpu_over_tick_frames=\(result.framesWithGpuOverOneTick)"
    )
    stdoutLine(
      "[render-probe] allocated_bytes=\(scene.allocatedAfterAllocationBytes) (\(formatFixed(scene.allocatedGiB, 3)) GiB) memory_target_met=\(memoryTargetMet.map { String($0) } ?? "n/a") gpu_median_in_range=\(medianInRange.map { String($0) } ?? "n/a")"
    )
    stdoutLine(
      "[render-probe] wrote \(outURL.appendingPathComponent("config.json").path), \(framesURL.path), \(summaryURL.path)"
    )
  }
}
