import Foundation

// MARK: - Paced measurement kernel (shared by `run` and `calibrate`)

struct SampleRecord {
  var frameIndex: Int
  var tickIndex: Int
  var wallMs: Double
  var intervalMs: Double
  var gpuMs: Double
}

struct PacedFrameDetails {
  var startTicks: UInt64
  var endTicks: UInt64
  var memoryTicks: UInt64
  var allocatedBytes: UInt64
  var memory: ProcessMemory.Snapshot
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
  var tickPeriodTicks: UInt64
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
  stopFile: String? = nil,
  onSample: ((SampleRecord, PacedFrameDetails?) throws -> Void)? = nil,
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
    _ = try scene.renderFrame(
      frameIndex: frameIndex, shadeIterationsOverride: shadeIterationsOverride)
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
    if MachClock.now() < alignment {
      MachClock.sleepUntil(alignment, spinMarginMs: tickSpinMarginMs)
    }
  }
  let allocatedAfterWarmup = scene.allocatedBytes
  let snapshotAfterWarmup = ProcessMemory.snapshot()
  allocatedPeak = max(allocatedPeak, allocatedAfterWarmup)
  footprintPeak = max(footprintPeak, snapshotAfterWarmup.physicalFootprintBytes)

  // ---- Sampling: absolute tick grid; skip missed ticks and count them ----
  let t0 = MachClock.now()
  let measurementStartedAt = Date()
  var measuredTicks = expectedFrames
  var samples: [SampleRecord] = []
  // A controlled run may set a generous timeout without actually needing all those frames.
  samples.reserveCapacity(min(expectedFrames, 36_000))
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

    let timing = try scene.renderFrame(
      frameIndex: ordinal, shadeIterationsOverride: shadeIterationsOverride)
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
    let record = SampleRecord(
      frameIndex: ordinal, tickIndex: tickIndex, wallMs: wallMs, intervalMs: intervalMs,
      gpuMs: timing.gpuMs)
    samples.append(record)
    var timingInfo: PacedFrameDetails?
    if sampleMemory && (stopFile != nil || ordinal % 30 == 0 || ordinal == expectedFrames - 1) {
      let allocated = scene.allocatedBytes
      let snapshot = ProcessMemory.snapshot()
      allocatedPeak = max(allocatedPeak, allocated)
      footprintPeak = max(footprintPeak, snapshot.physicalFootprintBytes)
      if stopFile != nil {
        timingInfo = PacedFrameDetails(
          startTicks: frameStart, endTicks: afterFrame, memoryTicks: MachClock.now(),
          allocatedBytes: allocated, memory: snapshot)
      }
    }
    try onSample?(record, timingInfo)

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

    if let stopFile, ordinal % 30 == 0, FileManager.default.fileExists(atPath: stopFile) {
      // Finish on the next tick, preserving every skipped tick through this frame.
      measuredTicks = min(expectedFrames, tickIndex)
      break
    }
    let isLast = tickIndex >= expectedFrames
    if let onProgress, afterFrame - lastProgressTicks >= progressIntervalTicks || isLast {
      let gpuValues = samples.map(\.gpuMs).sorted()
      let p50 = gpuValues.isEmpty ? nil : Stats.percentile(gpuValues, 0.5)
      onProgress(
        PacedProgress(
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
  let windowEndTicks = t0 + UInt64(measuredTicks) * tickTicks
  let endTicks = max(windowEndTicks, lastFrameCompletedTicks)
  if MachClock.now() < endTicks {
    MachClock.sleepUntil(endTicks)
  }
  let measurementEndTicks = endTicks
  let measurementEndedAt = measurementStartedAt.addingTimeInterval(
    MachClock.ticksToSeconds(measurementEndTicks - t0))
  let allocatedEnd = scene.allocatedBytes
  let endSnapshot = ProcessMemory.snapshot()
  allocatedPeak = max(allocatedPeak, allocatedEnd)
  footprintPeak = max(footprintPeak, endSnapshot.physicalFootprintBytes)
  let runEndTicks = MachClock.now()
  let runEndedAt = Date()

  let expectedDropped = max(0, measuredTicks - samples.count)
  if expectedDropped != droppedTicks {
    stdoutLine(
      "[render-probe] warning: dropped tick accounting mismatch (tracked \(droppedTicks), expected_frames-frames \(expectedDropped))"
    )
    droppedTicks = expectedDropped
  }

  return PacedResult(
    samples: samples,
    expectedFrames: measuredTicks,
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
    tickPeriodTicks: tickTicks,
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
