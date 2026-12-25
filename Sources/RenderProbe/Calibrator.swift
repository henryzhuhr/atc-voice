import Foundation
import Metal

struct CalibrationTrial: Codable {
    var sequence: Int
    var stage: String
    var shadeIterations: Int
    var warmupFrames: Int
    var expectedFrames: Int
    var fps: Double
    var renderedFrames: Int
    var durationS: Double
    var gpuMsP50: Double
    var gpuMsP95: Double
    var gpuMsP99: Double
    var gpuMsMax: Double
    var droppedFrames: Int
    var longIntervalFrames: Int
    var note: String?
}

struct CalibrationMemory: Codable {
    var targetMinGib: Double
    var targetMaxGib: Double
    var targetBytes: UInt64
    var bytesPerColorTarget: UInt64
    var depthBytes: UInt64
    var initialPoolTextures: Int
    var poolTextures: Int
    var poolRebuildAttempts: Int
    var theoreticalColorRingBytes: UInt64
    var measuredAllocatedBeforeBytes: UInt64
    var measuredAllocatedAfterAllocationBytes: UInt64
    var measuredAllocatedDeltaBytes: UInt64
    var measuredAllocatedGib: Double
    var recommendedMaxWorkingSetBytes: UInt64
    var processPhysicalFootprintAfterVerificationBytes: UInt64
    var memoryTargetMet: Bool
}

struct CalibrationReport: Codable {
    var schemaVersion: Int
    var quick: Bool
    var manualShadeIterations: Bool
    var targets: CalibrationTargets
    var method: String
    var startedAt: String
    var finishedAt: String
    var wallSeconds: Double
    var shadeIterations: Int
    var targetMet: Bool
    var memoryTargetMet: Bool
    var memory: CalibrationMemory
    var selectionReason: String
    var trials: [CalibrationTrial]
    var finalVerification: CalibrationTrial
    var finalVerificationPassed: Bool
    var verificationDropFree: Bool
    var verificationAttempts: Int
    var configSha256: String
    var calibrationFile: String
    var configFile: String
    var loadAverageAtStart: [Double]
    var loadAverageAtEnd: [Double]
    var notes: [String]
}

enum ProbeCalibrator {
    private static let giB = 1_073_741_824.0
    private static let targetMemoryBytes: UInt64 = UInt64(1.45 * 1_073_741_824.0)
    private static let maxSearchIterations = 2048

    private static func loadAverage() -> [Double] {
        var loads = [Double](repeating: 0.0, count: 3)
        let count = getloadavg(&loads, 3)
        return count > 0 ? Array(loads.prefix(Int(count))) : []
    }

    static func run(options: CalibrateOptions) throws {
        let startedAt = Date()
        let startedTicks = MachClock.now()
        let targets = CalibrationTargets.standard
        let quick = options.quick
        if let manual = options.manualShadeIterations {
            guard manual >= 0, manual <= 4096 else {
                throw RenderProbeError.invalidArguments("--shade-iterations must be in 0..4096")
            }
        }

        let outURL = URL(fileURLWithPath: options.outDir, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)
        } catch {
            throw RenderProbeError.ioFailure("cannot create output directory '\(options.outDir)': \(error.localizedDescription)")
        }

        let systemInfo = SystemFacts.systemInfo()
        let buildInfo = SystemFacts.buildInfo(shaderSourceSha256: RenderProbeShader.sha256)
        let loadStart = loadAverage()

        // ---- Memory sizing: pick the color-target ring count that lands the
        // device's tracked allocation in the 1-2 GiB calibration window. ----
        let templateBase = SceneParams.template()
        let bytesPerColorTarget = UInt64(templateBase.renderWidth) * UInt64(templateBase.renderHeight) * 8
        let depthBytes = UInt64(templateBase.renderWidth) * UInt64(templateBase.renderHeight) * 4
        let initialPoolTextures = max(2, Int((Double(targetMemoryBytes) / Double(bytesPerColorTarget)).rounded()))
        var poolTextures = initialPoolTextures
        var rebuildAttempts = 0

        var sceneOptional: MetalScene? = try MetalScene(params: SceneParams.template(resourcePoolTextures: poolTextures))
        var memoryTargetMet = false
        while rebuildAttempts < 5 {
            guard let scene = sceneOptional else { break }
            let gib = Double(scene.allocatedAfterAllocationBytes) / giB
            if gib >= targets.memoryGibMin && gib <= targets.memoryGibMax {
                memoryTargetMet = true
                break
            }
            // Move the allocation toward the 1.45 GiB target in units of one color target.
            let deltaBytes = Double(targetMemoryBytes) - Double(scene.allocatedAfterAllocationBytes)
            var deltaTextures = Int((deltaBytes / Double(bytesPerColorTarget)).rounded())
            if deltaTextures == 0 { deltaTextures = deltaBytes >= 0 ? 1 : -1 }
            let newCount = max(2, min(64, poolTextures + deltaTextures))
            if newCount == poolTextures { break }
            poolTextures = newCount
            sceneOptional = nil
            rebuildAttempts += 1
            sceneOptional = try MetalScene(params: SceneParams.template(resourcePoolTextures: poolTextures))
        }
        guard let scene = sceneOptional else {
            throw RenderProbeError.metalFailure("calibration scene was released unexpectedly")
        }
        let allocatedGib = scene.allocatedGiB
        memoryTargetMet = allocatedGib >= targets.memoryGibMin && allocatedGib <= targets.memoryGibMax
        var memory = CalibrationMemory(
            targetMinGib: targets.memoryGibMin,
            targetMaxGib: targets.memoryGibMax,
            targetBytes: targetMemoryBytes,
            bytesPerColorTarget: bytesPerColorTarget,
            depthBytes: depthBytes,
            initialPoolTextures: initialPoolTextures,
            poolTextures: poolTextures,
            poolRebuildAttempts: rebuildAttempts,
            theoreticalColorRingBytes: scene.theoreticalColorTargetRingBytes,
            measuredAllocatedBeforeBytes: scene.allocatedBeforeBytes,
            measuredAllocatedAfterAllocationBytes: scene.allocatedAfterAllocationBytes,
            measuredAllocatedDeltaBytes: scene.allocatedAfterAllocationBytes - scene.allocatedBeforeBytes,
            measuredAllocatedGib: allocatedGib,
            recommendedMaxWorkingSetBytes: scene.recommendedMaxWorkingSetBytes,
            processPhysicalFootprintAfterVerificationBytes: 0,
            memoryTargetMet: memoryTargetMet
        )
        let deviceInfo = SystemFacts.deviceInfo(scene.device)

        stdoutLine("[render-probe] calibrate quick=\(quick) scene=\(RenderProbeVersion.sceneVersion) device=\(deviceInfo.name) registry_id=\(deviceInfo.registryId)")
        stdoutLine("[render-probe] memory: pool=\(poolTextures) x \(templateBase.renderWidth)x\(templateBase.renderHeight) rgba16Float (\(bytesPerColorTarget / 1_048_576) MiB each) + depth \(depthBytes / 1_048_576) MiB; measured currentAllocatedSize=\(scene.allocatedAfterAllocationBytes) bytes (\(formatFixed(allocatedGib, 3)) GiB) vs target [\(targets.memoryGibMin), \(targets.memoryGibMax)] GiB -> \(memoryTargetMet ? "in range" : "OUT OF RANGE")")

        // ---- Trial timing sizes ----
        let trialWarmFrames: Int
        let trialSampleFrames: Int
        let verifyWarmFrames: Int
        let verifySampleFrames: Int
        if quick {
            trialWarmFrames = 20
            trialSampleFrames = 60
            verifyWarmFrames = 60
            verifySampleFrames = 150
        } else {
            trialWarmFrames = 60
            trialSampleFrames = 180
            verifyWarmFrames = 300
            verifySampleFrames = 600
        }
        let fps = targets.targetFps
        let low = targets.gpuMsMedianMin
        let high = targets.gpuMsMedianMax
        let goal = targets.gpuMsGoal

        var trials: [CalibrationTrial] = []
        var searchCache: [Int: CalibrationTrial] = [:]
        var sequence = 0

        func measure(iterations: Int, warmupFrames: Int, sampleFrames: Int, stage: String, note: String? = nil) throws -> CalibrationTrial {
            let result = try runPacedLoop(
                scene: scene,
                fps: fps,
                warmupFrames: warmupFrames,
                expectedFrames: sampleFrames,
                shadeIterationsOverride: iterations,
                sampleMemory: false
            )
            let gpu = result.gpuStats
            sequence += 1
            let trial = CalibrationTrial(
                sequence: sequence,
                stage: stage,
                shadeIterations: iterations,
                warmupFrames: warmupFrames,
                expectedFrames: sampleFrames,
                fps: fps,
                renderedFrames: result.frames,
                durationS: result.durationS,
                gpuMsP50: gpu.p50Ms,
                gpuMsP95: gpu.p95Ms,
                gpuMsP99: gpu.p99Ms,
                gpuMsMax: gpu.maxMs,
                droppedFrames: result.droppedFrames,
                longIntervalFrames: result.longIntervalFrames,
                note: note
            )
            trials.append(trial)
            stdoutLine("[render-probe] trial #\(trial.sequence) \(stage) shade_iterations=\(iterations) warm=\(warmupFrames)f sample=\(sampleFrames)f -> gpu p50=\(formatFixed(trial.gpuMsP50, 3)) p95=\(formatFixed(trial.gpuMsP95, 3)) max=\(formatFixed(trial.gpuMsMax, 3)) ms dropped=\(trial.droppedFrames)")
            return trial
        }

        func searchEval(_ iterations: Int, note: String? = nil) throws -> CalibrationTrial {
            if let cached = searchCache[iterations] { return cached }
            let trial = try measure(iterations: iterations, warmupFrames: trialWarmFrames, sampleFrames: trialSampleFrames, stage: "search", note: note)
            searchCache[iterations] = trial
            return trial
        }

        func inRange(_ p50: Double) -> Bool { p50 >= low && p50 <= high }

        func distanceToRange(_ p50: Double) -> Double {
            if p50 < low { return low - p50 }
            if p50 > high { return p50 - high }
            return 0
        }

        /// Prefer in-range trials, then closest to the 8 ms goal; if none are in
        /// range, prefer the one closest to the range.
        func better(_ a: Double, _ b: Double) -> Bool {
            let da = distanceToRange(a)
            let db = distanceToRange(b)
            if abs(da - db) > 1e-9 { return da < db }
            return abs(a - goal) < abs(b - goal)
        }

        var chosenIterations: Int
        var selectionReason: String
        var methodDescription: String

        if let manual = options.manualShadeIterations {
            chosenIterations = manual
            selectionReason = "manual --shade-iterations \(manual); search skipped"
            methodDescription = "Manual shading-iteration selection followed by one run-like verification (no search)."
            stdoutLine("[render-probe] manual shade_iterations=\(manual); skipping search")
        } else {
            // 1) Establish that the lowest load is not already above the target range.
            let first = try searchEval(1, note: "lowest-load anchor")
            if first.gpuMsP50 > high {
                chosenIterations = 1
                selectionReason = "shade_iterations=1 median \(formatFixed(first.gpuMsP50, 3)) ms already exceeds \(high) ms; keeping the minimum load"
            } else {
                // 2) Bracket: find an iteration count whose median exceeds the upper bound.
                var lower = 1
                var upper: Int?
                var iteration = 8
                var evaluated: Set<Int> = [1]
                while iteration <= maxSearchIterations {
                    let trial = try searchEval(iteration)
                    evaluated.insert(iteration)
                    if trial.gpuMsP50 > high {
                        upper = iteration
                        break
                    }
                    lower = iteration
                    if iteration == maxSearchIterations { break }
                    iteration = min(maxSearchIterations, iteration * 2)
                }
                if upper == nil, !evaluated.contains(maxSearchIterations) {
                    let trial = try searchEval(maxSearchIterations)
                    if trial.gpuMsP50 > high {
                        upper = maxSearchIterations
                    } else {
                        lower = maxSearchIterations
                    }
                }

                if let highBound = upper {
                    // 3) Binary search for the largest iteration count whose median is <= high.
                    var lo = lower
                    var hi = highBound
                    while hi - lo > 1 {
                        let mid = (lo + hi) / 2
                        let trial = try searchEval(mid)
                        if trial.gpuMsP50 > high { hi = mid } else { lo = mid }
                    }
                    lower = lo
                    // 4) Walk down from the boundary so the in-range region is
                    //    sampled on both sides of the goal. Stop once the median
                    //    falls below the lower bound, or after a modest number of
                    //    extra trials (bounded calibration time).
                    var candidate = lower - 1
                    var extraTrials = 0
                    while candidate >= 1 && extraTrials < 8 {
                        let trial = try searchEval(candidate)
                        extraTrials += 1
                        if trial.gpuMsP50 < low { break }
                        if trial.gpuMsP50 <= goal {
                            if candidate - 1 >= 1 { _ = try searchEval(candidate - 1) }
                            break
                        }
                        candidate -= 1
                    }
                }

                // 5) Pick the evaluated trial inside the target range closest to the goal,
                //    otherwise the one closest to the target range.
                let pool = Array(searchCache.values)
                guard let best = pool.min(by: { better($0.gpuMsP50, $1.gpuMsP50) }) else {
                    throw RenderProbeError.metalFailure("calibration search produced no trials")
                }
                chosenIterations = best.shadeIterations
                if inRange(best.gpuMsP50) {
                    selectionReason = "search trial inside [\(low), \(high)] ms closest to goal \(goal) ms (p50 \(formatFixed(best.gpuMsP50, 3)) ms)"
                } else {
                    selectionReason = "no search trial landed inside [\(low), \(high)] ms; chose shade_iterations=\(best.shadeIterations) with p50 \(formatFixed(best.gpuMsP50, 3)) ms closest to the target range"
                }
            }
            methodDescription = "Auto calibration at \(formatFixed(fps, 0)) fps tick pacing: evaluate shade_iterations=1 anchor; bracket by doubling from 8 until median > \(high) ms; binary search for the largest iteration count with median <= \(high) ms; walk down from that boundary in single-iteration steps until the median falls below \(low) ms (bounded extra trials); pick the in-range trial closest to \(goal) ms (or the trial closest to the range). Then verify with a longer run-like warmup/sample; retry (up to 4 verifications) with another candidate when the verification median leaves the target range or the verification has dropped frames, preferring in-range candidates with fewer trial drops and closer to the goal."
        }

        // ---- Run-like verification (possibly retried against a different candidate) ----
        var verified: [CalibrationTrial] = []
        var candidate = chosenIterations
        var attempts = 0
        let maxVerifyAttempts = options.manualShadeIterations == nil ? 4 : 1
        while attempts < maxVerifyAttempts {
            let stage = attempts == 0 ? "verify" : "verify-retry"
            let trial = try measure(
                iterations: candidate,
                warmupFrames: verifyWarmFrames,
                sampleFrames: verifySampleFrames,
                stage: stage,
                note: "run-like verification: warm=\(formatFixed(Double(verifyWarmFrames) / fps, 1))s sample=\(formatFixed(Double(verifySampleFrames) / fps, 1))s"
            )
            verified.append(trial)
            attempts += 1
            let clean = inRange(trial.gpuMsP50) && trial.droppedFrames == 0
            if clean { break }
            guard attempts < maxVerifyAttempts else { break }

            // Prefer an untried in-range candidate: fewer search-trial drops
            // first (more headroom), then closer to the goal. Otherwise step one
            // iteration in the direction suggested by the verification.
            let tried = Set(verified.map(\.shadeIterations))
            let pool = Array(searchCache.values) + verified
            let alternatives = pool
                .filter { !tried.contains($0.shadeIterations) && inRange($0.gpuMsP50) }
                .sorted {
                    if $0.droppedFrames != $1.droppedFrames { return $0.droppedFrames < $1.droppedFrames }
                    return abs($0.gpuMsP50 - goal) < abs($1.gpuMsP50 - goal)
                }
            if let next = alternatives.first {
                candidate = next.shadeIterations
                stdoutLine("[render-probe] verification shade_iterations=\(trial.shadeIterations) p50=\(formatFixed(trial.gpuMsP50, 3)) ms dropped=\(trial.droppedFrames); retrying with alternative shade_iterations=\(candidate)")
            } else {
                let direction: Int
                if trial.gpuMsP50 > high || (inRange(trial.gpuMsP50) && trial.droppedFrames > 0) {
                    direction = -1
                } else {
                    direction = 1
                }
                var next = candidate + direction
                var guardCount = 0
                while (next < 1 || next > maxSearchIterations || tried.contains(next)) && guardCount < 16 {
                    next += direction
                    guardCount += 1
                }
                if next < 1 || next > maxSearchIterations || tried.contains(next) {
                    stdoutLine("[render-probe] verification shade_iterations=\(trial.shadeIterations) p50=\(formatFixed(trial.gpuMsP50, 3)) ms dropped=\(trial.droppedFrames); no untried candidate available")
                    break
                }
                candidate = next
                stdoutLine("[render-probe] verification shade_iterations=\(trial.shadeIterations) p50=\(formatFixed(trial.gpuMsP50, 3)) ms dropped=\(trial.droppedFrames); retrying with shade_iterations=\(candidate)")
            }
        }

        // Pick the best verification: in-range first, drop-free first within that,
        // fewer drops, then closest to the goal. If nothing is in range, pick the
        // verification closest to the target range.
        func verifiedBetter(_ a: CalibrationTrial, _ b: CalibrationTrial) -> Bool {
            let aClean = a.droppedFrames == 0
            let bClean = b.droppedFrames == 0
            if aClean != bClean { return aClean }
            if a.droppedFrames != b.droppedFrames { return a.droppedFrames < b.droppedFrames }
            return abs(a.gpuMsP50 - goal) < abs(b.gpuMsP50 - goal)
        }
        let inRangeVerified = verified.filter { inRange($0.gpuMsP50) }
        let finalTrial: CalibrationTrial
        if !inRangeVerified.isEmpty {
            finalTrial = inRangeVerified.min(by: verifiedBetter)!
        } else {
            finalTrial = verified.min(by: { better($0.gpuMsP50, $1.gpuMsP50) })!
        }
        let targetMet = inRange(finalTrial.gpuMsP50)
        let verificationDropFree = finalTrial.droppedFrames == 0
        let selectedIterations = finalTrial.shadeIterations
        let footprintAfterVerification = ProcessMemory.snapshot().physicalFootprintBytes
        memory.processPhysicalFootprintAfterVerificationBytes = footprintAfterVerification

        // ---- Build final config + report ----
        var finalParams = SceneParams.template(resourcePoolTextures: poolTextures)
        finalParams.shadeIterations = selectedIterations
        let resourceAccounting = ResourceAccounting(
            metric: "MTLDevice.currentAllocatedSize",
            description: "Device-tracked Metal allocation total after all resources are created, read in-process before warmup. Includes the offscreen render-target ring, depth target, instance/vertex buffers and pipeline/shader allocations. recommendedMaxWorkingSetSize is the OS recommended working-set ceiling, not a resident-memory measurement. Process RSS / phys_footprint are reported separately for context.",
            measurementPoint: "calibrate: MTLDevice.currentAllocatedSize after MetalScene init (all resources allocated, before warmup), process phys_footprint after verification; run: summary.memory records before/allocation/after-warmup/end/peak-observed",
            colorTargetCount: poolTextures,
            colorTargetWidth: finalParams.renderWidth,
            colorTargetHeight: finalParams.renderHeight,
            colorTargetPixelFormat: finalParams.colorPixelFormat,
            colorTargetBytesPerTexture: Int(bytesPerColorTarget),
            depthBytes: Int(depthBytes),
            theoreticalColorTargetRingBytes: scene.theoreticalColorTargetRingBytes,
            measuredAllocatedBeforeBytes: scene.allocatedBeforeBytes,
            measuredAllocatedAfterAllocationBytes: scene.allocatedAfterAllocationBytes,
            measuredAllocatedDeltaBytes: scene.allocatedAfterAllocationBytes - scene.allocatedBeforeBytes,
            measuredProcessPhysicalFootprintBytes: footprintAfterVerification,
            recommendedMaxWorkingSetBytes: scene.recommendedMaxWorkingSetBytes,
            targetRangeGibMin: targets.memoryGibMin,
            targetRangeGibMax: targets.memoryGibMax,
            measuredAllocatedGib: allocatedGib
        )
        let calibrationSummary = CalibrationSummary(
            quick: quick,
            manualShadeIterations: options.manualShadeIterations != nil,
            targets: targets,
            shadeIterations: selectedIterations,
            verificationFrames: finalTrial.renderedFrames,
            verificationWarmupFrames: finalTrial.warmupFrames,
            verificationFps: fps,
            verificationWallSeconds: finalTrial.durationS,
            verificationGpuMsP50: finalTrial.gpuMsP50,
            verificationGpuMsP95: finalTrial.gpuMsP95,
            verificationGpuMsP99: finalTrial.gpuMsP99,
            verificationGpuMsMax: finalTrial.gpuMsMax,
            verificationDroppedFrames: finalTrial.droppedFrames,
            verificationDropFree: verificationDropFree,
            targetMet: targetMet,
            memoryTargetMet: memoryTargetMet,
            allocatedBytes: scene.allocatedAfterAllocationBytes,
            allocatedGib: allocatedGib,
            calibratedAt: iso8601String(),
            calibrationReportFile: "calibration.json"
        )
        let config = ProbeConfig(
            schemaVersion: RenderProbeVersion.schemaVersion,
            sceneVersion: RenderProbeVersion.sceneVersion,
            params: finalParams,
            scene: SceneSpec.canonical(shaderSourceSha256: RenderProbeShader.sha256),
            targets: targets,
            resourceAccounting: resourceAccounting,
            calibration: calibrationSummary,
            device: deviceInfo,
            system: systemInfo,
            build: buildInfo
        )
        let configURL = outURL.appendingPathComponent("config.json")
        let calibrationURL = outURL.appendingPathComponent("calibration.json")
        let configData: Data
        do {
            configData = try JSONCoding.encode(config)
        } catch {
            throw RenderProbeError.ioFailure("cannot encode config.json: \(error.localizedDescription)")
        }

        let finishedAt = Date()
        let loadEnd = loadAverage()
        let report = CalibrationReport(
            schemaVersion: RenderProbeVersion.schemaVersion,
            quick: quick,
            manualShadeIterations: options.manualShadeIterations != nil,
            targets: targets,
            method: methodDescription,
            startedAt: iso8601String(startedAt),
            finishedAt: iso8601String(finishedAt),
            wallSeconds: MachClock.ticksToSeconds(MachClock.now() - startedTicks),
            shadeIterations: selectedIterations,
            targetMet: targetMet,
            memoryTargetMet: memoryTargetMet,
            memory: memory,
            selectionReason: selectionReason,
            trials: trials,
            finalVerification: finalTrial,
            finalVerificationPassed: targetMet,
            verificationDropFree: verificationDropFree,
            verificationAttempts: verified.count,
            configSha256: sha256Hex(configData),
            calibrationFile: "calibration.json",
            configFile: "config.json",
            loadAverageAtStart: loadStart,
            loadAverageAtEnd: loadEnd,
            notes: [
                "Targets are evaluated on the verification sample median (gpu_ms p50, nearest-rank); verification_drop_free records whether that sample had zero missed ticks on the 60 fps grid.",
                "If the verification median leaves the target range or the verification has dropped frames, the calibrator retries with another in-range candidate (preferring fewer drops and more headroom) up to 4 verifications.",
                "Memory is judged on MTLDevice.currentAllocatedSize after allocation; recommendedMaxWorkingSetSize is recorded for context.",
                "Calibration trials and verification use the same 60 fps absolute tick pacing as `render-probe run`.",
                "For an exclusive formal calibration, run when no other heavy CPU/GPU tasks are active; record the ps check alongside the results."
            ]
        )

        do {
            try configData.write(to: configURL, options: .atomic)
            let reportData = try JSONCoding.encode(report)
            try reportData.write(to: calibrationURL, options: .atomic)
        } catch {
            throw RenderProbeError.ioFailure("cannot write calibration outputs: \(error.localizedDescription)")
        }

        stdoutLine("[render-probe] calibration complete: shade_iterations=\(selectedIterations) gpu_p50=\(formatFixed(finalTrial.gpuMsP50, 3)) ms (target [\(low), \(high)] ms) p95=\(formatFixed(finalTrial.gpuMsP95, 3)) p99=\(formatFixed(finalTrial.gpuMsP99, 3)) max=\(formatFixed(finalTrial.gpuMsMax, 3)) ms dropped=\(finalTrial.droppedFrames) -> \(targetMet ? "TARGET MET" : "TARGET NOT MET")")
        stdoutLine("[render-probe] memory: allocated=\(scene.allocatedAfterAllocationBytes) bytes (\(formatFixed(allocatedGib, 3)) GiB) target [\(targets.memoryGibMin), \(targets.memoryGibMax)] GiB -> \(memoryTargetMet ? "TARGET MET" : "TARGET NOT MET")")
        stdoutLine("[render-probe] wrote \(configURL.path) and \(calibrationURL.path) (wall \(formatFixed(MachClock.ticksToSeconds(MachClock.now() - startedTicks), 1))s)")
        if !targetMet || !memoryTargetMet {
            stdoutLine("[render-probe] NOTE: calibration targets were not fully met; the reproducible config was still written. Report actual load and limitation rather than claiming the tier.")
        }
    }
}
