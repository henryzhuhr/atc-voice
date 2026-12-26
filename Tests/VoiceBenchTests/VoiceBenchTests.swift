import XCTest

@testable import VoiceBench

final class MeasurementTests: XCTestCase {
  func tone(samples: Int, sampleRate: Int = 24000, amplitude: Float = 0.1, startSample: Int = 0)
    -> [Float]
  {
    var out = [Float](repeating: 0, count: samples)
    for i in startSample..<samples {
      out[i] = amplitude * Float(sin(2.0 * Double.pi * 1000.0 * Double(i) / Double(sampleRate)))
    }
    return out
  }

  func chunks(
    samples: Int, chunk: Int, sampleRate: Int = 24000, arrivalStart: Double = 5, step: Double = 10
  ) -> [ChunkEvent] {
    var events: [ChunkEvent] = []
    var produced = 0
    var index = 0
    while produced < samples {
      let n = min(chunk, samples - produced)
      produced += n
      events.append(
        ChunkEvent(
          index: index, arrivalMs: arrivalStart + Double(index) * step,
          samples: n, sampleRate: sampleRate, cumulativeSamples: produced))
      index += 1
    }
    return events
  }

  func testKnownLengthAndOnset() {
    let samples = tone(samples: 24000)
    let chunks = self.chunks(samples: 24000, chunk: 4800)
    let r = SpeechMeasurement.analyze(
      samples: samples, chunks: chunks, totalMs: 480, streamRequested: false)
    XCTAssertEqual(r.status, "ok")
    XCTAssertEqual(r.samples, 24000)
    XCTAssertEqual(r.sampleRate, 24000)
    XCTAssertEqual(r.channels, 1)
    XCTAssertEqual(r.firstChunkMs ?? -1, 5, accuracy: 0.001)
    XCTAssertEqual(r.firstSpeechBlockMs ?? -1, 5, accuracy: 0.001)
    XCTAssertEqual(r.speechOnsetMs ?? -1, 0, accuracy: 0.001)
    XCTAssertEqual(r.leadingSilenceMs ?? -1, 0, accuracy: 0.001)
    XCTAssertEqual(r.chunkCount, 5)
    XCTAssertEqual(r.rtf ?? -1, 480.0 / 1000.0, accuracy: 0.0001)
    XCTAssertFalse(r.streamingApplicable)
    XCTAssertNil(r.underruns)
  }

  func testLeadingSilenceOnsetAndBuffer() {
    let samples = tone(samples: 24000, startSample: 7200)
    let chunks = self.chunks(samples: 24000, chunk: 4800)
    let r = SpeechMeasurement.analyze(
      samples: samples, chunks: chunks, totalMs: 300, streamRequested: true)
    XCTAssertEqual(r.status, "ok")
    XCTAssertEqual(r.speechOnsetMs ?? -1, 300, accuracy: 0.001)
    XCTAssertEqual(r.leadingSilenceMs ?? -1, 300, accuracy: 0.001)
    XCTAssertEqual(r.firstSpeechBlockMs ?? -1, 15, accuracy: 0.001)  // chunk 1 (cum 9600 > 7200)
    XCTAssertEqual(r.bufferReadyMs ?? -1, 25, accuracy: 0.001)  // chunk 2 (cum 14400 >= 12000)
    XCTAssertEqual(r.underruns, 0)
  }

  func testAllSilenceIsNotSuccess() {
    let samples = [Float](repeating: 0, count: 24000)
    let chunks = self.chunks(samples: 24000, chunk: 4800)
    let r = SpeechMeasurement.analyze(
      samples: samples, chunks: chunks, totalMs: 100, streamRequested: false)
    XCTAssertEqual(r.status, "no_onset")
    XCTAssertNil(r.firstSpeechBlockMs)
    XCTAssertNil(r.bufferReadyMs)
  }

  func testEmptyChunksAreIgnored() {
    let samples = tone(samples: 4800)
    let chunks = [
      ChunkEvent(index: 0, arrivalMs: 1, samples: 0, sampleRate: 24000, cumulativeSamples: 0),
      ChunkEvent(index: 1, arrivalMs: 2, samples: 4800, sampleRate: 24000, cumulativeSamples: 4800),
    ]
    let r = SpeechMeasurement.analyze(
      samples: samples, chunks: chunks, totalMs: 10, streamRequested: false)
    XCTAssertEqual(r.status, "ok")
    XCTAssertEqual(r.chunkCount, 1)
    XCTAssertEqual(r.firstChunkMs ?? -1, 2, accuracy: 0.001)
  }

  func testSampleRateChangeIsInvalid() {
    let samples = tone(samples: 9600)
    let chunks = [
      ChunkEvent(index: 0, arrivalMs: 1, samples: 4800, sampleRate: 24000, cumulativeSamples: 4800),
      ChunkEvent(index: 1, arrivalMs: 2, samples: 4800, sampleRate: 48000, cumulativeSamples: 9600),
    ]
    let r = SpeechMeasurement.analyze(
      samples: samples, chunks: chunks, totalMs: 10, streamRequested: false)
    XCTAssertEqual(r.status, "invalid_sample_rate")
  }

  func testEmptyOutput() {
    let r = SpeechMeasurement.analyze(samples: [], chunks: [], totalMs: 1, streamRequested: false)
    XCTAssertEqual(r.status, "empty")
    XCTAssertEqual(r.samples, 0)
  }

  func testSubsampleGapIsNotHiddenByRoundingPerArrival() {
    let chunks = [
      ChunkEvent(index: 0, arrivalMs: 0, samples: 200, sampleRate: 1000, cumulativeSamples: 200),
      ChunkEvent(index: 1, arrivalMs: 95.8, samples: 30, sampleRate: 1000, cumulativeSamples: 230),
      ChunkEvent(index: 2, arrivalMs: 230.5, samples: 30, sampleRate: 1000, cumulativeSamples: 260),
    ]
    XCTAssertEqual(
      SpeechMeasurement.simulateUnderruns(
        chunks: chunks, onsetIndex: 0, totalSamples: 260, sampleRate: 1000, bufferReadyMs: 0),
      1)
  }

  func testUnderrunSimulationGap() {
    let chunks = [
      ChunkEvent(index: 0, arrivalMs: 0, samples: 300, sampleRate: 1000, cumulativeSamples: 300),
      ChunkEvent(index: 1, arrivalMs: 400, samples: 100, sampleRate: 1000, cumulativeSamples: 400),
    ]
    XCTAssertEqual(
      SpeechMeasurement.bufferReadyMs(chunks: chunks, onsetIndex: 0, sampleRate: 1000) ?? -1, 0,
      accuracy: 0.001)
    XCTAssertEqual(
      SpeechMeasurement.simulateUnderruns(
        chunks: chunks, onsetIndex: 0, totalSamples: 400,
        sampleRate: 1000, bufferReadyMs: 0), 1)
  }

  func testUnderrunSimulationNoGap() {
    let chunks = [
      ChunkEvent(index: 0, arrivalMs: 0, samples: 300, sampleRate: 1000, cumulativeSamples: 300),
      ChunkEvent(index: 1, arrivalMs: 250, samples: 100, sampleRate: 1000, cumulativeSamples: 400),
    ]
    XCTAssertEqual(
      SpeechMeasurement.simulateUnderruns(
        chunks: chunks, onsetIndex: 0, totalSamples: 400,
        sampleRate: 1000, bufferReadyMs: 0), 0)
  }

  func testBufferRequiresSamplesAfterOnset() {
    let chunks = [
      ChunkEvent(index: 0, arrivalMs: 0, samples: 100, sampleRate: 1000, cumulativeSamples: 100),
      ChunkEvent(index: 1, arrivalMs: 50, samples: 150, sampleRate: 1000, cumulativeSamples: 250),
    ]
    XCTAssertEqual(
      SpeechMeasurement.bufferReadyMs(chunks: chunks, onsetIndex: 0, sampleRate: 1000) ?? -1, 50,
      accuracy: 0.001)
    // With onset at 100, the 100 samples before onset do not count toward the 200 ms buffer.
    XCTAssertNil(SpeechMeasurement.bufferReadyMs(chunks: chunks, onsetIndex: 100, sampleRate: 1000))
  }
}

final class SummaryTests: XCTestCase {
  func makeRecord(
    sample: String, status: String, totalMs: Double, rtf: Double?, group: String = "short-zh"
  ) -> RunRecord {
    var r = RunRecord(
      runID: "r", configID: "c", backend: "simulator", modelID: "sim",
      modelRevision: "sim", voice: "sim", lang: "zh-CN", group: group,
      phase: "formal", loadCondition: "none", round: 0, attempt: 1,
      seedGroup: "fixed", seed: 1, sampleID: sample, status: status,
      streaming: false, totalMs: totalMs, samples: Int(totalMs), sampleRate: 1000,
      channels: 1, rtf: rtf, chunkCount: 1, audioPath: "", chunksPath: "")
    r.firstSpeechBlockMs = totalMs
    r.peakRSSMB = 100
    return r
  }

  func testNearestRankPercentile() {
    let values = (1...25).map(Double.init)
    XCTAssertEqual(Summary.percentile(values, 0.95), 24)
    XCTAssertEqual(Summary.percentile(values, 0.50), 13)
    XCTAssertEqual(Summary.percentile(values, 1.0), 25)
    XCTAssertNil(Summary.percentile([], 0.95))
    XCTAssertEqual(Summary.percentile([7], 0.95), 7)
  }

  func testSummaryRetainsFailures() {
    let records = [
      makeRecord(sample: "Z1", status: "ok", totalMs: 10, rtf: 0.1),
      makeRecord(sample: "Z2", status: "ok", totalMs: 20, rtf: 0.2),
      makeRecord(sample: "Z3", status: "error", totalMs: 5, rtf: nil),
    ]
    let groups = Summary.summarize(records)
    XCTAssertEqual(groups.count, 1)
    let g = groups[0]
    XCTAssertEqual(g.total, 3)
    XCTAssertEqual(g.ok, 2)
    XCTAssertEqual(g.failed, 1)
    XCTAssertEqual(g.p50TotalMs ?? -1, 10, accuracy: 0.001)
    XCTAssertEqual(g.p95TotalMs ?? -1, 20, accuracy: 0.001)
    XCTAssertEqual(g.maxTotalMs ?? -1, 20, accuracy: 0.001)
    XCTAssertEqual(g.rtfP95 ?? -1, 0.2, accuracy: 0.0001)
  }

  func testSeedDerivation() {
    let a = StableSeed.derive(sampleID: "Z1", round: 0, seedGroup: "fixed", explicit: nil)
    let b = StableSeed.derive(sampleID: "Z1", round: 5, seedGroup: "fixed", explicit: nil)
    XCTAssertEqual(a, b)
    let v0 = StableSeed.derive(sampleID: "Z1", round: 0, seedGroup: "variable", explicit: nil)
    let v1 = StableSeed.derive(sampleID: "Z1", round: 1, seedGroup: "variable", explicit: nil)
    XCTAssertNotEqual(v0, v1)
    let e = StableSeed.derive(sampleID: "Z1", round: 0, seedGroup: "explicit", explicit: 42)
    XCTAssertEqual(e, 42)
  }
}

final class FileFormatTests: XCTestCase {
  func testWAVHeaderAndLength() {
    let data = WAVWriter.wavData(samples: [0, 0.5, -0.5], sampleRate: 24000)
    XCTAssertEqual(data.count, 44 + 6)
    XCTAssertEqual(String(data: data.prefix(4), encoding: .ascii), "RIFF")
    XCTAssertEqual(String(data: data.subdata(in: 8..<12), encoding: .ascii), "WAVE")
    XCTAssertEqual(String(data: data.subdata(in: 12..<16), encoding: .ascii), "fmt ")
    XCTAssertEqual(String(data: data.subdata(in: 36..<40), encoding: .ascii), "data")
    func u32(_ offset: Int) -> UInt32 {
      data.subdata(in: offset..<(offset + 4)).withUnsafeBytes { $0.load(as: UInt32.self) }
    }
    func u16(_ offset: Int) -> UInt16 {
      data.subdata(in: offset..<(offset + 2)).withUnsafeBytes { $0.load(as: UInt16.self) }
    }
    XCTAssertEqual(u32(24), 24000)
    XCTAssertEqual(u16(22), 1)
    XCTAssertEqual(u16(34), 16)
    XCTAssertEqual(u32(40), 6)
    XCTAssertEqual(u32(4), 36 + 6)
  }

  func testCSVRoundTrip() {
    let fields = ["a,b", "he said \"hi\"", "line1\nline2", "plain"]
    let line = fields.map(CSV.escape).joined(separator: ",")
    let parsed = CSV.parse(line + "\n")
    XCTAssertEqual(parsed.count, 1)
    XCTAssertEqual(parsed[0], fields)
  }

  func testNonFinitePCMRejectedBeforeArchiving() {
    let block = ChunkEvent(
      index: 0, arrivalMs: 10, samples: 1000, sampleRate: 24000, cumulativeSamples: 1000)
    var pcm = [Float](repeating: 0.5, count: 1000)
    for value in [Float.nan, .infinity, -.infinity] {
      pcm[990] = value
      let result = SpeechMeasurement.analyze(
        samples: pcm, chunks: [block], totalMs: 10, streamRequested: false)
      XCTAssertEqual(result.status, "nonfinite")
      XCTAssertNil(result.rtf)
    }
  }

  func testDoNotAppendNewRowsToOldCSVSchema() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    try "run_id,total_ms\nold,5\n".write(to: url, atomically: true, encoding: .utf8)
    XCTAssertThrowsError(try CSV.ensureHeader(at: url))
    XCTAssertEqual(try CSV.read(url).count, 2)
  }

  func testCSVHeaderMatchesRowWidth() {
    var r = RunRecord(
      runID: "r", configID: "c", backend: "b", modelID: "m", modelRevision: "rev",
      voice: "v", lang: "zh-CN", group: "short-zh", phase: "formal",
      loadCondition: "none", round: 0, attempt: 1, seedGroup: "fixed", seed: 1,
      sampleID: "Z1", status: "ok", streaming: false, totalMs: 1, samples: 2,
      sampleRate: 24000, channels: 1, rtf: 0.5, chunkCount: 1,
      audioPath: "audio/x.wav", chunksPath: "chunks/x.jsonl")
    r.firstChunkMs = 1
    XCTAssertEqual(CSV.rowValues(r).count, CSV.runHeader.count)
    XCTAssertEqual(CSV.parse(CSV.line(r) + "\n")[0].count, CSV.runHeader.count)
  }
}

final class RunnerTests: XCTestCase {
  func writeCorpus(to dir: URL) throws -> URL {
    let ids = [
      "Z1", "Z2", "Z3", "Z4", "Z5", "E1", "E2", "E3", "E4", "E5",
      "C1", "C2", "C3", "C4", "C5", "A1", "A2", "A3", "A4", "A5",
    ]
    let entries = ids.enumerated().map { i, id in
      CorpusEntry(
        id: id, text: "sample \(id)", lang: id.hasPrefix("E") ? "en-US" : "zh-CN",
        group: "short", order: i + 1)
    }
    let file = CorpusFile(
      version: "test", source: "test", sourceSha256: "test", entries: entries,
      prescreen: ["Z1"], alternatingOrder: ["Z1"])
    let url = dir.appendingPathComponent("corpus.json")
    try JSONEncoder().encode(file).write(to: url)
    return url
  }

  func testRunnerSimulatorEndToEnd() async throws {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "voicebench-test-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let corpus = try writeCorpus(to: dir)
    let config = BenchmarkConfig(
      runID: "sim-test", configID: "sim", outputDir: dir.path,
      corpusPath: corpus.path, sampleIDs: ["Z1", "E1"], phase: "formal",
      round: 0, attempt: 1, seedGroup: "fixed", stream: false,
      timeoutSeconds: 5, simulated: true, backendName: "simulator",
      backendConfig: ["scenario": "ok", "samples": "9600", "chunkSamples": "4800"])
    let summary = try await Benchmark.execute(SimulatedBackendFactory.make, config: config)
    XCTAssertEqual(summary.attempted, 2)
    XCTAssertEqual(summary.ok, 2)
    XCTAssertEqual(summary.failed, 0)
    let csv = dir.appendingPathComponent("sentences.csv")
    let records = try Summary.records(fromCSV: csv)
    XCTAssertEqual(records.count, 2)
    XCTAssertEqual(records[0].sampleID, "Z1")
    XCTAssertEqual(records[0].status, "ok")
    let start = try XCTUnwrap(records[0].startUptimeNs)
    let end = try XCTUnwrap(records[0].endUptimeNs)
    XCTAssertGreaterThanOrEqual(end, start)
    XCTAssertEqual(Double(end - start) / 1e6, records[0].totalMs, accuracy: 0.001)
    XCTAssertEqual(
      records[0].firstChunkMs ?? -1, records[0].firstSpeechBlockMs ?? -2, accuracy: 0.0001)
    XCTAssertNotNil(records[0].rtf)
    XCTAssertFalse(records[0].streaming)
    XCTAssertTrue(
      FileManager.default.fileExists(atPath: dir.appendingPathComponent(records[0].audioPath).path))
    XCTAssertTrue(
      FileManager.default.fileExists(atPath: dir.appendingPathComponent(records[0].chunksPath).path)
    )
    let summaryFile = dir.appendingPathComponent(summary.summaryPath ?? "")
    XCTAssertTrue(FileManager.default.fileExists(atPath: summaryFile.path))
    // The simulator must be marked simulated in the config snapshot.
    let files = try FileManager.default.contentsOfDirectory(atPath: dir.path)
    XCTAssertTrue(files.contains { $0.hasPrefix("config-") })
    let groups = Summary.summarize(records)
    XCTAssertEqual(groups.map { $0.ok }.reduce(0, +), 2)
  }

  func testRunnerTimeoutIsRecorded() async throws {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "voicebench-timeout-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let corpus = try writeCorpus(to: dir)
    let config = BenchmarkConfig(
      runID: "sim-timeout", configID: "sim-timeout", outputDir: dir.path,
      corpusPath: corpus.path, sampleIDs: ["Z1"], phase: "formal",
      seedGroup: "fixed", timeoutSeconds: 0.2, simulated: true,
      backendName: "simulator",
      backendConfig: ["scenario": "timeout", "timeoutSleepSeconds": "5"])
    let summary = try await Benchmark.execute(SimulatedBackendFactory.make, config: config)
    XCTAssertEqual(summary.attempted, 1)
    XCTAssertEqual(summary.failed, 1)
    let records = try Summary.records(fromCSV: dir.appendingPathComponent("sentences.csv"))
    XCTAssertEqual(records[0].status, "timeout")
    XCTAssertNotNil(records[0].error)
  }

  func testRunnerTruncatedKeepsPartialAudioAsFailure() async throws {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "voicebench-trunc-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let corpus = try writeCorpus(to: dir)
    let config = BenchmarkConfig(
      runID: "sim-trunc", configID: "sim-trunc", outputDir: dir.path,
      corpusPath: corpus.path, sampleIDs: ["Z1"], phase: "formal",
      seedGroup: "fixed", timeoutSeconds: 5, simulated: true,
      backendName: "simulator",
      backendConfig: [
        "scenario": "truncated", "samples": "9600",
        "chunkSamples": "4800", "failAfterChunks": "1",
      ])
    let summary = try await Benchmark.execute(SimulatedBackendFactory.make, config: config)
    XCTAssertEqual(summary.ok, 0)
    XCTAssertEqual(summary.failed, 1)
    let records = try Summary.records(fromCSV: dir.appendingPathComponent("sentences.csv"))
    XCTAssertEqual(records[0].status, "error")
    XCTAssertEqual(records[0].samples, 4800)
    XCTAssertTrue(
      FileManager.default.fileExists(atPath: dir.appendingPathComponent(records[0].audioPath).path))
  }

  func testLoadFailurePropagates() async throws {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "voicebench-loadfail-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let corpus = try writeCorpus(to: dir)
    let config = BenchmarkConfig(
      runID: "sim-load-failure", outputDir: dir.path,
      corpusPath: corpus.path, sampleIDs: ["Z1"],
      simulated: true, backendName: "simulator",
      backendConfig: ["scenario": "loadFailure"])
    do {
      _ = try await Benchmark.execute(SimulatedBackendFactory.make, config: config)
      XCTFail("expected load failure")
    } catch {
      XCTAssertTrue(
        String(describing: error).contains("load failure"), "unexpected error: \(error)")
    }
  }

  func testUnknownSampleIsRejected() async throws {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
      "voicebench-unknown-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let corpus = try writeCorpus(to: dir)
    let config = BenchmarkConfig(
      runID: "sim-bad", outputDir: dir.path, corpusPath: corpus.path,
      sampleIDs: ["NOPE"], simulated: true, backendName: "simulator",
      backendConfig: ["scenario": "ok"])
    do {
      _ = try await Benchmark.execute(SimulatedBackendFactory.make, config: config)
      XCTFail("expected unknown sample error")
    } catch {
      XCTAssertTrue(String(describing: error).contains("unknown sample id"))
    }
  }
}
