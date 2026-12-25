import BackendCoreML
import CryptoKit
import Foundation
import VoiceBench

struct StartupRecord: Codable {
  var schema: Int = 1
  var kind: String = "coreml-startup"
  var command: [String]
  var outcome: String
  var error: String?
  var run_id: String?
  var config_id: String?
  var phase: String?
  var round: Int?
  var attempt: Int?
  var stream: Bool?
  var sample_ids: [String]?
  var warmup_ids: [String]?
  var rounds: Int?
  var inter_round_sleep_ms: Double?
  var out_dir: String?
  var cli_entered_at: String
  var cli_entered_uptime_ns: UInt64
  var backend_ready_at: String?
  var backend_ready_uptime_ns: UInt64?
  var cli_to_backend_ready_seconds: Double?
  var process_age_at_backend_ready_seconds: Double?
  var finished_at: String
  var total_cli_seconds: Double
  var benchmark_call_seconds: Double?
  var startup: [String: String]?
  var backend_metadata: [String: String]?
}

// MARK: seedcheck

struct SeedCheckEntry: Codable {
  var sample_id: String
  var lang: String
  var text: String
  var seed: UInt64
  var run_index: Int
  var status: String
  var error: String?
  var samples: Int
  var sample_rate: Int
  var chunk_count: Int
  var total_ms: Double
  var first_emit_ms: Double?
  var audio_sha256: String?
  var wav: String?
  var notes: [String]
}

struct SeedCheckReport: Codable {
  var schema: Int = 1
  var kind: String = "coreml-seedcheck"
  var started_at: String
  var finished_at: String
  var command: [String]
  var corpus: String
  var ids: [String]
  var seeds: [UInt64]
  var lang_override: String?
  var backend_metadata: [String: String]
  var cli_to_backend_ready_seconds: Double?
  var entries: [SeedCheckEntry]
  var checks: [String: String]
}

// MARK: - Multi-pass helpers

/// Caches the first backend created by `CoreMLBackendFactory.make` so that the warmup pass and
/// every formal round reuse the same loaded model instance (no reload between rounds).
final class BackendHolder: @unchecked Sendable {
  private let lock = NSLock()
  private var backend: (any SpeechBackend)?

  func get(_ config: [String: String]) async throws -> any SpeechBackend {
    lock.lock()
    if let existing = backend {
      lock.unlock()
      return existing
    }
    lock.unlock()
    let created = try await CoreMLBackendFactory.make(config)
    lock.lock()
    let result = backend ?? created
    backend = result
    lock.unlock()
    return result
  }
}

/// stdout shape for `--warmup-ids` / `--rounds` runs (single-run stdout stays a plain RunSummary).
struct CombinedRunOutput: Codable {
  var runID: String
  var warmup: [RunSummary]
  var runs: [RunSummary]
}

// MARK: - seedcheck helpers

final class SampleCollector: @unchecked Sendable {
  private let lock = NSLock()
  private var samples: [Float] = []
  private var rates: Set<Int> = []
  private var chunks = 0
  private var firstEmit: Double?

  func append(_ chunk: [Float], sampleRate: Int, arrivalMs: Double) {
    lock.lock()
    defer { lock.unlock() }
    guard !chunk.isEmpty else { return }
    chunks += 1
    if firstEmit == nil { firstEmit = arrivalMs }
    rates.insert(sampleRate)
    samples.append(contentsOf: chunk)
  }

  func snapshot() -> (
    samples: [Float], sampleRates: Set<Int>, chunkCount: Int, firstEmitMs: Double?
  ) {
    lock.lock()
    defer { lock.unlock() }
    return (samples, rates, chunks, firstEmit)
  }
}

struct SeedCheckTimeout: Error {}

func withTimeout(seconds: Double, operation: @escaping @Sendable () async throws -> Void)
  async throws
{
  try await withThrowingTaskGroup(of: Void.self) { group in
    group.addTask { try await operation() }
    group.addTask {
      let nanos = UInt64(max(0.001, seconds) * 1_000_000_000.0)
      try await Task.sleep(nanoseconds: nanos)
      throw SeedCheckTimeout()
    }
    do {
      try await group.next()
      group.cancelAll()
    } catch {
      group.cancelAll()
      throw error
    }
  }
}

/// SHA-256 over Float32 little-endian bit patterns, used to compare generated audio bit-for-bit.
func floatSampleSHA256(_ samples: [Float]) -> String {
  var hasher = SHA256()
  for sample in samples {
    var bits = sample.bitPattern.littleEndian
    withUnsafeBytes(of: &bits) { hasher.update(bufferPointer: $0) }
  }
  return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}
