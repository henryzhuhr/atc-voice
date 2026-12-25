import BackendMLX
import Foundation
import VoiceBench

// MARK: - Backend holder

/// Caches the first backend created by `MLXBackendFactory.make` so warmup and all rounds
/// share one loaded model instance. `Benchmark.execute` calls its factory once per call;
/// only the first call reaches the factory.
final class BackendHolder: @unchecked Sendable {
  private let lock = NSLock()
  private var cached: (any SpeechBackend)?
  private var _factoryCalls = 0
  private var _backendLoads = 0
  private var _firstLoadMs: Double?
  private var _firstMetadataLoadSeconds: Double?

  var factoryCalls: Int {
    lock.lock()
    defer { lock.unlock() }
    return _factoryCalls
  }
  var backendLoads: Int {
    lock.lock()
    defer { lock.unlock() }
    return _backendLoads
  }
  var firstLoadMs: Double? {
    lock.lock()
    defer { lock.unlock() }
    return _firstLoadMs
  }
  var firstMetadataLoadSeconds: Double? {
    lock.lock()
    defer { lock.unlock() }
    return _firstMetadataLoadSeconds
  }

  func backend(_ config: [String: String]) async throws -> any SpeechBackend {
    lock.lock()
    _factoryCalls += 1
    let callIndex = _factoryCalls
    if let cached {
      lock.unlock()
      logCLI("factory call #\(callIndex): reusing loaded backend instance (no reload)")
      return cached
    }
    lock.unlock()

    let t0 = DispatchTime.now().uptimeNanoseconds
    let backend = try await MLXBackendFactory.make(config)
    let loadMs = elapsedMs(since: t0)
    let metadataSeconds = backend.metadata["load_seconds"].flatMap(Double.init)

    lock.lock()
    if let cached {
      lock.unlock()
      return cached
    }
    cached = backend
    _backendLoads += 1
    _firstLoadMs = loadMs
    _firstMetadataLoadSeconds = metadataSeconds
    lock.unlock()
    logCLI(
      String(
        format:
          "factory call #%d: loaded model in %.1f ms (factory wall; metadata load_seconds=%@)",
        callIndex, loadMs, backend.metadata["load_seconds"] ?? "n/a"))
    return backend
  }
}

// MARK: - Records

struct PreloadRecord: Encodable {
  let schema: String
  let runID: String
  let configID: String
  let backend: String
  let outputDir: String
  let startedAt: String
  let finishedAt: String
  let firstLoadMs: Double
  let factoryElapsedMs: Double
  let cliStartToLoadDoneMs: Double
  let loadSecondsFromMetadata: String?
  let backendMetadata: [String: String]
  let commandLine: [String]
}

struct PipelineManifest: Encodable {
  let schema: String
  let runID: String
  let configID: String
  let backend: String
  let outputDir: String
  let stream: Bool
  let seedGroup: String
  let roundsRequested: [Int]
  let warmupRequestedIDs: [String]?
  let warmup: RunSummary?
  let rounds: [RunSummary]
  let attempted: Int
  let ok: Int
  let failed: Int
  let firstLoadMs: Double?
  let loadSecondsFromMetadata: Double?
  let factoryCalls: Int
  let backendLoads: Int
  let backendInstanceReused: Bool
  let startedAt: String
  let finishedAt: String
  let totalWallMs: Double
  let commandLine: [String]
}

// MARK: - Helpers

func logCLI(_ message: String) {
  FileHandle.standardError.write(Data("[mlx-swift-cli] \(message)\n".utf8))
}

func elapsedMs(since start: UInt64) -> Double {
  Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
}

/// Redirect file descriptor 1 to stderr for the duration of `body`, restoring the original
/// stdout afterwards. Used so noisy `print` diagnostics from MLXAudioTTS cannot corrupt the
/// machine-readable JSON written to stdout at the end.
func withStdoutRedirectedToStderr<T>(_ body: () async throws -> T) async rethrows -> T {
  fflush(stdout)
  let saved = dup(STDOUT_FILENO)
  if saved >= 0 {
    _ = dup2(STDERR_FILENO, STDOUT_FILENO)
  }
  defer {
    fflush(stdout)
    if saved >= 0 {
      _ = dup2(saved, STDOUT_FILENO)
      _ = close(saved)
    }
  }
  return try await body()
}
