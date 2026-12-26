import Foundation

public struct Request: Sendable {
  public let id: String
  public let lang: String  // zh-CN or en-US
  public let text: String
  public let seed: UInt64
  public let stream: Bool

  public init(id: String, lang: String, text: String, seed: UInt64, stream: Bool) {
    self.id = id
    self.lang = lang
    self.text = text
    self.seed = seed
    self.stream = stream
  }
}

public protocol SpeechBackend {
  var metadata: [String: String] { get }
  // Return only after normal completion. Deliver contiguous mono PCM at native rate.
  func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void) async throws
}

/// Optional per-request diagnostics. Serialize after timing so the backend can retain
/// its native counters without putting JSON encoding on the PCM path.
public protocol BenchmarkDiagnostics {
  func encodeLastMeasurement() throws -> Data?
}

public typealias BackendFactory = @Sendable ([String: String]) async throws -> any SpeechBackend

public enum Benchmark {
  public static func run(_ factory: @escaping BackendFactory) async throws {
    let config = try BenchmarkConfig.fromEnvironment()
    _ = try await execute(factory, config: config)
  }
}
