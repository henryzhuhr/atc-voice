import Foundation

public struct Request: Sendable {
    public let id: String
    public let lang: String // zh-CN or en-US
    public let text: String
    public let seed: UInt64
    public let stream: Bool
}

public protocol SpeechBackend {
    var metadata: [String:String] { get }
    // Return only after normal completion. Deliver contiguous mono PCM at native rate.
    func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void) async throws
}

public enum Benchmark {
    public static func run(_ factory: ([String:String]) async throws -> any SpeechBackend) async throws {
        try await execute(factory)
    }
}
