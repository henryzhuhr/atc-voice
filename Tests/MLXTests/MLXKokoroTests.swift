import BackendMLX
import Foundation
import XCTest

/// Fail before MLX initialization, without a network connection, model or Metal shaders.
final class MLXKokoroTests: XCTestCase {
  func testRejectsUnsupportedOptionsBeforeOpeningModelDirectory() async throws {
    let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    for (key, value) in [
      ("engine", "fast"), ("streaming_interval", "0.16"), ("voice", " "),
      ("pronunciation", "unknown"), ("cache_limit_mb", "-1"), ("speed", "0"),
    ] {
      do {
        _ = try await MLXBackendFactory.make([
          "model": "kokoro", "model_path": missing.path, key: value,
        ])
        XCTFail("Accepted \(key)=\(value)")
      } catch MLXBackendError.invalidConfiguration(let message) {
        XCTAssertTrue(message.contains(key))
      }
    }
  }

  func testLocalVoiceHasNoLanguageOrPathFallback() async throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let voices = root.appendingPathComponent("voices")
    try fm.createDirectory(at: voices, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: root) }
    try Data("{}".utf8).write(to: root.appendingPathComponent("config.json"))
    try Data().write(to: voices.appendingPathComponent("zm_yunxi.safetensors"))
    for requested in ["am_michael", "../zm_yunxi"] {
      do {
        _ = try await MLXBackendFactory.make([
          "model": "kokoro", "model_path": root.path, "voice": requested, "pronunciation": "sandhi",
        ])
        XCTFail("Accepted unknown preset \(requested)")
      } catch MLXBackendError.unsupportedVoice(let voice, let supported) {
        XCTAssertEqual(voice, requested)
        XCTAssertEqual(supported, ["zm_yunxi"])
      }
    }
  }
}
