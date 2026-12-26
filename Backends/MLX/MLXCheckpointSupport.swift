import CryptoKit
import Foundation
import MLX
import MLXAudioCore
import MLXAudioTTS
import VoiceBench

// MARK: - Paths, overlay, probing, parsing helpers

let mlxLogLock = NSLock()

func mlxLog(_ message: String) {
  let line = "[mlx-swift] \(message)\n"
  guard let data = line.data(using: .utf8) else { return }
  mlxLogLock.lock()
  defer { mlxLogLock.unlock() }
  FileHandle.standardError.write(data)
}

func elapsedMs(since start: UInt64) -> Double {
  Double(DispatchTime.now().uptimeNanoseconds &- start) / 1_000_000.0
}

func fmtFloat(_ value: Float) -> String {
  // Avoid "1.0" becoming "1" or scientific notation drifting; stable short decimal form.
  if value == value.rounded() && abs(value) < 1e9 {
    return String(format: "%.1f", value)
  }
  return String(format: "%.4g", value)
}

func nonEmpty(_ value: String?) -> String? {
  guard let value else { return nil }
  let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
  return trimmed.isEmpty ? nil : trimmed
}

func describeError(_ error: Error) -> String {
  let debug = String(describing: error)
  let localized = error.localizedDescription
  return debug == localized ? debug : "\(debug) [\(localized)]"
}

func expandPath(_ raw: String) -> URL {
  let expanded = (raw as NSString).expandingTildeInPath
  if expanded.hasPrefix("/") {
    return URL(fileURLWithPath: expanded, isDirectory: true).standardizedFileURL
  }
  return URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
    .appendingPathComponent(expanded, isDirectory: true)
    .standardizedFileURL
}

func hfHubCacheDirectory() -> URL {
  let env = ProcessInfo.processInfo.environment
  if let p = nonEmpty(env["HF_HUB_CACHE"]) { return expandPath(p) }
  if let p = nonEmpty(env["HUGGINGFACE_HUB_CACHE"]) { return expandPath(p) }
  if let home = nonEmpty(env["HF_HOME"]) {
    return expandPath(home).appendingPathComponent("hub", isDirectory: true)
  }
  return URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
    .appendingPathComponent(".cache/huggingface/hub", isDirectory: true)
}

func snapshotDirectory(modelID: String, revision: String, hubCache: URL) -> URL {
  let repoDir = "models--" + modelID.replacingOccurrences(of: "/", with: "--")
  return hubCache.appendingPathComponent(repoDir, isDirectory: true)
    .appendingPathComponent("snapshots", isDirectory: true)
    .appendingPathComponent(revision, isDirectory: true)
}

func isInsideDirectory(_ url: URL, _ directory: URL) -> Bool {
  let path = url.standardizedFileURL.path
  let root = directory.standardizedFileURL.path
  return path == root || path.hasPrefix(root.hasSuffix("/") ? root : root + "/")
}

func detectSnapshotRevision(from path: String) -> String? {
  let parts = path.split(separator: "/").map(String.init)
  guard let index = parts.lastIndex(of: "snapshots"), index + 1 < parts.count else { return nil }
  let candidate = parts[index + 1]
  let isHex = candidate.count == 40 && candidate.allSatisfy { $0.isHexDigit }
  return isHex ? candidate : nil
}

struct MLXModelSource {
  let id: String
  let revision: String
  let revisionSource: String
  let directory: URL

  init(config: [String: String], env: [String: String]) throws {
    let requestedID = nonEmpty(config["model_id"]) ?? nonEmpty(env["MLX_TTS_MODEL_ID"])
    let requestedRevision = nonEmpty(config["model_revision"])
    let local = nonEmpty(config["model_path"]) ?? nonEmpty(env["MLX_TTS_MODEL_PATH"])
    if let local {
      directory = expandPath(local)
    } else {
      let repo = requestedID ?? MLXBackendInfo.defaultModelID
      guard repo == MLXBackendInfo.defaultModelID || requestedRevision != nil else {
        throw MLXBackendError.invalidConfiguration(
          "non-default model_id requires --model-path or --model-revision")
      }
      directory = snapshotDirectory(
        modelID: repo, revision: requestedRevision ?? MLXBackendInfo.defaultModelRevision,
        hubCache: hfHubCacheDirectory())
    }
    guard
      FileManager.default.fileExists(atPath: directory.appendingPathComponent("config.json").path)
    else {
      throw MLXBackendError.modelPathNotFound(
        path: directory.path,
        expected: "Supply --model-path <local snapshot>. No download or fallback.")
    }

    // tools/mlx/fetch_variants.py writes this inventory beside a local copy.
    struct Snapshot: Decodable {
      let id: String
      let sha: String
    }
    let manifest = directory.appendingPathComponent("snapshot.json")
    let record =
      FileManager.default.fileExists(atPath: manifest.path)
      ? try JSONDecoder().decode(Snapshot.self, from: Data(contentsOf: manifest)) : nil
    let snapshotSHA = detectSnapshotRevision(from: directory.path)
    let parent = directory.deletingLastPathComponent().deletingLastPathComponent().lastPathComponent
    let snapshotID =
      snapshotSHA != nil && parent.hasPrefix("models--")
      ? String(parent.dropFirst("models--".count)).replacingOccurrences(of: "--", with: "/") : nil
    let ids = Set([snapshotID, record?.id, requestedID].compactMap { $0 })
    let revisions = Set([snapshotSHA, record?.sha, requestedRevision].compactMap { $0 })
    guard ids.count <= 1, revisions.count <= 1 else {
      throw MLXBackendError.invalidConfiguration(
        "model_id or model_revision disagrees with snapshot path or snapshot.json")
    }
    id =
      ids.first
      ?? (local == nil ? MLXBackendInfo.defaultModelID : "local/\(directory.lastPathComponent)")
    revision = revisions.first ?? (local == nil ? MLXBackendInfo.defaultModelRevision : "unknown")
    revisionSource =
      record != nil
      ? "snapshot.json"
      : snapshotSHA != nil
        ? "local HF snapshot path"
        : requestedRevision != nil ? "backend-config model_revision" : "unversioned local directory"
  }

  func validate(_ probe: CheckpointProbe) throws {
    guard ["base", "custom_voice"].contains(probe.ttsModelType),
      ["0b6", "1b7"].contains(probe.ttsModelSize),
      probe.hiddenSize == (probe.ttsModelSize == "0b6" ? 1024 : 2048),
      !probe.languageMap.isEmpty
    else {
      throw MLXBackendError.invalidModelDirectory(
        path: directory.path,
        reason: "expected a 0.6B or 1.7B CustomVoice/Base config with codec languages")
    }
    let name = id.lowercased()
    let expectedSize = probe.ttsModelSize == "0b6" ? "0.6b" : "1.7b"
    let expectedType = probe.ttsModelType == "base" ? "base" : "customvoice"
    for label in ["0.6b", "1.7b", "base", "customvoice", "4bit", "8bit"] {
      if name.split(separator: "-").contains(Substring(label)),
        label != expectedSize, label != expectedType,
        label != probe.quantizationBits.map({ "\($0)bit" })
      {
        throw MLXBackendError.invalidConfiguration(
          "model_id \(id) disagrees with config.json (\(label))")
      }
    }
  }

  /// Keep generated tokenizer.json outside the source. Never reuse links from a different snapshot.
  func workingDirectory(_ explicit: String?) throws -> (URL, Bool) {
    let fm = FileManager.default
    let hasTokenizer = fm.fileExists(
      atPath: directory.appendingPathComponent("tokenizer.json").path)
    if hasTokenizer && explicit == nil { return (directory, false) }
    let key = sha256Hex(Data("\(directory.path)|\(revision)".utf8)).prefix(16)
    let overlay = explicit.map(expandPath) ?? expandPath(".local/mlxswift/models/qwen-\(key)")
    if directory.resolvingSymlinksInPath() == overlay.resolvingSymlinksInPath() {
      guard hasTokenizer else {
        throw MLXBackendError.invalidConfiguration(
          "working_dir must not write into the source checkpoint")
      }
      return (directory, false)
    }
    guard
      !isInsideDirectory(
        overlay.resolvingSymlinksInPath(), hfHubCacheDirectory().resolvingSymlinksInPath())
    else {
      throw MLXBackendError.invalidConfiguration(
        "working_dir must be outside the Hugging Face cache")
    }
    let created = !fm.fileExists(atPath: overlay.path)
    for path in ["", "speech_tokenizer"] {
      let source = directory.appendingPathComponent(path, isDirectory: true)
      let target = overlay.appendingPathComponent(path, isDirectory: true)
      guard (try? fm.destinationOfSymbolicLink(atPath: target.path)) == nil else {
        throw MLXBackendError.invalidConfiguration(
          "working directory must not be a symbolic link: \(target.path)")
      }
      try fm.createDirectory(at: target, withIntermediateDirectories: true)
      let files = try fm.contentsOfDirectory(atPath: source.path).filter {
        $0.hasSuffix(".safetensors") || $0.hasSuffix(".json") || $0 == "merges.txt"
      }
      for item in try fm.contentsOfDirectory(atPath: target.path)
      where item.hasSuffix(".safetensors") && !files.contains(item) {
        throw MLXBackendError.invalidConfiguration("unexpected weight in working_dir: \(item)")
      }
      for name in files {
        let src = source.appendingPathComponent(name)
        let dst = target.appendingPathComponent(name)
        if fm.fileExists(atPath: dst.path) {
          guard src.resolvingSymlinksInPath() == dst.resolvingSymlinksInPath() else {
            throw MLXBackendError.invalidConfiguration(
              "working_dir contains a different \(name), choose a fresh overlay")
          }
        } else {
          try fm.createSymbolicLink(at: dst, withDestinationURL: src)
        }
      }
    }
    return (overlay, created)
  }
}

func configInt(_ config: [String: String], _ key: String, default defaultValue: Int) throws -> Int {
  guard let raw = nonEmpty(config[key]) else { return defaultValue }
  guard let value = Int(raw) else {
    throw MLXBackendError.invalidConfiguration("\(key)='\(raw)' is not an integer")
  }
  return value
}

func configDouble(_ config: [String: String], _ key: String, default defaultValue: Double) throws
  -> Double
{
  guard let raw = nonEmpty(config[key]) else { return defaultValue }
  guard let value = Double(raw), value.isFinite else {
    throw MLXBackendError.invalidConfiguration("\(key)='\(raw)' is not a finite number")
  }
  return value
}

func configFloat(_ config: [String: String], _ key: String, default defaultValue: Float) throws
  -> Float
{
  guard let raw = nonEmpty(config[key]) else { return defaultValue }
  guard let value = Float(raw), value.isFinite else {
    throw MLXBackendError.invalidConfiguration("\(key)='\(raw)' is not a finite number")
  }
  return value
}
