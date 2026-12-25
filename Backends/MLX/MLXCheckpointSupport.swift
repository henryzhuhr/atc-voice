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

/// Create `overlay` (if needed) and symlink every entry of `source` into it.
/// `tokenizer.json` is intentionally absent for a fresh HF snapshot so the upstream
/// loader generates it inside the overlay, leaving the HF cache untouched.
func prepareSymlinkOverlay(source: URL, overlay: URL) throws {
  let fm = FileManager.default
  try fm.createDirectory(at: overlay, withIntermediateDirectories: true)
  try ensureOverlayEntries(source: source, overlay: overlay)
}

func ensureOverlayEntries(source: URL, overlay: URL) throws {
  let fm = FileManager.default
  try fm.createDirectory(at: overlay, withIntermediateDirectories: true)
  let entries: [URL]
  do {
    entries = try fm.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
  } catch {
    throw MLXBackendError.invalidModelDirectory(
      path: source.path, reason: "cannot list model directory: \(describeError(error))")
  }
  for entry in entries {
    let dest = overlay.appendingPathComponent(entry.lastPathComponent)
    if fm.fileExists(atPath: dest.path) { continue }
    // fileExists is false for a dangling symlink; clear it before recreating.
    if (try? fm.destinationOfSymbolicLink(atPath: dest.path)) != nil {
      try? fm.removeItem(at: dest)
    }
    var isDirectory: ObjCBool = false
    if fm.fileExists(atPath: entry.path, isDirectory: &isDirectory), isDirectory.boolValue {
      // Mirror directories as real directories with symlinked files. A symlink to
      // the whole `speech_tokenizer` directory makes Foundation's directory
      // enumeration fail with ENOTDIR in the upstream loader.
      try fm.createDirectory(at: dest, withIntermediateDirectories: true)
      for child in try fm.contentsOfDirectory(at: entry, includingPropertiesForKeys: nil) {
        let childDest = dest.appendingPathComponent(child.lastPathComponent)
        if fm.fileExists(atPath: childDest.path) { continue }
        if (try? fm.destinationOfSymbolicLink(atPath: childDest.path)) != nil {
          try? fm.removeItem(at: childDest)
        }
        try fm.createSymbolicLink(at: childDest, withDestinationURL: child)
      }
    } else {
      try fm.createSymbolicLink(at: dest, withDestinationURL: entry)
    }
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
