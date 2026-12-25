import CryptoKit
import Foundation
import TTSKit

// MARK: - Model store

public enum CoreMLModelStore {
  public static let tokenizerFileNames = ["config.json", "tokenizer_config.json", "tokenizer.json"]
  public static let tokenizerMarkerName = ".ttskit-tokenizer.json"

  // MARK: Marker paths

  public static func markerURL(for config: CoreMLBackendConfiguration) -> URL {
    config.modelFolderURL.appendingPathComponent(CoreMLBackendConstants.downloadMarkerName)
  }

  public static func tokenizerMarkerURL(for config: CoreMLBackendConfiguration) -> URL {
    config.tokenizerFolderURL.appendingPathComponent(tokenizerMarkerName)
  }

  // MARK: Local cache resolution (no network)

  /// Checks that the local cache matches the requested revision/variant and returns the two
  /// folders TTSKit must load from. Throws an explicit, actionable error when anything is
  /// missing or stale; it never downloads and never substitutes a different model/revision.
  public static func resolveLocalCache(for config: CoreMLBackendConfiguration) throws -> (
    modelFolder: URL, tokenizerFolder: URL
  ) {
    let markerURL = markerURL(for: config)
    guard let markerData = try? Data(contentsOf: markerURL) else {
      throw CoreMLBackendError.modelNotPrepared(
        "no download marker at \(markerURL.path). Run `voice-bench-coreml --download-only` first (downloads are kept out of timed runs)."
      )
    }
    let marker: CoreMLDownloadMarker
    do {
      marker = try JSONDecoder().decode(CoreMLDownloadMarker.self, from: markerData)
    } catch {
      throw CoreMLBackendError.modelNotPrepared(
        "cannot decode download marker \(markerURL.path): \(error)")
    }
    if marker.modelRepo != CoreMLBackendConstants.modelRepo {
      throw CoreMLBackendError.modelNotPrepared(
        "download marker at \(markerURL.path) is for repo '\(marker.modelRepo)', expected '\(CoreMLBackendConstants.modelRepo)'."
      )
    }
    if marker.modelRevision != config.downloadRevision {
      throw CoreMLBackendError.modelNotPrepared(
        "local cache holds revision \(marker.modelRevision) but download_revision=\(config.downloadRevision). TTSKit's Hub cache layout is not revision-versioned; use a separate downloadBase or re-download into a fresh directory. Refusing to label old weights as another revision."
      )
    }
    if !marker.variantsInstalled.contains(config.modelKey) {
      throw CoreMLBackendError.modelNotPrepared(
        "model variant '\(config.modelKey)' is not installed at \(config.modelFolderPath) (installed: \(marker.variantsInstalled.joined(separator: ", "))). Run `voice-bench-coreml --download-only --backend-config model=\(config.modelKey)`."
      )
    }
    let modelFolder = URL(fileURLWithPath: marker.modelFolder, isDirectory: true)
    guard FileManager.default.fileExists(atPath: modelFolder.path) else {
      throw CoreMLBackendError.modelNotPrepared(
        "download marker points to \(modelFolder.path), which does not exist. Run `voice-bench-coreml --download-only`."
      )
    }
    let missingComponents = try missingModelComponents(config: config, modelFolder: modelFolder)
    if !missingComponents.isEmpty {
      throw CoreMLBackendError.modelNotPrepared(
        "missing CoreML component(s) \(missingComponents.joined(separator: ", ")) under \(modelFolder.path). Re-run `voice-bench-coreml --download-only`."
      )
    }

    let tokenizerMarkerURL = tokenizerMarkerURL(for: config)
    guard let tokenizerMarkerData = try? Data(contentsOf: tokenizerMarkerURL),
      let tokenizerMarker = try? JSONDecoder().decode(
        CoreMLTokenizerMarker.self, from: tokenizerMarkerData)
    else {
      throw CoreMLBackendError.tokenizerNotPrepared(
        "no tokenizer marker at \(tokenizerMarkerURL.path). Run `voice-bench-coreml --download-only`."
      )
    }
    if tokenizerMarker.tokenizerRevision != config.tokenizerRevision {
      throw CoreMLBackendError.tokenizerNotPrepared(
        "tokenizer folder holds revision \(tokenizerMarker.tokenizerRevision) but tokenizerRevision=\(config.tokenizerRevision). Use a separate tokenizerFolder or re-run `--download-only`."
      )
    }
    for name in tokenizerFileNames {
      let fileURL = config.tokenizerFolderURL.appendingPathComponent(name)
      guard FileManager.default.fileExists(atPath: fileURL.path) else {
        throw CoreMLBackendError.tokenizerNotPrepared(
          "missing \(fileURL.path). Run `voice-bench-coreml --download-only`.")
      }
    }
    return (modelFolder, config.tokenizerFolderURL)
  }

  /// Returns the CoreML component names whose `.mlmodelc`/`.mlpackage` bundle is absent.
  static func missingModelComponents(config: CoreMLBackendConfiguration, modelFolder: URL) throws
    -> [String]
  {
    var missing: [String] = []
    let probe = TTSKitConfig(model: config.model, modelFolder: modelFolder)
    for (component, variant) in config.componentVariants {
      let url = probe.modelURL(component: component, variant: variant)
      if url == nil || !FileManager.default.fileExists(atPath: url!.path) {
        missing.append("\(component)/\(config.modelVersionDir)/\(variant)")
      }
    }
    return missing
  }

  // MARK: Download / manifest

  /// Downloads the configured model variant with TTSKit (plus the Qwen tokenizer files that
  /// TTSKit would otherwise fetch implicitly into the user's default Hub cache), then hashes
  /// every file and writes the revision markers. Must not be called inside timed runs.
  public static func install(
    _ config: CoreMLBackendConfiguration,
    progress: (@Sendable (String) -> Void)? = nil
  ) async throws -> CoreMLDownloadReport {
    let fm = FileManager.default
    let startedAt = ISO8601DateFormatter().string(from: Date())
    let startedNanos = DispatchTime.now().uptimeNanoseconds
    let log: @Sendable (String) -> Void = { message in progress?(message) }

    try fm.createDirectory(at: config.modelFolderURL, withIntermediateDirectories: true)
    try fm.createDirectory(at: config.tokenizerFolderURL, withIntermediateDirectories: true)

    // Refuse to relabel an existing cache installed from a different revision.
    let markerURL = markerURL(for: config)
    var existingMarker: CoreMLDownloadMarker?
    if let data = try? Data(contentsOf: markerURL) {
      guard let parsed = try? JSONDecoder().decode(CoreMLDownloadMarker.self, from: data) else {
        throw CoreMLBackendError.downloadFailed(
          "existing download marker at \(markerURL.path) cannot be decoded; inspect or remove it explicitly."
        )
      }
      existingMarker = parsed
      if parsed.modelRepo == CoreMLBackendConstants.modelRepo,
        parsed.modelRevision != config.downloadRevision
      {
        throw CoreMLBackendError.downloadFailed(
          "cache at \(config.modelFolderPath) was installed from revision \(parsed.modelRevision), requested \(config.downloadRevision). TTSKit's cache layout has no per-revision directory; use a fresh downloadBase or remove the cache explicitly. Refusing to mix revisions."
        )
      }
    }

    let modelCachedBefore =
      existingMarker != nil && existingMarker!.variantsInstalled.contains(config.modelKey)
      && ((try? missingModelComponents(config: config, modelFolder: config.modelFolderURL)) ?? [
        "probe-failed"
      ]).isEmpty
    let tokenizerCachedBefore =
      tokenizerFilesComplete(config: config)
      && tokenizerMarkerRevisision(config: config) == config.tokenizerRevision

    // 1. Model weights through TTSKit's own downloader (the task requires TTSKit download).
    log(
      "[coreml] model source: \(CoreMLBackendConstants.modelRepo) revision \(config.downloadRevision)"
    )
    log("[coreml] download base: \(config.downloadBase)")
    if modelCachedBefore {
      log(
        "[coreml] model files already present for variant \(config.modelKey); TTSKit will validate the local cache"
      )
    } else {
      log("[coreml] downloading variant \(config.modelKey) (\(config.modelVersionDir)) ...")
    }
    let downloadConfig = TTSKitConfig(
      model: config.model,
      downloadBase: config.downloadBaseURL,
      modelRepo: CoreMLBackendConstants.modelRepo,
      verbose: false,
      downloadRevision: config.downloadRevision,
      useBackgroundDownloadSession: false
    )
    let progressState = ProgressThrottle()
    var resolvedFolder: URL?
    var lastDownloadError: Error?
    let maxAttempts = 5
    var attempt = 0
    while attempt < maxAttempts, resolvedFolder == nil {
      attempt += 1
      do {
        resolvedFolder = try await TTSKit.download(config: downloadConfig) { p in
          progressState.update(fraction: p.fractionCompleted, log: log)
        }
      } catch {
        if Task.isCancelled { throw CancellationError() }
        lastDownloadError = error
        log("[coreml] download attempt \(attempt)/\(maxAttempts) failed: \(error)")
        if attempt < maxAttempts {
          let backoff = UInt64(attempt * 3) * 1_000_000_000
          log("[coreml] retrying in \(attempt * 3)s ...")
          do {
            try await Task.sleep(nanoseconds: backoff)
          } catch {
            throw CancellationError()
          }
        }
      }
    }
    guard let resolvedFolder else {
      throw CoreMLBackendError.downloadFailed(
        "TTSKit.download failed for \(CoreMLBackendConstants.modelRepo)@\(config.downloadRevision) after \(maxAttempts) attempts: \(lastDownloadError.map { "\($0)" } ?? "unknown error")"
      )
    }
    guard fm.fileExists(atPath: resolvedFolder.path) else {
      throw CoreMLBackendError.downloadFailed(
        "TTSKit.download returned missing folder \(resolvedFolder.path)")
    }
    let missingAfter = try missingModelComponents(config: config, modelFolder: resolvedFolder)
    if !missingAfter.isEmpty {
      throw CoreMLBackendError.downloadFailed(
        "download completed but component(s) are missing: \(missingAfter.joined(separator: ", ")) under \(resolvedFolder.path)"
      )
    }
    let downloadSeconds =
      Double(DispatchTime.now().uptimeNanoseconds - startedNanos) / 1_000_000_000.0

    // 2. Tokenizer files (TTSKit fetches Qwen/Qwen3-0.6B via the default Hub cache otherwise).
    let tokenizerMarkerNeedsWrite: Bool
    if tokenizerCachedBefore {
      log(
        "[coreml] tokenizer files already present in \(config.tokenizerFolder); TTSKit will load them from disk (no network)"
      )
      tokenizerMarkerNeedsWrite = false
    } else {
      log(
        "[coreml] fetching tokenizer \(CoreMLBackendConstants.tokenizerRepo)@\(config.tokenizerRevision) into \(config.tokenizerFolder)"
      )
      try await downloadTokenizer(config: config, log: log)
      tokenizerMarkerNeedsWrite = true
    }

    // 3. Hash every model + tokenizer file for the manifest.
    let hashStart = DispatchTime.now().uptimeNanoseconds
    let modelFiles = try enumerateModelFiles(config: config, modelFolder: resolvedFolder)
    let tokenizerFiles = try tokenizerFileDigests(config: config)
    let modelManifestDigest = manifestDigest(modelFiles)
    let hashingSeconds = Double(DispatchTime.now().uptimeNanoseconds - hashStart) / 1_000_000_000.0
    let modelTotal = modelFiles.reduce(Int64(0)) { $0 + $1.sizeBytes }
    let tokenizerTotal = tokenizerFiles.reduce(Int64(0)) { $0 + $1.sizeBytes }
    let finishedAt = ISO8601DateFormatter().string(from: Date())
    let markerTimestamp = ISO8601DateFormatter().string(from: Date())
    let totalSeconds = Double(DispatchTime.now().uptimeNanoseconds - startedNanos) / 1_000_000_000.0

    // 4. Persist markers (revision provenance for future runs).
    var installedVariants = existingMarker?.variantsInstalled ?? []
    if !installedVariants.contains(config.modelKey) { installedVariants.append(config.modelKey) }
    installedVariants.sort()
    var variantMap = existingMarker?.componentVariants ?? [:]
    for (component, variant) in config.componentVariants {
      variantMap["\(config.modelKey):\(component)"] = variant
    }
    let marker = CoreMLDownloadMarker(
      schema: 1,
      modelRepo: CoreMLBackendConstants.modelRepo,
      modelRevision: config.downloadRevision,
      modelFolder: resolvedFolder.path,
      variantsInstalled: installedVariants,
      componentVariants: variantMap,
      tokenizerRepo: CoreMLBackendConstants.tokenizerRepo,
      tokenizerRevision: config.tokenizerRevision,
      tokenizerFolder: config.tokenizerFolder,
      fileCount: modelFiles.count,
      modelTotalBytes: modelTotal,
      manifestSha256: modelManifestDigest,
      installedAt: markerTimestamp,
      adapterVersion: CoreMLBackendConstants.adapterVersion,
      ttskitRevision: CoreMLBackendConstants.ttskitRevision
    )
    try writeJSON(marker, to: markerURL)
    if tokenizerMarkerNeedsWrite
      || tokenizerMarkerRevisision(config: config) != config.tokenizerRevision
    {
      let tokenizerMarker = CoreMLTokenizerMarker(
        schema: 1,
        tokenizerRepo: CoreMLBackendConstants.tokenizerRepo,
        tokenizerRevision: config.tokenizerRevision,
        tokenizerFolder: config.tokenizerFolder,
        files: tokenizerFiles,
        installedAt: markerTimestamp
      )
      try writeJSON(tokenizerMarker, to: tokenizerMarkerURL(for: config))
    }

    return CoreMLDownloadReport(
      backend: CoreMLBackendConstants.backendIdentifier,
      adapterVersion: CoreMLBackendConstants.adapterVersion,
      ttskitRevision: CoreMLBackendConstants.ttskitRevision,
      modelId: config.modelID,
      modelRepo: CoreMLBackendConstants.modelRepo,
      modelRevision: config.downloadRevision,
      modelVariant: config.modelKey,
      modelVersionDir: config.modelVersionDir,
      componentVariants: Dictionary(
        uniqueKeysWithValues: config.componentVariants.map { ($0.component, $0.variant) }),
      modelFolder: resolvedFolder.path,
      downloadBase: config.downloadBase,
      modelWasCachedBefore: modelCachedBefore,
      tokenizerRepo: CoreMLBackendConstants.tokenizerRepo,
      tokenizerRevision: config.tokenizerRevision,
      tokenizerFolder: config.tokenizerFolder,
      tokenizerWasCachedBefore: tokenizerCachedBefore,
      modelFiles: modelFiles,
      tokenizerFiles: tokenizerFiles,
      modelFileCount: modelFiles.count,
      modelTotalBytes: modelTotal,
      tokenizerTotalBytes: tokenizerTotal,
      totalBytes: modelTotal + tokenizerTotal,
      modelManifestSha256: modelManifestDigest,
      downloadSeconds: downloadSeconds,
      hashingSeconds: hashingSeconds,
      startedAt: startedAt,
      finishedAt: finishedAt,
      host: hostSummary()
    )
  }

  // MARK: Tokenizer download

  private static func tokenizerFilesComplete(config: CoreMLBackendConfiguration) -> Bool {
    tokenizerFileNames.allSatisfy { name in
      let url = config.tokenizerFolderURL.appendingPathComponent(name)
      guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
        let size = attrs[.size] as? NSNumber
      else { return false }
      return size.intValue > 0
    }
  }

  private static func tokenizerMarkerRevisision(config: CoreMLBackendConfiguration) -> String? {
    guard let data = try? Data(contentsOf: tokenizerMarkerURL(for: config)),
      let marker = try? JSONDecoder().decode(CoreMLTokenizerMarker.self, from: data)
    else { return nil }
    return marker.tokenizerRevision
  }

  private static func downloadTokenizer(
    config: CoreMLBackendConfiguration, log: @Sendable (String) -> Void
  ) async throws {
    let fm = FileManager.default
    let base =
      "https://huggingface.co/\(CoreMLBackendConstants.tokenizerRepo)/resolve/\(config.tokenizerRevision)/"
    // If an older marker/revision is present, refresh every file so the folder is internally consistent.
    let refreshAll = tokenizerMarkerRevisision(config: config) != config.tokenizerRevision
    for name in tokenizerFileNames {
      let target = config.tokenizerFolderURL.appendingPathComponent(name)
      if !refreshAll, fm.fileExists(atPath: target.path),
        let attrs = try? fm.attributesOfItem(atPath: target.path),
        (attrs[.size] as? NSNumber)?.intValue ?? 0 > 0
      {
        continue
      }
      guard let url = URL(string: base + name) else {
        throw CoreMLBackendError.downloadFailed("invalid tokenizer URL for \(name)")
      }
      log("[coreml] tokenizer: GET \(url.absoluteString)")
      var request = URLRequest(url: url)
      request.timeoutInterval = 120
      var downloaded: Data?
      var lastError: String?
      var attempt = 0
      while attempt < 5, downloaded == nil {
        attempt += 1
        do {
          let (data, response) = try await URLSession.shared.data(for: request)
          guard let http = response as? HTTPURLResponse else {
            throw CoreMLBackendError.downloadFailed("non-HTTP response for \(url.absoluteString)")
          }
          guard http.statusCode == 200 else {
            throw CoreMLBackendError.downloadFailed(
              "HTTP \(http.statusCode) for \(url.absoluteString)")
          }
          guard !data.isEmpty else {
            throw CoreMLBackendError.downloadFailed("empty data for \(url.absoluteString)")
          }
          downloaded = data
        } catch {
          if Task.isCancelled { throw CancellationError() }
          lastError = "\(error)"
          log("[coreml] tokenizer: attempt \(attempt)/5 failed for \(name): \(error)")
          if attempt < 5 {
            do { try await Task.sleep(nanoseconds: UInt64(attempt * 2) * 1_000_000_000) } catch {
              throw CancellationError()
            }
          }
        }
      }
      guard let data = downloaded else {
        throw CoreMLBackendError.downloadFailed(
          "tokenizer download failed for \(url.absoluteString): \(lastError ?? "unknown error")")
      }
      do {
        try data.write(to: target, options: .atomic)
      } catch {
        throw CoreMLBackendError.downloadFailed("cannot write \(target.path): \(error)")
      }
      log(String(format: "[coreml] tokenizer: wrote %@ (%d bytes)", name, data.count))
    }
  }

  // MARK: Hashing

  static func sha256Hex(ofFileAt url: URL) throws -> (sha256: String, size: Int64) {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    var size: Int64 = 0
    while true {
      let chunk = try handle.read(upToCount: 4 * 1024 * 1024) ?? Data()
      if chunk.isEmpty { break }
      size += Int64(chunk.count)
      hasher.update(data: chunk)
    }
    let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
    return (digest, size)
  }

  private static func enumerateModelFiles(config: CoreMLBackendConfiguration, modelFolder: URL)
    throws -> [CoreMLFileDigest]
  {
    let fm = FileManager.default
    let root = modelFolder.resolvingSymlinksInPath()
    let rootPath = root.path.hasSuffix("/") ? root.path : root.path + "/"
    var files: [CoreMLFileDigest] = []
    for (component, variant) in config.componentVariants {
      let dir =
        root
        .appendingPathComponent(CoreMLBackendConstants.modelFamilyDir, isDirectory: true)
        .appendingPathComponent(component, isDirectory: true)
        .appendingPathComponent(config.modelVersionDir, isDirectory: true)
        .appendingPathComponent(variant, isDirectory: true)
      guard fm.fileExists(atPath: dir.path) else {
        throw CoreMLBackendError.downloadFailed("component directory missing: \(dir.path)")
      }
      guard
        let enumerator = fm.enumerator(
          at: dir,
          includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey],
          options: []
        )
      else {
        throw CoreMLBackendError.downloadFailed("cannot enumerate \(dir.path)")
      }
      var componentFiles: [URL] = []
      for case let url as URL in enumerator {
        let values = try url.resourceValues(forKeys: [
          .isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey,
        ])
        if values.isRegularFile == true || values.isSymbolicLink == true {
          componentFiles.append(url)
        }
      }
      for url in componentFiles.sorted(by: { $0.path < $1.path }) {
        let resolved = url.resolvingSymlinksInPath()
        let path = resolved.path
        guard path.hasPrefix(rootPath) else {
          throw CoreMLBackendError.downloadFailed("file \(path) escapes model folder \(root.path)")
        }
        let relative = String(path.dropFirst(rootPath.count))
        let digest = try sha256Hex(ofFileAt: resolved)
        files.append(
          CoreMLFileDigest(path: relative, sizeBytes: digest.size, sha256: digest.sha256))
      }
    }
    return files.sorted { $0.path < $1.path }
  }

  private static func tokenizerFileDigests(config: CoreMLBackendConfiguration) throws
    -> [CoreMLFileDigest]
  {
    var files: [CoreMLFileDigest] = []
    for name in tokenizerFileNames {
      let url = config.tokenizerFolderURL.appendingPathComponent(name)
      guard FileManager.default.fileExists(atPath: url.path) else {
        throw CoreMLBackendError.tokenizerNotPrepared("missing \(url.path)")
      }
      let digest = try sha256Hex(ofFileAt: url)
      files.append(
        CoreMLFileDigest(path: "tokenizer/\(name)", sizeBytes: digest.size, sha256: digest.sha256))
    }
    return files
  }

  static func manifestDigest(_ files: [CoreMLFileDigest]) -> String {
    var hasher = SHA256()
    for file in files.sorted(by: { $0.path < $1.path }) {
      let line = "\(file.sha256)  \(file.path)\n"
      hasher.update(data: Data(line.utf8))
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
  }

  // MARK: Helpers

  private static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    let data = try encoder.encode(value)
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: url, options: .atomic)
  }

  static func hostSummary() -> [String: String] {
    var info: [String: String] = [
      "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
      "processor_count": String(ProcessInfo.processInfo.activeProcessorCount),
      "swift_runtime": "Apple Swift 6.4.4 (swiftlang-6.4.4.3.6 clang-2100.5.3.3)",
    ]
    var size = 0
    if sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 0 {
      var value = [CChar](repeating: 0, count: size)
      if sysctlbyname("machdep.cpu.brand_string", &value, &size, nil, 0) == 0 {
        info["machine"] = String(cString: value)
      }
    }
    var mem: UInt64 = 0
    var memSize = MemoryLayout<UInt64>.size
    if sysctlbyname("hw.memsize", &mem, &memSize, nil, 0) == 0 {
      info["memory_bytes"] = String(mem)
    }
    return info
  }
}

/// Throttles TTSKit download progress to one stderr line per whole percent.
private final class ProgressThrottle: @unchecked Sendable {
  private let lock = NSLock()
  private var lastPercent = -1

  func update(fraction: Double, log: @Sendable (String) -> Void) {
    let percent = Int((max(0.0, min(1.0, fraction)) * 100).rounded(.down))
    lock.lock()
    let shouldLog = percent != lastPercent
    if shouldLog { lastPercent = percent }
    lock.unlock()
    if shouldLog {
      log(String(format: "[coreml] download progress: %d%%", percent))
    }
  }
}
