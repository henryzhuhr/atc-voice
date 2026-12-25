import CryptoKit
import Foundation
import TTSKit

// MARK: - Digests and receipts

public struct CoreMLFileDigest: Codable, Sendable {
    public let path: String
    public let size_bytes: Int64
    public let sha256: String
}

/// Written next to the downloaded weights (`<downloadBase>/models/argmaxinc/ttskit-coreml/.ttskit-download.json`).
/// It pins which Hugging Face revision (and which model variants) the unversioned TTSKit Hub
/// cache directory currently holds, so a later run cannot silently label stale weights with a
/// different revision.
public struct CoreMLDownloadMarker: Codable, Sendable {
    public var schema: Int
    public var model_repo: String
    public var model_revision: String
    public var model_folder: String
    public var variants_installed: [String]
    public var component_variants: [String: String]
    public var tokenizer_repo: String
    public var tokenizer_revision: String
    public var tokenizer_folder: String
    public var file_count: Int
    public var model_total_bytes: Int64
    public var manifest_sha256: String
    public var installed_at: String
    public var adapter_version: String
    public var ttskit_revision: String
}

/// Written inside the tokenizer folder (`<downloadBase>/tokenizer/qwen3-0.6b/.ttskit-tokenizer.json`).
public struct CoreMLTokenizerMarker: Codable, Sendable {
    public var schema: Int
    public var tokenizer_repo: String
    public var tokenizer_revision: String
    public var tokenizer_folder: String
    public var files: [CoreMLFileDigest]
    public var installed_at: String
}

/// Full receipt of `voice-bench-coreml --download-only`. Printed to stdout and, with
/// `--manifest <path>`, saved as JSON: revision, every file's size and SHA-256, totals and timing.
public struct CoreMLDownloadReport: Codable, Sendable {
    public var report: String = "coreml-model-download"
    public var backend: String
    public var adapter_version: String
    public var ttskit_revision: String
    public var model_id: String
    public var model_repo: String
    public var model_revision: String
    public var model_variant: String
    public var model_version_dir: String
    public var component_variants: [String: String]
    public var model_folder: String
    public var download_base: String
    public var model_was_cached_before: Bool
    public var tokenizer_repo: String
    public var tokenizer_revision: String
    public var tokenizer_folder: String
    public var tokenizer_was_cached_before: Bool
    public var model_files: [CoreMLFileDigest]
    public var tokenizer_files: [CoreMLFileDigest]
    public var model_file_count: Int
    public var model_total_bytes: Int64
    public var tokenizer_total_bytes: Int64
    public var total_bytes: Int64
    public var model_manifest_sha256: String
    public var download_seconds: Double
    public var hashing_seconds: Double
    public var started_at: String
    public var finished_at: String
    public var host: [String: String]
}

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
    public static func resolveLocalCache(for config: CoreMLBackendConfiguration) throws -> (modelFolder: URL, tokenizerFolder: URL) {
        let markerURL = markerURL(for: config)
        guard let markerData = try? Data(contentsOf: markerURL) else {
            throw CoreMLBackendError.modelNotPrepared(
                "no download marker at \(markerURL.path). Run `voice-bench-coreml --download-only` first (downloads are kept out of timed runs).")
        }
        let marker: CoreMLDownloadMarker
        do {
            marker = try JSONDecoder().decode(CoreMLDownloadMarker.self, from: markerData)
        } catch {
            throw CoreMLBackendError.modelNotPrepared("cannot decode download marker \(markerURL.path): \(error)")
        }
        if marker.model_repo != CoreMLBackendConstants.modelRepo {
            throw CoreMLBackendError.modelNotPrepared(
                "download marker at \(markerURL.path) is for repo '\(marker.model_repo)', expected '\(CoreMLBackendConstants.modelRepo)'.")
        }
        if marker.model_revision != config.downloadRevision {
            throw CoreMLBackendError.modelNotPrepared(
                "local cache holds revision \(marker.model_revision) but download_revision=\(config.downloadRevision). TTSKit's Hub cache layout is not revision-versioned; use a separate download_base or re-download into a fresh directory. Refusing to label old weights as another revision.")
        }
        if !marker.variants_installed.contains(config.modelKey) {
            throw CoreMLBackendError.modelNotPrepared(
                "model variant '\(config.modelKey)' is not installed at \(config.modelFolderPath) (installed: \(marker.variants_installed.joined(separator: ", "))). Run `voice-bench-coreml --download-only --backend-config model=\(config.modelKey)`.")
        }
        let modelFolder = URL(fileURLWithPath: marker.model_folder, isDirectory: true)
        guard FileManager.default.fileExists(atPath: modelFolder.path) else {
            throw CoreMLBackendError.modelNotPrepared(
                "download marker points to \(modelFolder.path), which does not exist. Run `voice-bench-coreml --download-only`.")
        }
        let missingComponents = try missingModelComponents(config: config, modelFolder: modelFolder)
        if !missingComponents.isEmpty {
            throw CoreMLBackendError.modelNotPrepared(
                "missing CoreML component(s) \(missingComponents.joined(separator: ", ")) under \(modelFolder.path). Re-run `voice-bench-coreml --download-only`.")
        }

        let tokenizerMarkerURL = tokenizerMarkerURL(for: config)
        guard let tokenizerMarkerData = try? Data(contentsOf: tokenizerMarkerURL),
              let tokenizerMarker = try? JSONDecoder().decode(CoreMLTokenizerMarker.self, from: tokenizerMarkerData) else {
            throw CoreMLBackendError.tokenizerNotPrepared(
                "no tokenizer marker at \(tokenizerMarkerURL.path). Run `voice-bench-coreml --download-only`.")
        }
        if tokenizerMarker.tokenizer_revision != config.tokenizerRevision {
            throw CoreMLBackendError.tokenizerNotPrepared(
                "tokenizer folder holds revision \(tokenizerMarker.tokenizer_revision) but tokenizer_revision=\(config.tokenizerRevision). Use a separate tokenizer_folder or re-run `--download-only`.")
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
    static func missingModelComponents(config: CoreMLBackendConfiguration, modelFolder: URL) throws -> [String] {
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
                throw CoreMLBackendError.downloadFailed("existing download marker at \(markerURL.path) cannot be decoded; inspect or remove it explicitly.")
            }
            existingMarker = parsed
            if parsed.model_repo == CoreMLBackendConstants.modelRepo, parsed.model_revision != config.downloadRevision {
                throw CoreMLBackendError.downloadFailed(
                    "cache at \(config.modelFolderPath) was installed from revision \(parsed.model_revision), requested \(config.downloadRevision). TTSKit's cache layout has no per-revision directory; use a fresh download_base or remove the cache explicitly. Refusing to mix revisions.")
            }
        }

        let modelCachedBefore = existingMarker != nil && existingMarker!.variants_installed.contains(config.modelKey)
            && ((try? missingModelComponents(config: config, modelFolder: config.modelFolderURL)) ?? ["probe-failed"]).isEmpty
        let tokenizerCachedBefore = tokenizerFilesComplete(config: config) && tokenizerMarkerRevisision(config: config) == config.tokenizerRevision

        // 1. Model weights through TTSKit's own downloader (the task requires TTSKit download).
        log("[coreml] model source: \(CoreMLBackendConstants.modelRepo) revision \(config.downloadRevision)")
        log("[coreml] download base: \(config.downloadBase)")
        if modelCachedBefore {
            log("[coreml] model files already present for variant \(config.modelKey); TTSKit will validate the local cache")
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
                "TTSKit.download failed for \(CoreMLBackendConstants.modelRepo)@\(config.downloadRevision) after \(maxAttempts) attempts: \(lastDownloadError.map { "\($0)" } ?? "unknown error")")
        }
        guard fm.fileExists(atPath: resolvedFolder.path) else {
            throw CoreMLBackendError.downloadFailed("TTSKit.download returned missing folder \(resolvedFolder.path)")
        }
        let missingAfter = try missingModelComponents(config: config, modelFolder: resolvedFolder)
        if !missingAfter.isEmpty {
            throw CoreMLBackendError.downloadFailed(
                "download completed but component(s) are missing: \(missingAfter.joined(separator: ", ")) under \(resolvedFolder.path)")
        }
        let downloadSeconds = Double(DispatchTime.now().uptimeNanoseconds - startedNanos) / 1_000_000_000.0

        // 2. Tokenizer files (TTSKit fetches Qwen/Qwen3-0.6B via the default Hub cache otherwise).
        let tokenizerMarkerNeedsWrite: Bool
        if tokenizerCachedBefore {
            log("[coreml] tokenizer files already present in \(config.tokenizerFolder); TTSKit will load them from disk (no network)")
            tokenizerMarkerNeedsWrite = false
        } else {
            log("[coreml] fetching tokenizer \(CoreMLBackendConstants.tokenizerRepo)@\(config.tokenizerRevision) into \(config.tokenizerFolder)")
            try await downloadTokenizer(config: config, log: log)
            tokenizerMarkerNeedsWrite = true
        }

        // 3. Hash every model + tokenizer file for the manifest.
        let hashStart = DispatchTime.now().uptimeNanoseconds
        let modelFiles = try enumerateModelFiles(config: config, modelFolder: resolvedFolder)
        let tokenizerFiles = try tokenizerFileDigests(config: config)
        let modelManifestDigest = manifestDigest(modelFiles)
        let hashingSeconds = Double(DispatchTime.now().uptimeNanoseconds - hashStart) / 1_000_000_000.0
        let modelTotal = modelFiles.reduce(Int64(0)) { $0 + $1.size_bytes }
        let tokenizerTotal = tokenizerFiles.reduce(Int64(0)) { $0 + $1.size_bytes }
        let finishedAt = ISO8601DateFormatter().string(from: Date())
        let markerTimestamp = ISO8601DateFormatter().string(from: Date())
        let totalSeconds = Double(DispatchTime.now().uptimeNanoseconds - startedNanos) / 1_000_000_000.0

        // 4. Persist markers (revision provenance for future runs).
        var installedVariants = existingMarker?.variants_installed ?? []
        if !installedVariants.contains(config.modelKey) { installedVariants.append(config.modelKey) }
        installedVariants.sort()
        var variantMap = existingMarker?.component_variants ?? [:]
        for (component, variant) in config.componentVariants {
            variantMap["\(config.modelKey):\(component)"] = variant
        }
        let marker = CoreMLDownloadMarker(
            schema: 1,
            model_repo: CoreMLBackendConstants.modelRepo,
            model_revision: config.downloadRevision,
            model_folder: resolvedFolder.path,
            variants_installed: installedVariants,
            component_variants: variantMap,
            tokenizer_repo: CoreMLBackendConstants.tokenizerRepo,
            tokenizer_revision: config.tokenizerRevision,
            tokenizer_folder: config.tokenizerFolder,
            file_count: modelFiles.count,
            model_total_bytes: modelTotal,
            manifest_sha256: modelManifestDigest,
            installed_at: markerTimestamp,
            adapter_version: CoreMLBackendConstants.adapterVersion,
            ttskit_revision: CoreMLBackendConstants.ttskitRevision
        )
        try writeJSON(marker, to: markerURL)
        if tokenizerMarkerNeedsWrite || tokenizerMarkerRevisision(config: config) != config.tokenizerRevision {
            let tokenizerMarker = CoreMLTokenizerMarker(
                schema: 1,
                tokenizer_repo: CoreMLBackendConstants.tokenizerRepo,
                tokenizer_revision: config.tokenizerRevision,
                tokenizer_folder: config.tokenizerFolder,
                files: tokenizerFiles,
                installed_at: markerTimestamp
            )
            try writeJSON(tokenizerMarker, to: tokenizerMarkerURL(for: config))
        }

        return CoreMLDownloadReport(
            backend: CoreMLBackendConstants.backendIdentifier,
            adapter_version: CoreMLBackendConstants.adapterVersion,
            ttskit_revision: CoreMLBackendConstants.ttskitRevision,
            model_id: config.modelID,
            model_repo: CoreMLBackendConstants.modelRepo,
            model_revision: config.downloadRevision,
            model_variant: config.modelKey,
            model_version_dir: config.modelVersionDir,
            component_variants: Dictionary(uniqueKeysWithValues: config.componentVariants.map { ($0.component, $0.variant) }),
            model_folder: resolvedFolder.path,
            download_base: config.downloadBase,
            model_was_cached_before: modelCachedBefore,
            tokenizer_repo: CoreMLBackendConstants.tokenizerRepo,
            tokenizer_revision: config.tokenizerRevision,
            tokenizer_folder: config.tokenizerFolder,
            tokenizer_was_cached_before: tokenizerCachedBefore,
            model_files: modelFiles,
            tokenizer_files: tokenizerFiles,
            model_file_count: modelFiles.count,
            model_total_bytes: modelTotal,
            tokenizer_total_bytes: tokenizerTotal,
            total_bytes: modelTotal + tokenizerTotal,
            model_manifest_sha256: modelManifestDigest,
            download_seconds: downloadSeconds,
            hashing_seconds: hashingSeconds,
            started_at: startedAt,
            finished_at: finishedAt,
            host: hostSummary()
        )
    }

    // MARK: Tokenizer download

    private static func tokenizerFilesComplete(config: CoreMLBackendConfiguration) -> Bool {
        tokenizerFileNames.allSatisfy { name in
            let url = config.tokenizerFolderURL.appendingPathComponent(name)
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                  let size = attrs[.size] as? NSNumber else { return false }
            return size.intValue > 0
        }
    }

    private static func tokenizerMarkerRevisision(config: CoreMLBackendConfiguration) -> String? {
        guard let data = try? Data(contentsOf: tokenizerMarkerURL(for: config)),
              let marker = try? JSONDecoder().decode(CoreMLTokenizerMarker.self, from: data) else { return nil }
        return marker.tokenizer_revision
    }

    private static func downloadTokenizer(config: CoreMLBackendConfiguration, log: @Sendable (String) -> Void) async throws {
        let fm = FileManager.default
        let base = "https://huggingface.co/\(CoreMLBackendConstants.tokenizerRepo)/resolve/\(config.tokenizerRevision)/"
        // If an older marker/revision is present, refresh every file so the folder is internally consistent.
        let refreshAll = tokenizerMarkerRevisision(config: config) != config.tokenizerRevision
        for name in tokenizerFileNames {
            let target = config.tokenizerFolderURL.appendingPathComponent(name)
            if !refreshAll, fm.fileExists(atPath: target.path),
               let attrs = try? fm.attributesOfItem(atPath: target.path),
               (attrs[.size] as? NSNumber)?.intValue ?? 0 > 0 {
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
                        throw CoreMLBackendError.downloadFailed("HTTP \(http.statusCode) for \(url.absoluteString)")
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
                        do { try await Task.sleep(nanoseconds: UInt64(attempt * 2) * 1_000_000_000) } catch { throw CancellationError() }
                    }
                }
            }
            guard let data = downloaded else {
                throw CoreMLBackendError.downloadFailed("tokenizer download failed for \(url.absoluteString): \(lastError ?? "unknown error")")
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

    private static func enumerateModelFiles(config: CoreMLBackendConfiguration, modelFolder: URL) throws -> [CoreMLFileDigest] {
        let fm = FileManager.default
        let root = modelFolder.resolvingSymlinksInPath()
        let rootPath = root.path.hasSuffix("/") ? root.path : root.path + "/"
        var files: [CoreMLFileDigest] = []
        for (component, variant) in config.componentVariants {
            let dir = root
                .appendingPathComponent(CoreMLBackendConstants.modelFamilyDir, isDirectory: true)
                .appendingPathComponent(component, isDirectory: true)
                .appendingPathComponent(config.modelVersionDir, isDirectory: true)
                .appendingPathComponent(variant, isDirectory: true)
            guard fm.fileExists(atPath: dir.path) else {
                throw CoreMLBackendError.downloadFailed("component directory missing: \(dir.path)")
            }
            guard let enumerator = fm.enumerator(
                at: dir,
                includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey],
                options: []
            ) else {
                throw CoreMLBackendError.downloadFailed("cannot enumerate \(dir.path)")
            }
            var componentFiles: [URL] = []
            for case let url as URL in enumerator {
                let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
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
                files.append(CoreMLFileDigest(path: relative, size_bytes: digest.size, sha256: digest.sha256))
            }
        }
        return files.sorted { $0.path < $1.path }
    }

    private static func tokenizerFileDigests(config: CoreMLBackendConfiguration) throws -> [CoreMLFileDigest] {
        var files: [CoreMLFileDigest] = []
        for name in tokenizerFileNames {
            let url = config.tokenizerFolderURL.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw CoreMLBackendError.tokenizerNotPrepared("missing \(url.path)")
            }
            let digest = try sha256Hex(ofFileAt: url)
            files.append(CoreMLFileDigest(path: "tokenizer/\(name)", size_bytes: digest.size, sha256: digest.sha256))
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
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    static func hostSummary() -> [String: String] {
        var info: [String: String] = [
            "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
            "processor_count": String(ProcessInfo.processInfo.activeProcessorCount),
            "swift_runtime": "Apple Swift 6.4.4 (swiftlang-6.4.4.3.6 clang-2100.5.3.3)"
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
