import Foundation

// MARK: - Digests and receipts

public struct CoreMLFileDigest: Codable, Sendable {
  public let path: String
  public let sizeBytes: Int64
  public let sha256: String

  enum CodingKeys: String, CodingKey {
    case path
    case sizeBytes = "size_bytes"
    case sha256
  }
}

public struct CoreMLDownloadMarker: Codable, Sendable {
  public var schema: Int
  public var modelRepo: String
  public var modelRevision: String
  public var modelFolder: String
  public var variantsInstalled: [String]
  public var componentVariants: [String: String]
  public var tokenizerRepo: String
  public var tokenizerRevision: String
  public var tokenizerFolder: String
  public var fileCount: Int
  public var modelTotalBytes: Int64
  public var manifestSha256: String
  public var installedAt: String
  public var adapterVersion: String
  public var ttskitRevision: String

  enum CodingKeys: String, CodingKey {
    case schema
    case modelRepo = "model_repo"
    case modelRevision = "model_revision"
    case modelFolder = "model_folder"
    case variantsInstalled = "variants_installed"
    case componentVariants = "component_variants"
    case tokenizerRepo = "tokenizer_repo"
    case tokenizerRevision = "tokenizer_revision"
    case tokenizerFolder = "tokenizer_folder"
    case fileCount = "file_count"
    case modelTotalBytes = "model_total_bytes"
    case manifestSha256 = "manifest_sha256"
    case installedAt = "installed_at"
    case adapterVersion = "adapter_version"
    case ttskitRevision = "ttskit_revision"
  }
}

public struct CoreMLTokenizerMarker: Codable, Sendable {
  public var schema: Int
  public var tokenizerRepo: String
  public var tokenizerRevision: String
  public var tokenizerFolder: String
  public var files: [CoreMLFileDigest]
  public var installedAt: String

  enum CodingKeys: String, CodingKey {
    case schema
    case tokenizerRepo = "tokenizer_repo"
    case tokenizerRevision = "tokenizer_revision"
    case tokenizerFolder = "tokenizer_folder"
    case files
    case installedAt = "installed_at"
  }
}

public struct CoreMLDownloadReport: Codable, Sendable {
  public var report: String = "coreml-model-download"
  public var backend: String
  public var adapterVersion: String
  public var ttskitRevision: String
  public var modelId: String
  public var modelRepo: String
  public var modelRevision: String
  public var modelVariant: String
  public var modelVersionDir: String
  public var componentVariants: [String: String]
  public var modelFolder: String
  public var downloadBase: String
  public var modelWasCachedBefore: Bool
  public var tokenizerRepo: String
  public var tokenizerRevision: String
  public var tokenizerFolder: String
  public var tokenizerWasCachedBefore: Bool
  public var modelFiles: [CoreMLFileDigest]
  public var tokenizerFiles: [CoreMLFileDigest]
  public var modelFileCount: Int
  public var modelTotalBytes: Int64
  public var tokenizerTotalBytes: Int64
  public var totalBytes: Int64
  public var modelManifestSha256: String
  public var downloadSeconds: Double
  public var hashingSeconds: Double
  public var startedAt: String
  public var finishedAt: String
  public var host: [String: String]

  enum CodingKeys: String, CodingKey {
    case report
    case backend
    case adapterVersion = "adapter_version"
    case ttskitRevision = "ttskit_revision"
    case modelId = "model_id"
    case modelRepo = "model_repo"
    case modelRevision = "model_revision"
    case modelVariant = "model_variant"
    case modelVersionDir = "model_version_dir"
    case componentVariants = "component_variants"
    case modelFolder = "model_folder"
    case downloadBase = "download_base"
    case modelWasCachedBefore = "model_was_cached_before"
    case tokenizerRepo = "tokenizer_repo"
    case tokenizerRevision = "tokenizer_revision"
    case tokenizerFolder = "tokenizer_folder"
    case tokenizerWasCachedBefore = "tokenizer_was_cached_before"
    case modelFiles = "model_files"
    case tokenizerFiles = "tokenizer_files"
    case modelFileCount = "model_file_count"
    case modelTotalBytes = "model_total_bytes"
    case tokenizerTotalBytes = "tokenizer_total_bytes"
    case totalBytes = "total_bytes"
    case modelManifestSha256 = "model_manifest_sha256"
    case downloadSeconds = "download_seconds"
    case hashingSeconds = "hashing_seconds"
    case startedAt = "started_at"
    case finishedAt = "finished_at"
    case host
  }
}
