import CoreAI
import Foundation

/// Compute unit preference for Core AI model specialization.
public enum CoreAIComputePreference: String, CaseIterable, Codable, Sendable {
  case auto
  case cpu
  case gpu
  case neuralEngine

  public var specializationOptions: SpecializationOptions {
    switch self {
    case .auto:
      return .default
    case .cpu:
      return .cpuOnly
    case .gpu:
      return SpecializationOptions(preferredComputeUnitKind: .gpu)
    case .neuralEngine:
      return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    }
  }

  public static let allowedList = Self.allCases.map(\.rawValue).joined(separator: "|")
}

/// Hardware & Core AI runtime capabilities reported by this Apple Silicon device.
public struct CoreAIDeviceReport: Codable, Sendable {
  public let runtime: String
  public let deviceArchitecture: String
  public let availableComputeUnits: [String]
  public let supportsCPU: Bool
  public let supportsGPU: Bool
  public let supportsNeuralEngine: Bool
}

public enum CoreAIHardware {
  public static func probe() -> CoreAIDeviceReport {
    let kinds = ComputeUnitKind.availableKinds
    var names: [String] = []
    if kinds.contains(.cpu) { names.append("cpu") }
    if kinds.contains(.gpu) { names.append("gpu") }
    if kinds.contains(.neuralEngine) { names.append("neuralEngine") }
    return CoreAIDeviceReport(
      runtime: "apple-coreai (macOS 27+ / iOS 27+)",
      deviceArchitecture: AIModel.deviceArchitectureName,
      availableComputeUnits: names,
      supportsCPU: kinds.contains(.cpu),
      supportsGPU: kinds.contains(.gpu),
      supportsNeuralEngine: kinds.contains(.neuralEngine)
    )
  }
}
