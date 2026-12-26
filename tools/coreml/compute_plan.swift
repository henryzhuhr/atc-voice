// swift tools/coreml/compute_plan.swift <run>/startup.json > <run>/compute-plan.jsonl
// Read the six local Qwen3-TTS components sequentially with the run's effective settings.
// MLComputePlan can warm compilation caches. Run after timing. It does not observe execution.
import CoreML
import Foundation

private struct Startup: Decodable {
  let backendMetadata: [String: String]
  enum CodingKeys: String, CodingKey {
    case backendMetadata = "backend_metadata"
  }

  func value(_ key: String) throws -> String {
    guard let value = backendMetadata[key], !value.isEmpty else {
      throw PlanError(description: "Missing backend_metadata.\(key)")
    }
    return value
  }
}

private struct PlanError: Error, CustomStringConvertible {
  let description: String
}

private struct Operation: Encodable {
  let path: String
  let type: String
  let outputs: [String]
  let preferred: String
  let supported: [String]?
}

private struct Component: Encodable {
  let evidence = "MLComputePlan only. Device preferences are not observed execution."
  let component: String
  let bundle: String
  let compute: String
  let configuredFunction: String
  let preferredCounts: [String: Int]
  let supportedCounts: [String: Int]
  let operations: [Operation]
}

private func deviceName(_ device: MLComputeDevice) -> String {
  switch device {
  case .cpu: return "CPU"
  case .gpu: return "GPU"
  case .neuralEngine: return "ANE"
  @unknown default: return "unknown"
  }
}

private func inspect(_ startup: Startup, component: String, variant: String) async throws
  -> Component
{
  let root = URL(fileURLWithPath: try startup.value("model_folder"))
  let version = try startup.value("model_version_dir")
  let folder = root.appending(path: "qwen3_tts/\(component)/\(version)/\(variant)")
  let bundles = try FileManager.default.contentsOfDirectory(
    at: folder, includingPropertiesForKeys: nil
  )
  .filter { $0.pathExtension == "mlmodelc" }
  guard bundles.count == 1, let bundle = bundles.first else {
    throw PlanError(description: "Expected one .mlmodelc in \(folder.path)")
  }

  let group = component.hasSuffix("_decoder") ? component : "embedder"
  let compute = try startup.value("compute.\(group)")
  let config = MLModelConfiguration()
  switch compute {
  case "all": config.computeUnits = .all
  case "cpuOnly": config.computeUnits = .cpuOnly
  case "cpuAndGPU": config.computeUnits = .cpuAndGPU
  case "cpuAndNeuralEngine": config.computeUnits = .cpuAndNeuralEngine
  default: throw PlanError(description: "Invalid compute units \(compute)")
  }
  if variant.contains("multifunction") {
    config.functionName = try startup.value("\(component)_mode")
  }
  let plan = try await MLComputePlan.load(contentsOf: bundle, configuration: config)
  let selected = config.functionName ?? "main"
  guard case .program(let program) = plan.modelStructure else {
    throw PlanError(description: "Expected an ML Program for \(component)")
  }
  // A specialization may expose only 'main'. Never count other functions in a shared asset.
  let name = program.functions.count == 1 && program.functions["main"] != nil ? "main" : selected
  guard let function = program.functions[name] else {
    throw PlanError(description: "Missing \(selected) in \(component) plan")
  }
  var operations: [Operation] = []
  func collect(_ block: MLModelStructure.Program.Block, path: String) {
    for (index, op) in block.operations.enumerated() {
      let location = "\(path)/\(index)"
      let usage = plan.deviceUsage(for: op)
      operations.append(
        Operation(
          path: location, type: op.operatorName, outputs: op.outputs.map(\.name),
          preferred: usage.map { deviceName($0.preferred) } ?? "unreported",
          supported: usage?.supported.map(deviceName).sorted()))
      for (child, nested) in op.blocks.enumerated() {
        collect(nested, path: "\(location)/block\(child)")
      }
    }
  }
  collect(function.block, path: name)
  return Component(
    component: component, bundle: bundle.path, compute: compute, configuredFunction: selected,
    preferredCounts: Dictionary(grouping: operations, by: \.preferred).mapValues(\.count),
    supportedCounts: Dictionary(grouping: operations.flatMap { $0.supported ?? [] }, by: { $0 })
      .mapValues(\.count),
    operations: operations)
}

guard CommandLine.arguments.count == 2 else {
  FileHandle.standardError.write(
    Data("Usage: swift tools/coreml/compute_plan.swift <startup.json>\n".utf8))
  exit(2)
}
do {
  let input = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
  let startup = try JSONDecoder().decode(Startup.self, from: input)
  let variants = try startup.value("component_variants").split(separator: ",")
  guard try startup.value("backend") == "coreml-ttskit", variants.count == 6 else {
    throw PlanError(description: "Expected a Core ML / TTSKit run with six components")
  }
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
  for pair in variants {
    let parts = pair.split(separator: "=", maxSplits: 1).map(String.init)
    guard parts.count == 2 else { throw PlanError(description: "Invalid component \(pair)") }
    let report = try await inspect(startup, component: parts[0], variant: parts[1])
    var line = try encoder.encode(report)
    line.append(0x0A)
    FileHandle.standardOutput.write(line)
  }
} catch {
  FileHandle.standardError.write(Data("compute_plan: \(error)\n".utf8))
  exit(1)
}
