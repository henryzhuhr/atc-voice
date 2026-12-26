import CoreAI
import Foundation
import Synchronization
import VoiceBench

public enum CoreAIBackendError: Error, LocalizedError, CustomStringConvertible, Sendable {
  case modelNotFound(String)
  case functionNotFound(String, available: [String])
  case invalidOutput(String)
  case unimplementedTTS(String)

  public var errorDescription: String? { description }

  public var description: String {
    switch self {
    case .modelNotFound(let p):
      return "CoreAIBackendError[model_not_found]: \(p)"
    case .functionNotFound(let name, let available):
      return "CoreAIBackendError[function_not_found]: '\(name)' not in \(available)"
    case .invalidOutput(let msg):
      return "CoreAIBackendError[invalid_output]: \(msg)"
    case .unimplementedTTS(let msg):
      return "CoreAIBackendError[unimplemented_tts]: \(msg)"
    }
  }
}

/// Keep at most one executable per exported shape and model. Repeated
/// loadFunction calls can otherwise grow the process footprint every request.
/// KV states, inputs and output buffers belong to the request, never this cache.
final class CoreAIFunctions: Sendable {
  let model: AIModel
  private let functions = Mutex<[String: InferenceFunction]>([:])

  init(_ model: AIModel) { self.model = model }

  func load(_ name: String) throws -> InferenceFunction {
    try functions.withLock { entries in
      if let existing = entries[name] { return existing }
      guard let fn = try model.loadFunction(named: name) else {
        throw CoreAIBackendError.functionNotFound(name, available: model.functionNames)
      }
      entries[name] = fn
      return fn
    }
  }
}

public struct CoreAIFunctionInfo: Codable, Sendable {
  public let name: String
  public let inputs: [String]
  public let states: [String]
  public let outputs: [String]
}

public struct CoreAISmokeResult: Codable, Sendable {
  public let modelPath: String
  public let computePreference: String
  public let deviceArchitecture: String
  public let specializeMs: Double
  public let runMsMedian: Double
  public let runMsAll: [Double]
  public let functionName: String
  public let outputName: String
  public let sampleCount: Int
  public let peakAbs: Float
  public let allFinite: Bool
  public let samplesPreview: [Float]
}

/// Native Apple Core AI model session using `AIModel.specialize` + `InferenceFunction.run`.
public final class CoreAIModelSession: @unchecked Sendable {
  public let modelURL: URL
  public let preference: CoreAIComputePreference
  public let model: AIModel
  public let specializeMs: Double

  private init(
    modelURL: URL, preference: CoreAIComputePreference, model: AIModel, specializeMs: Double
  ) {
    self.modelURL = modelURL
    self.preference = preference
    self.model = model
    self.specializeMs = specializeMs
  }

  public static func load(
    at url: URL,
    preference: CoreAIComputePreference = .auto
  ) async throws -> CoreAIModelSession {
    guard FileManager.default.fileExists(atPath: url.path) else {
      throw CoreAIBackendError.modelNotFound(url.path)
    }
    let t0 = DispatchTime.now().uptimeNanoseconds
    let specialized = try await AIModel.specialize(
      contentsOf: url,
      options: preference.specializationOptions,
      cache: .default,
      cachePolicy: .default
    )
    let ms = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
    return CoreAIModelSession(
      modelURL: url, preference: preference, model: specialized, specializeMs: ms)
  }

  public func inspect() -> [CoreAIFunctionInfo] {
    model.functionNames.compactMap { name in
      guard let desc = model.functionDescriptor(for: name) else { return nil }
      return CoreAIFunctionInfo(
        name: desc.name,
        inputs: desc.inputNames,
        states: desc.stateNames,
        outputs: desc.outputNames
      )
    }
  }

  public func runFloatSmoke(
    functionName: String? = nil,
    inputName: String? = nil,
    inputValues: [Float],
    inputShape: [Int],
    outputName: String? = nil,
    runs: Int = 5
  ) async throws -> CoreAISmokeResult {
    let fnNames = model.functionNames
    let targetFnName = functionName ?? fnNames.first ?? "main"
    guard let fn = try model.loadFunction(named: targetFnName),
      let desc = model.functionDescriptor(for: targetFnName)
    else {
      throw CoreAIBackendError.functionNotFound(targetFnName, available: fnNames)
    }
    let inName = inputName ?? desc.inputNames.first ?? "x"
    let outName = outputName ?? desc.outputNames.first ?? "output"

    var timings: [Double] = []
    var lastSamples: [Float] = []

    for _ in 0..<max(1, runs) {
      let inputND = NDArray(scalars: inputValues, shape: inputShape)
      let t0 = DispatchTime.now().uptimeNanoseconds
      var outputs = try await fn.run(inputs: [inName: inputND])
      let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
      timings.append(elapsedMs)

      guard let outVal = outputs.remove(outName), let outND = outVal.ndArray else {
        throw CoreAIBackendError.invalidOutput(
          "Missing NDArray output '\(outName)' in \(desc.outputNames)")
      }
      let view = outND.view(as: Float.self)
      var extracted: [Float] = []
      view.withUnsafePointer { ptr, shape, _ in
        var total = 1
        for i in 0..<shape.count { total *= shape[i] }
        extracted = Array(UnsafeBufferPointer(start: ptr, count: total))
      }
      lastSamples = extracted
    }

    let sorted = timings.sorted()
    let median = sorted[sorted.count / 2]
    let peak = lastSamples.reduce(Float(0)) { max($0, abs($1)) }
    let allFinite = lastSamples.allSatisfy(\.isFinite)

    return CoreAISmokeResult(
      modelPath: modelURL.path,
      computePreference: preference.rawValue,
      deviceArchitecture: AIModel.deviceArchitectureName,
      specializeMs: specializeMs,
      runMsMedian: median,
      runMsAll: timings,
      functionName: targetFnName,
      outputName: outName,
      sampleCount: lastSamples.count,
      peakAbs: peak,
      allFinite: allFinite,
      samplesPreview: Array(lastSamples.prefix(8))
    )
  }
}

/// `VoiceBench.SpeechBackend` scaffold for native Apple Core AI `.aimodel` TTS pipelines.
public final class CoreAISpeechBackend: SpeechBackend, @unchecked Sendable {
  public let metadata: [String: String]

  public init(preference: CoreAIComputePreference = .auto) {
    let hw = CoreAIHardware.probe()
    self.metadata = [
      "backend": "apple-coreai",
      "runtime": hw.runtime,
      "device_architecture": hw.deviceArchitecture,
      "available_compute_units": hw.availableComputeUnits.joined(separator: ","),
      "compute_preference": preference.rawValue,
    ]
  }

  public func generate(_ request: Request, emit: @escaping @Sendable ([Float], Int) -> Void)
    async throws
  {
    throw CoreAIBackendError.unimplementedTTS(
      "CoreAI runtime is verified; convert the chosen TTS model to .aimodel via tools/coreai/ first."
    )
  }
}
