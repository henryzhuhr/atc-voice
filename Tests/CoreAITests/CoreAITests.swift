import BackendCoreAI
import XCTest

final class CoreAITests: XCTestCase {
  func testHardwareProbeReportsArchitectureAndUnits() {
    let report = CoreAIHardware.probe()
    XCTAssertFalse(report.deviceArchitecture.isEmpty)
    XCTAssertTrue(report.supportsCPU)
    XCTAssertTrue(report.supportsGPU)
    XCTAssertTrue(report.supportsNeuralEngine)
  }

  func testComputePreferenceOptions() {
    XCTAssertEqual(CoreAIComputePreference.cpu.specializationOptions, .cpuOnly)
    XCTAssertEqual(CoreAIComputePreference.gpu.specializationOptions.preferredComputeUnitKind, .gpu)
    XCTAssertEqual(
      CoreAIComputePreference.neuralEngine.specializationOptions.preferredComputeUnitKind,
      .neuralEngine)
    XCTAssertNil(CoreAIComputePreference.auto.specializationOptions.preferredComputeUnitKind)
  }
}
