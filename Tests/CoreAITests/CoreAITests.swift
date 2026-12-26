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

  func testKokoroClauseSplitterChineseAndEnglish() {
    let zh = CoreAIKokoroClauseSplitter.split("国航幺两三四，跑道洞九左，可以起飞。")
    XCTAssertEqual(zh.map(\.text), ["国航幺两三四，跑道洞九左，可以起飞。"])

    let en = CoreAIKokoroClauseSplitter.split(
      "Air China 1234, contact tower on 118.1, cleared for takeoff.")
    XCTAssertEqual(
      en.map(\.text),
      ["Air China 1234, contact tower on 118.1, cleared for takeoff."])

    let multi = CoreAIKokoroClauseSplitter.split(
      "国航幺两三四，跑道洞九左，可以起飞。离地后联系进近幺幺九点七。")
    XCTAssertEqual(multi.map(\.text), ["国航幺两三四，跑道洞九左，可以起飞。", "离地后联系进近幺幺九点七。"])
    XCTAssertEqual(multi[0].pauseMs, 180)
    XCTAssertEqual(multi[1].pauseMs, 0)

    let longUnpunctuated = CoreAIKokoroClauseSplitter.split(
      String(repeating: "国", count: 45), maxUnits: 40)
    XCTAssertEqual(longUnpunctuated.count, 2)
    XCTAssertEqual(longUnpunctuated[0].pauseMs, 80)
    XCTAssertEqual(longUnpunctuated[1].pauseMs, 0)
  }
}
