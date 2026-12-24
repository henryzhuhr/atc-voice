// swift-tools-version: 5.10
import PackageDescription
let package = Package(
    name: "ATCVoice", platforms: [.macOS(.v14), .iOS(.v17)],
    products: [.library(name: "VoiceBench", targets: ["VoiceBench"]),
               .executable(name: "voice-bench", targets: ["VoiceCLI"])],
    targets: [
        .target(name: "VoiceBench"),
        .executableTarget(name: "VoiceCLI", dependencies: ["VoiceBench"]),
        .executableTarget(name: "RenderProbe"),
        .testTarget(name: "VoiceBenchTests", dependencies: ["VoiceBench"])
    ])
