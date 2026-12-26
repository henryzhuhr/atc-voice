// swift-tools-version: 5.10
import PackageDescription

let package = Package(
  name: "ATCVoice",
  platforms: [.macOS("27.0"), .iOS("27.0")],
  products: [
    .library(name: "VoiceBench", targets: ["VoiceBench"]),
    .executable(name: "voice-bench", targets: ["VoiceCLI"]),
    .executable(name: "voice-bench-coreml", targets: ["voice-bench-coreml"]),
    .library(name: "BackendCoreAI", targets: ["BackendCoreAI"]),
    .executable(name: "voice-bench-coreai", targets: ["voice-bench-coreai"]),
    .executable(name: "voice-bench-mlx", targets: ["voice-bench-mlx"]),
    .executable(name: "voice-demo", targets: ["VoiceDemo"]),
    .executable(name: "render-probe", targets: ["RenderProbe"]),
  ],
  dependencies: [
    // Pinned checkout prepared under .local by the benchmark bootstrap; see Backends/CoreML/README.md.
    .package(name: "argmax-oss-swift", path: ".local/coreml/argmax-oss-swift"),
    // Pinned for the Swift MLX route; fetched by SPM into .build/checkouts.
    .package(
      url: "https://github.com/Neywa-Labs/mlx-audio-swift.git",
      revision: "ea001a1087a813abd1d73d7267fb9f807bddb319"),
  ],
  targets: [
    .target(name: "VoiceBench"),
    .target(name: "KokoroText"),
    .executableTarget(name: "VoiceCLI", dependencies: ["VoiceBench"]),
    .target(
      name: "BackendCoreML",
      dependencies: [
        "VoiceBench",
        .product(name: "TTSKit", package: "argmax-oss-swift"),
      ], path: "Backends/CoreML"),
    .executableTarget(
      name: "voice-bench-coreml", dependencies: ["VoiceBench", "BackendCoreML"],
      path: "Backends/CoreMLCLI"),
    .target(
      name: "BackendCoreAI", dependencies: ["VoiceBench", "KokoroText"], path: "Backends/CoreAI"),
    .executableTarget(
      name: "voice-bench-coreai", dependencies: ["VoiceBench", "BackendCoreAI"],
      path: "Backends/CoreAICLI"),
    .target(
      name: "BackendMLX",
      dependencies: [
        "VoiceBench",
        "KokoroText",
        .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
        .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
      ], path: "Backends/MLX"),
    .executableTarget(
      name: "voice-bench-mlx", dependencies: ["VoiceBench", "BackendMLX"],
      path: "Backends/MLXCLI"),
    .executableTarget(
      name: "VoiceDemo",
      dependencies: [
        "VoiceBench",
        "BackendCoreAI",
        "BackendMLX",
        .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
        .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
      ], path: "Sources/VoiceDemo"),
    .executableTarget(name: "RenderProbe"),
    .testTarget(name: "VoiceBenchTests", dependencies: ["VoiceBench"]),
    .testTarget(name: "MLXTests", dependencies: ["BackendMLX"]),
    .testTarget(
      name: "CoreAITests", dependencies: ["BackendCoreAI", "VoiceBench"], path: "Tests/CoreAITests"),
  ]
)
