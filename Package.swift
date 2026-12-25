// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "ATCVoice",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "VoiceBench", targets: ["VoiceBench"]),
        .executable(name: "voice-bench", targets: ["VoiceCLI"]),
        .executable(name: "voice-bench-coreml", targets: ["voice-bench-coreml"]),
        .executable(name: "voice-bench-mlx", targets: ["voice-bench-mlx"]),
        .executable(name: "voice-demo", targets: ["VoiceDemo"]),
        .executable(name: "render-probe", targets: ["RenderProbe"])
    ],
    dependencies: [
        // Pinned checkout prepared under .local by the benchmark bootstrap; see Backends/CoreML/README.md.
        .package(name: "argmax-oss-swift", path: ".local/coreml/argmax-oss-swift"),
        // Pinned for the Swift MLX route; fetched by SPM into .build/checkouts.
        .package(url: "https://github.com/Neywa-Labs/mlx-audio-swift.git", revision: "ea001a1087a813abd1d73d7267fb9f807bddb319")
    ],
    targets: [
        .target(name: "VoiceBench"),
        .executableTarget(name: "VoiceCLI", dependencies: ["VoiceBench"]),
        .target(name: "BackendCoreML", dependencies: [
            "VoiceBench",
            .product(name: "TTSKit", package: "argmax-oss-swift")
        ], path: "Backends/CoreML"),
        .executableTarget(name: "voice-bench-coreml", dependencies: ["VoiceBench", "BackendCoreML"],
                          path: "Backends/CoreMLCLI"),
        .target(name: "BackendMLX", dependencies: [
            "VoiceBench",
            .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
            .product(name: "MLXAudioCore", package: "mlx-audio-swift")
        ], path: "Backends/MLX"),
        .executableTarget(name: "voice-bench-mlx", dependencies: ["VoiceBench", "BackendMLX"],
                          path: "Backends/MLXCLI"),
        .executableTarget(name: "VoiceDemo", dependencies: [
            "VoiceBench",
            "BackendMLX",
            .product(name: "MLXAudioTTS", package: "mlx-audio-swift"),
            .product(name: "MLXAudioCore", package: "mlx-audio-swift")
        ], path: "Sources/VoiceDemo"),
        .executableTarget(name: "RenderProbe"),
        .testTarget(name: "VoiceBenchTests", dependencies: ["VoiceBench"])
    ]
)
